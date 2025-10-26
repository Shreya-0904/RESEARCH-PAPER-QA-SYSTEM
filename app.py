import io
import json
import os
import re
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# Optional: OpenAI for generation (fallback to extractive if not configured)
try:
    from openai import OpenAI  # type: ignore
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore

# PDF parsing
from pypdf import PdfReader

# Vector index
import faiss  # type: ignore

# Embeddings
from sentence_transformers import SentenceTransformer  # type: ignore


# ----------------------------
# Configuration and paths
# ----------------------------
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
INDEX_DIR = DATA_DIR / "indexes"

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

for d in [DATA_DIR, UPLOADS_DIR, INDEX_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ----------------------------
# Globals (lazy init)
# ----------------------------
_embedder: Optional[SentenceTransformer] = None
_embed_dim: Optional[int] = None


def get_embedder() -> SentenceTransformer:
    global _embedder, _embed_dim
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL_NAME)
        try:
            _embed_dim = int(_embedder.get_sentence_embedding_dimension())
        except Exception:
            # Fallback if method not present
            _embed_dim = int(_embedder.encode(["test"]).shape[-1])
    return _embedder


def get_embed_dim() -> int:
    global _embed_dim
    if _embed_dim is None:
        get_embedder()
    assert _embed_dim is not None
    return _embed_dim


# ----------------------------
# Utilities
# ----------------------------

def compute_sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def normalize_whitespace(text: str) -> str:
    # Remove hyphenation at line breaks and collapse whitespace
    text = re.sub(r"\-\n", "", text)
    text = text.replace("\r", "")
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r"[\t\x0b\x0c\r]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_pdf_text_pages(pdf_path: Path) -> List[Tuple[int, str]]:
    reader = PdfReader(str(pdf_path))
    pages: List[Tuple[int, str]] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        pages.append((i, txt))
    return pages


def chunk_pages(
    pages: List[Tuple[int, str]],
    chunk_size_chars: int = 1200,
    chunk_overlap_chars: int = 250,
) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    buffer: List[str] = []
    current_len = 0
    chunk_start_page: Optional[int] = None

    def flush(end_page: int) -> None:
        nonlocal buffer, current_len, chunk_start_page
        if not buffer:
            return
        text = normalize_whitespace(" ".join(buffer))
        if text:
            chunks.append(
                {
                    "text": text,
                    "page_start": chunk_start_page or end_page,
                    "page_end": end_page,
                }
            )
        # prepare overlap
        if chunk_overlap_chars > 0 and text:
            overlap = text[-chunk_overlap_chars:]
            buffer = [overlap]
            current_len = len(overlap)
            chunk_start_page = chunk_start_page or end_page
        else:
            buffer = []
            current_len = 0
            chunk_start_page = None

    for page_num, page_text in pages:
        page_text = normalize_whitespace(page_text)
        if not page_text:
            # Even if empty page, ensure we flush appropriately if needed
            if current_len >= chunk_size_chars:
                flush(end_page=page_num)
            continue
        if chunk_start_page is None:
            chunk_start_page = page_num
        tokens = page_text
        idx = 0
        while idx < len(tokens):
            remaining = chunk_size_chars - current_len
            take = tokens[idx : idx + remaining]
            buffer.append(take)
            current_len += len(take)
            idx += len(take)
            if current_len >= chunk_size_chars:
                flush(end_page=page_num)
    # final flush
    if current_len > 0:
        last_page = pages[-1][0] if pages else 1
        flush(end_page=last_page)

    # Filter super short chunks
    min_len = 80
    chunks = [c for c in chunks if len(c["text"]) >= min_len]
    return chunks


def embed_texts(texts: List[str]) -> np.ndarray:
    model = get_embedder()
    # normalize_embeddings=True yields cosine-normalized vectors
    vecs = model.encode(
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    if not isinstance(vecs, np.ndarray):
        vecs = np.array(vecs)
    return vecs.astype("float32")


# ----------------------------
# Index persistence
# ----------------------------

def paper_dir(paper_id: str) -> Path:
    d = INDEX_DIR / paper_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def index_paths(paper_id: str) -> Tuple[Path, Path, Path]:
    base = paper_dir(paper_id)
    return base / "index.faiss", base / "chunks.json", base / "meta.json"


def build_and_save_index(paper_id: str, embeddings: np.ndarray, chunks: List[Dict[str, Any]]) -> None:
    dim = embeddings.shape[1]
    # Cosine similarity via inner product on normalized embeddings
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    index_path, chunks_path, meta_path = index_paths(paper_id)
    faiss.write_index(index, str(index_path))
    with chunks_path.open("w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)
    meta = {
        "embedding_model": EMBED_MODEL_NAME,
        "embedding_dim": dim,
        "num_chunks": int(embeddings.shape[0]),
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f)


def load_index(paper_id: str) -> Tuple[faiss.IndexFlatIP, List[Dict[str, Any]], Dict[str, Any]]:
    index_path, chunks_path, meta_path = index_paths(paper_id)
    if not index_path.exists() or not chunks_path.exists() or not meta_path.exists():
        raise FileNotFoundError("Index or metadata not found for paper_id")
    index = faiss.read_index(str(index_path))  # type: ignore
    with chunks_path.open("r", encoding="utf-8") as f:
        chunks = json.load(f)
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    return index, chunks, meta


# ----------------------------
# Retrieval and answering
# ----------------------------

def search_chunks(paper_id: str, query: str, top_k: int = 6) -> List[Tuple[Dict[str, Any], float]]:
    index, chunks, _ = load_index(paper_id)
    qvec = embed_texts([query])  # (1, d)
    scores, ids = index.search(qvec, top_k)
    results: List[Tuple[Dict[str, Any], float]] = []
    for pos, score in zip(ids[0].tolist(), scores[0].tolist()):
        if pos == -1:
            continue
        ch = chunks[pos]
        results.append((ch, float(score)))
    return results


def build_context_snippets(results: List[Tuple[Dict[str, Any], float]], max_chars: int = 12000) -> Tuple[str, List[Dict[str, Any]]]:
    snippets: List[str] = []
    citations: List[Dict[str, Any]] = []
    used_chars = 0
    for i, (ch, score) in enumerate(results, start=1):
        snippet = (
            f"[Chunk {i} | pages {ch['page_start']}-{ch['page_end']} | score {score:.3f}]\n"  # noqa: E501
            + ch["text"]
        )
        if used_chars + len(snippet) > max_chars:
            break
        snippets.append(snippet)
        used_chars += len(snippet)
        citations.append(
            {
                "chunk": i,
                "score": round(score, 3),
                "page_start": ch["page_start"],
                "page_end": ch["page_end"],
            }
        )
    return "\n\n---\n\n".join(snippets), citations


def openai_available() -> bool:
    return OpenAI is not None and bool(os.getenv("OPENAI_API_KEY"))


def answer_with_openai(context: str, question: str) -> str:
    client = OpenAI()
    system_prompt = (
        "You answer strictly and only using the provided paper excerpts. "
        "If the answer is not contained in the excerpts, reply: 'Answer not found in the paper.' "
        "Cite page ranges inline when relevant."
    )
    user_prompt = (
        "Paper excerpts:\n\n" + context + "\n\n" +
        "Question: " + question + "\n\n" +
        "Instructions: Use only the excerpts above."
    )
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
    )
    return resp.choices[0].message.content or ""


def split_into_sentences(text: str) -> List[str]:
    # Simple regex-based sentence splitter
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if s.strip()]


def answer_extractive(results: List[Tuple[Dict[str, Any], float]], question: str, max_sentences: int = 5) -> str:
    # Extract top sentences most similar to the question from top chunks
    if not results:
        return "Answer not found in the paper."
    sentences: List[Tuple[str, int, int]] = []
    for ch, _ in results:
        for sent in split_into_sentences(ch["text"]):
            sentences.append((sent, ch["page_start"], ch["page_end"]))
    if not sentences:
        return "Answer not found in the paper."
    sent_texts = [s for s, _, _ in sentences]
    sent_vecs = embed_texts(sent_texts)
    qvec = embed_texts([question])
    # cosine via dot product (already normalized)
    scores = (sent_vecs @ qvec.T).reshape(-1)
    top_idx = np.argsort(-scores)[:max_sentences]
    selected = [sentences[i] for i in top_idx]
    pieces = []
    for sent, p1, p2 in selected:
        pieces.append(f"{sent} (pages {p1}-{p2})")
    return " ".join(pieces)


# ----------------------------
# FastAPI app
# ----------------------------
app = FastAPI(title="Research Paper QA System", version="0.1.0")


class UploadResponse(BaseModel):
    paper_id: str
    pages: int
    chunks: int


class AskRequest(BaseModel):
    paper_id: str = Field(..., description="ID returned by upload endpoint")
    question: str
    top_k: int = Field(6, ge=1, le=20)
    strict: bool = Field(True, description="If true, say not found when low relevance")


class AskResponse(BaseModel):
    answer: str
    citations: List[Dict[str, Any]]


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/upload/pdf", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)) -> UploadResponse:
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    # stable ID by hashing content
    paper_id = compute_sha1(content)
    dest_pdf = UPLOADS_DIR / f"{paper_id}.pdf"
    if not dest_pdf.exists():
        dest_pdf.write_bytes(content)

    # Extract text
    pages = extract_pdf_text_pages(dest_pdf)
    num_pages = len(pages)
    total_text = "".join([p[1] for p in pages])
    if len(total_text.strip()) < 50:
        raise HTTPException(status_code=422, detail="PDF appears to have no extractable text (OCR not supported)")

    # Chunking
    chunks = chunk_pages(pages)
    if not chunks:
        raise HTTPException(status_code=422, detail="No textual content after chunking")

    # Embeddings and index
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)
    build_and_save_index(paper_id, embeddings, chunks)

    return UploadResponse(paper_id=paper_id, pages=num_pages, chunks=len(chunks))


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest) -> AskResponse:
    try:
        results = search_chunks(req.paper_id, req.question, top_k=req.top_k)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="paper_id not found. Upload first.")

    # Basic relevance check
    top_score = results[0][1] if results else 0.0
    context, citations = build_context_snippets(results)

    answer: str
    if req.strict and (not results or top_score < 0.15):
        answer = "Answer not found in the paper."
    else:
        if openai_available():
            try:
                answer = answer_with_openai(context, req.question)
            except Exception:
                answer = answer_extractive(results, req.question)
        else:
            answer = answer_extractive(results, req.question)

    return AskResponse(answer=answer.strip(), citations=citations)


if __name__ == "__main__":
    import uvicorn  # type: ignore

    uvicorn.run("app:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=False)
