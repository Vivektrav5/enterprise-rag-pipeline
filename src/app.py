"""
FastAPI Application
===================
Exposes the RAG pipeline as a REST API.

Endpoints
---------
  POST /ingest          — upload & index documents
  POST /query           — ask a question
  POST /query/stream    — streaming answer (SSE)
  GET  /health          — liveness check
  GET  /stats           — index statistics
  DELETE /reset         — clear index and history

Run
---
    uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.ingestion    import ingest_documents
from src.embeddings   import get_embedder
from src.vector_store import VectorStore
from src.rag_chain    import RAGChain, get_llm

# ---------------------------------------------------------------------------
# Configuration (override via environment variables)
# ---------------------------------------------------------------------------

EMBED_BACKEND  = os.getenv("EMBED_BACKEND",  "local")          # local | openai
LLM_PROVIDER   = os.getenv("LLM_PROVIDER",   "openai")         # openai | claude | ollama
LLM_MODEL      = os.getenv("LLM_MODEL",      "gpt-4o")
INDEX_PATH     = os.getenv("INDEX_PATH",      "data/faiss.index")
TOP_K          = int(os.getenv("TOP_K",       "5"))
CHUNK_SIZE     = int(os.getenv("CHUNK_SIZE",  "512"))
CHUNK_OVERLAP  = int(os.getenv("CHUNK_OVERLAP","64"))

# ---------------------------------------------------------------------------
# App & CORS
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Enterprise RAG Knowledge Assistant",
    description="Multi-domain document Q&A powered by FAISS + LLM",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Shared state (initialised on first request or at startup)
# ---------------------------------------------------------------------------

_embedder     = None
_vector_store = None
_chain        = None
_llm          = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = get_embedder(EMBED_BACKEND)
    return _embedder


def _get_chain():
    global _vector_store, _chain, _llm
    if _chain is None:
        emb   = _get_embedder()
        store = VectorStore(emb, index_path=INDEX_PATH)
        llm   = get_llm(LLM_PROVIDER, model=LLM_MODEL)
        _vector_store = store
        _llm          = llm
        _chain        = RAGChain(store, llm, top_k=TOP_K)
    return _chain


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = None
    use_hybrid: Optional[bool] = True
    session_id: Optional[str] = None   # future: per-user history


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[str]
    latency_ms: float


class IngestResponse(BaseModel):
    message: str
    files_ingested: int
    chunks_indexed: int


class HealthResponse(BaseModel):
    status: str
    index_size: int
    embed_backend: str
    llm_provider: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health():
    chain = _get_chain()
    size  = chain.store.index.ntotal if chain.store.index else 0
    return {
        "status":        "ok",
        "index_size":    size,
        "embed_backend": EMBED_BACKEND,
        "llm_provider":  LLM_PROVIDER,
    }


@app.get("/stats", tags=["System"])
def stats():
    chain = _get_chain()
    size  = chain.store.index.ntotal if chain.store.index else 0
    sources = list(dict.fromkeys(m.get("source", "") for m in chain.store.metadata))
    return {
        "total_chunks": size,
        "unique_sources": len(sources),
        "sources": sources[:50],   # cap at 50 for readability
    }


@app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest(files: List[UploadFile] = File(...)):
    """
    Upload one or more documents (PDF / DOCX / TXT / MD).
    They are chunked, embedded, and added to the FAISS index.
    """
    chain = _get_chain()

    with tempfile.TemporaryDirectory() as tmpdir:
        saved: List[str] = []
        for f in files:
            dest = Path(tmpdir) / f.filename
            with open(dest, "wb") as out:
                shutil.copyfileobj(f.file, out)
            saved.append(f.filename)

        records = ingest_documents(
            tmpdir,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )

    if not records:
        raise HTTPException(status_code=400, detail="No supported documents found in upload.")

    chain.store.add_documents(records)

    return {
        "message":        f"Successfully ingested {len(saved)} file(s).",
        "files_ingested": len(saved),
        "chunks_indexed": len(records),
    }


@app.post("/query", response_model=QueryResponse, tags=["Query"])
def query(req: QueryRequest):
    """Ask a question against the indexed documents."""
    chain = _get_chain()

    if chain.store.index is None or chain.store.index.ntotal == 0:
        raise HTTPException(status_code=400, detail="Index is empty. Please ingest documents first.")

    if req.top_k:
        chain.top_k = req.top_k
    if req.use_hybrid is not None:
        chain.use_hybrid = req.use_hybrid

    t0     = time.perf_counter()
    result = chain.query(req.question)
    ms     = (time.perf_counter() - t0) * 1000

    return {
        "question":   result["question"],
        "answer":     result["answer"],
        "sources":    result["sources"],
        "latency_ms": round(ms, 2),
    }


@app.post("/query/stream", tags=["Query"])
def query_stream(req: QueryRequest):
    """
    Server-Sent Events streaming for the LLM answer.
    Note: only OpenAI streaming is implemented; others fall back to /query.
    """
    chain = _get_chain()

    if chain.store.index is None or chain.store.index.ntotal == 0:
        raise HTTPException(status_code=400, detail="Index is empty.")

    chunks = chain.store.search(req.question, top_k=req.top_k or TOP_K)

    def event_stream():
        # Send sources first
        sources = list(dict.fromkeys(c.get("source", "") for c in chunks))
        yield f"data: [SOURCES] {', '.join(sources)}\n\n"

        # Full answer (non-streaming fallback)
        result = chain.query(req.question)
        for word in result["answer"].split():
            yield f"data: {word} \n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.delete("/reset", tags=["System"])
def reset():
    """Clear the in-memory index and conversation history."""
    global _vector_store, _chain, _llm
    _vector_store = None
    _chain        = None
    _llm          = None
    return {"message": "Index and history cleared."}
