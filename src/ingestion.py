"""
Document Ingestion Module
Handles PDF, DOCX, TXT, and Markdown files.
Chunks text with overlap and returns structured records.
"""

import os
import re
from pathlib import Path
from typing import List, Dict, Any

# ---------------------------------------------------------------------------
# Optional heavy deps – imported lazily so unit tests run without them
# ---------------------------------------------------------------------------

def _load_pdf(path: str) -> str:
    try:
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    except ImportError:
        raise ImportError("pdfplumber is required for PDF ingestion: pip install pdfplumber")


def _load_docx(path: str) -> str:
    try:
        from docx import Document
        doc = Document(path)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    except ImportError:
        raise ImportError("python-docx is required for DOCX ingestion: pip install python-docx")


def _load_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


LOADERS = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".txt": _load_txt,
    ".md": _load_txt,
}


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_text(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> List[str]:
    """
    Sliding-window character-level chunking with overlap.
    Splits first on paragraph boundaries when possible.
    """
    # Normalise whitespace
    text = re.sub(r"\n{3,}", "\n\n", text.strip())

    # Split into paragraphs first
    paragraphs = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]

    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 1 <= chunk_size:
            current = (current + "\n\n" + para).strip()
        else:
            if current:
                chunks.append(current)
            # Para itself longer than chunk_size → hard split
            if len(para) > chunk_size:
                for i in range(0, len(para), chunk_size - chunk_overlap):
                    chunks.append(para[i : i + chunk_size])
                current = para[-(chunk_overlap):]
            else:
                current = para

    if current:
        chunks.append(current)

    return chunks


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_document(path: str) -> str:
    """Load a single document and return its raw text."""
    ext = Path(path).suffix.lower()
    loader = LOADERS.get(ext)
    if loader is None:
        raise ValueError(f"Unsupported file type: {ext}. Supported: {list(LOADERS)}")
    return loader(path)


def ingest_documents(
    source_dir: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> List[Dict[str, Any]]:
    """
    Walk *source_dir*, load every supported file, chunk it, and return a
    list of records:

        {
            "doc_id": "unique_id",
            "source": "relative/path/to/file.pdf",
            "chunk_index": 0,
            "text": "...",
        }
    """
    records: List[Dict[str, Any]] = []
    source_path = Path(source_dir)

    supported_exts = set(LOADERS.keys())
    files = [p for p in source_path.rglob("*") if p.suffix.lower() in supported_exts]

    if not files:
        print(f"[ingestion] No supported documents found in {source_dir}")
        return records

    for file_path in sorted(files):
        rel = file_path.relative_to(source_path)
        print(f"[ingestion] Loading {rel} …")
        try:
            text = load_document(str(file_path))
        except Exception as exc:
            print(f"[ingestion] ⚠  Skipping {rel}: {exc}")
            continue

        chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for idx, chunk in enumerate(chunks):
            records.append(
                {
                    "doc_id": f"{rel}_chunk_{idx}",
                    "source": str(rel),
                    "chunk_index": idx,
                    "text": chunk,
                }
            )

    print(f"[ingestion] ✓ {len(files)} file(s) → {len(records)} chunks")
    return records
