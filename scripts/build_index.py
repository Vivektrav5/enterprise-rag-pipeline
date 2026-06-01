#!/usr/bin/env python3
"""
scripts/build_index.py
======================
CLI to ingest documents and build the FAISS vector index.

Usage
-----
    python scripts/build_index.py \
        --source_dir data/sample_docs \
        --index_path data/faiss.index \
        --embed_backend local \
        --chunk_size 512 \
        --chunk_overlap 64
"""

import argparse
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion    import ingest_documents
from src.embeddings   import get_embedder
from src.vector_store import VectorStore


def main():
    parser = argparse.ArgumentParser(description="Build RAG FAISS index from documents")
    parser.add_argument("--source_dir",    default="data/sample_docs", help="Directory of documents")
    parser.add_argument("--index_path",    default="data/faiss.index",  help="Where to save the index")
    parser.add_argument("--embed_backend", default="local",             help="local | openai")
    parser.add_argument("--chunk_size",    type=int, default=512)
    parser.add_argument("--chunk_overlap", type=int, default=64)
    args = parser.parse_args()

    print(f"\n{'='*55}")
    print("  Enterprise RAG — Index Builder")
    print(f"{'='*55}")
    print(f"  Source dir   : {args.source_dir}")
    print(f"  Index path   : {args.index_path}")
    print(f"  Embed backend: {args.embed_backend}")
    print(f"  Chunk size   : {args.chunk_size} | Overlap: {args.chunk_overlap}")
    print(f"{'='*55}\n")

    records = ingest_documents(
        args.source_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    if not records:
        print("No documents found. Exiting.")
        sys.exit(1)

    embedder = get_embedder(args.embed_backend)
    store    = VectorStore(embedder, index_path=args.index_path)
    store.add_documents(records)

    print(f"\n✓ Index built and saved → {args.index_path}")
    print(f"  Total chunks indexed: {store.index.ntotal}\n")


if __name__ == "__main__":
    main()
