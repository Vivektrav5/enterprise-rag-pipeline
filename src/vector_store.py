"""
Vector Store Module
===================
Wraps FAISS for dense vector search plus optional BM25 keyword re-ranking
(hybrid retrieval).

Features
--------
- IndexFlatIP  (exact cosine similarity after L2 normalisation)
- Persist / load index to disk
- Hybrid re-ranking: dense score + BM25 keyword score → weighted fusion
- Metadata store kept in-memory (JSON-serialisable)

Usage
-----
    from src.vector_store import VectorStore
    from src.embeddings import get_embedder

    embedder = get_embedder("local")
    store = VectorStore(embedder, index_path="data/faiss.index")
    store.add_documents(records)          # records from ingestion.py
    results = store.search("what is RAG?", top_k=5)
"""

from __future__ import annotations
import json
import math
import os
import pickle
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# BM25 (lightweight, no external deps)
# ---------------------------------------------------------------------------

class BM25:
    """Minimal BM25 implementation over a corpus of tokenised docs."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus: List[List[str]] = []
        self.doc_freqs: List[Counter] = []
        self.idf: Dict[str, float] = {}
        self.avgdl: float = 0.0

    def _tokenise(self, text: str) -> List[str]:
        return text.lower().split()

    def fit(self, texts: List[str]) -> None:
        self.corpus = [self._tokenise(t) for t in texts]
        self.doc_freqs = [Counter(toks) for toks in self.corpus]
        N = len(texts)
        self.avgdl = sum(len(t) for t in self.corpus) / max(N, 1)

        # IDF
        df: Counter = Counter()
        for freq in self.doc_freqs:
            for term in freq:
                df[term] += 1
        self.idf = {
            term: math.log((N - f + 0.5) / (f + 0.5) + 1)
            for term, f in df.items()
        }

    def score(self, query: str, doc_idx: int) -> float:
        tokens = self._tokenise(query)
        freq = self.doc_freqs[doc_idx]
        dl = len(self.corpus[doc_idx])
        score = 0.0
        for tok in tokens:
            if tok not in self.idf:
                continue
            f = freq[tok]
            score += self.idf[tok] * (
                f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            )
        return score

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        scores = [(i, self.score(query, i)) for i in range(len(self.corpus))]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


# ---------------------------------------------------------------------------
# VectorStore
# ---------------------------------------------------------------------------

class VectorStore:
    def __init__(
        self,
        embedder,
        index_path: Optional[str] = None,
        hybrid_alpha: float = 0.7,   # weight for dense score (1-alpha for BM25)
    ):
        """
        Args:
            embedder:      BaseEmbedder instance
            index_path:    if given, persist/load FAISS index here
            hybrid_alpha:  0=pure BM25, 1=pure dense, 0.7=mostly dense
        """
        try:
            import faiss
            self.faiss = faiss
        except ImportError:
            raise ImportError("faiss-cpu is required: pip install faiss-cpu")

        self.embedder = embedder
        self.index_path = index_path
        self.hybrid_alpha = hybrid_alpha

        self.index = None          # faiss.Index
        self.metadata: List[Dict[str, Any]] = []
        self.texts: List[str] = []
        self.bm25 = BM25()

        if index_path and Path(index_path).exists():
            self._load(index_path)

    # ------------------------------------------------------------------
    # Building the index
    # ------------------------------------------------------------------

    def add_documents(self, records: List[Dict[str, Any]]) -> None:
        """
        Embed and index a list of records.
        Each record must have at least {"doc_id": ..., "text": ...}.
        """
        texts = [r["text"] for r in records]
        print(f"[vector_store] Embedding {len(texts)} chunks …")
        vecs = self.embedder.embed(texts)
        matrix = np.array(vecs, dtype="float32")

        # L2-normalise for cosine similarity via IndexFlatIP
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1
        matrix /= norms

        if self.index is None:
            dim = matrix.shape[1]
            self.index = self.faiss.IndexFlatIP(dim)

        self.index.add(matrix)
        self.metadata.extend(records)
        self.texts.extend(texts)

        # Re-fit BM25 on the full corpus
        self.bm25.fit(self.texts)

        print(f"[vector_store] ✓ Index size: {self.index.ntotal} vectors")

        if self.index_path:
            self._save(self.index_path)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
        use_hybrid: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Returns top_k results sorted by relevance.
        Each result is the metadata dict + {"score": float, "text": str}.
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        # --- Dense retrieval ---
        q_vec = np.array(self.embedder.embed_query(query), dtype="float32")
        q_vec /= max(np.linalg.norm(q_vec), 1e-9)
        q_vec = q_vec.reshape(1, -1)

        k = min(top_k * 3, self.index.ntotal)   # over-fetch for re-ranking
        dense_scores, indices = self.index.search(q_vec, k)
        dense_scores = dense_scores[0]
        indices = indices[0]

        if not use_hybrid:
            results = []
            for score, idx in zip(dense_scores[:top_k], indices[:top_k]):
                if idx < 0:
                    continue
                result = dict(self.metadata[idx])
                result["score"] = float(score)
                result["text"] = self.texts[idx]
                results.append(result)
            return results

        # --- BM25 retrieval ---
        bm25_raw = dict(self.bm25.search(query, top_k=k))

        # --- Normalise & fuse ---
        max_dense = max(dense_scores) if dense_scores.max() > 0 else 1.0
        bm25_vals = [bm25_raw.get(int(i), 0.0) for i in indices]
        max_bm25 = max(bm25_vals) if max(bm25_vals) > 0 else 1.0

        fused: List[Tuple[float, int]] = []
        for dense_s, bm25_s, idx in zip(dense_scores, bm25_vals, indices):
            if idx < 0:
                continue
            norm_dense = dense_s / max_dense
            norm_bm25 = bm25_s / max_bm25
            fused_score = self.hybrid_alpha * norm_dense + (1 - self.hybrid_alpha) * norm_bm25
            fused.append((fused_score, int(idx)))

        fused.sort(reverse=True)
        results = []
        for fused_score, idx in fused[:top_k]:
            result = dict(self.metadata[idx])
            result["score"] = round(fused_score, 4)
            result["text"] = self.texts[idx]
            results.append(result)

        return results

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.faiss.write_index(self.index, path)
        meta_path = path + ".meta.pkl"
        with open(meta_path, "wb") as f:
            pickle.dump({"metadata": self.metadata, "texts": self.texts}, f)
        print(f"[vector_store] Saved index → {path}")

    def _load(self, path: str) -> None:
        self.index = self.faiss.read_index(path)
        meta_path = path + ".meta.pkl"
        if Path(meta_path).exists():
            with open(meta_path, "rb") as f:
                data = pickle.load(f)
            self.metadata = data["metadata"]
            self.texts = data["texts"]
            self.bm25.fit(self.texts)
        print(f"[vector_store] Loaded index ← {path} ({self.index.ntotal} vectors)")
