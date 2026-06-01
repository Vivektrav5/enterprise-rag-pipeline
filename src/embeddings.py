"""
Embedding Module
Supports two backends:
  - "openai"  : text-embedding-3-small (requires OPENAI_API_KEY)
  - "local"   : sentence-transformers/all-MiniLM-L6-v2 (CPU-friendly, free)

Usage:
    embedder = get_embedder("local")          # or "openai"
    vecs = embedder.embed(["hello", "world"])
"""

from __future__ import annotations
import os
from abc import ABC, abstractmethod
from typing import List


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class BaseEmbedder(ABC):
    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Return a list of float vectors, one per input text."""

    def embed_query(self, text: str) -> List[float]:
        return self.embed([text])[0]


# ---------------------------------------------------------------------------
# OpenAI backend
# ---------------------------------------------------------------------------

class OpenAIEmbedder(BaseEmbedder):
    def __init__(self, model: str = "text-embedding-3-small", batch_size: int = 128):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai>=1.0 is required: pip install openai")
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.model = model
        self.batch_size = batch_size

    def embed(self, texts: List[str]) -> List[List[float]]:
        results: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            resp = self.client.embeddings.create(model=self.model, input=batch)
            results.extend([item.embedding for item in resp.data])
        return results


# ---------------------------------------------------------------------------
# Local / sentence-transformers backend  (default, no API key needed)
# ---------------------------------------------------------------------------

class LocalEmbedder(BaseEmbedder):
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers is required: pip install sentence-transformers"
            )
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: List[str]) -> List[List[float]]:
        vecs = self.model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        return vecs.tolist()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_embedder(backend: str = "local", **kwargs) -> BaseEmbedder:
    """
    Args:
        backend: "local" (default, free) or "openai" (requires API key)
        **kwargs: forwarded to the embedder constructor
    Returns:
        BaseEmbedder instance
    """
    backend = backend.lower()
    if backend == "openai":
        return OpenAIEmbedder(**kwargs)
    elif backend == "local":
        return LocalEmbedder(**kwargs)
    else:
        raise ValueError(f"Unknown backend '{backend}'. Choose 'local' or 'openai'.")
