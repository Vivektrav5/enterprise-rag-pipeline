"""
RAG Chain Module
================
Combines retrieval (VectorStore) with LLM generation.

Supports:
  - OpenAI  (GPT-4o, GPT-4-turbo, GPT-3.5-turbo)
  - Anthropic Claude  (claude-3-5-sonnet, claude-3-haiku)
  - Local / Ollama  (any model served at localhost:11434)

Usage
-----
    from src.rag_chain import RAGChain, get_llm
    from src.vector_store import VectorStore
    from src.embeddings import get_embedder

    embedder = get_embedder("local")
    store    = VectorStore(embedder, index_path="data/faiss.index")

    llm  = get_llm("openai", model="gpt-4o")
    chain = RAGChain(store, llm, top_k=5)

    answer = chain.query("What is the refund policy?")
    print(answer["answer"])
"""

from __future__ import annotations
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert Enterprise Knowledge Assistant.
Answer the user's question using ONLY the context provided below.
If the context does not contain enough information, say:
"I don't have enough information in the provided documents to answer this question."

Rules:
- Be concise and factual.
- Cite the source document name when relevant (e.g. [Source: policy.pdf]).
- Do NOT hallucinate facts not present in the context.
- Structure your answer with bullet points when listing multiple items.
"""


def _build_context(chunks: List[Dict[str, Any]], max_chars: int = 6000) -> str:
    """Concatenate retrieved chunks into a single context string."""
    lines: List[str] = []
    total = 0
    for chunk in chunks:
        source = chunk.get("source", "unknown")
        text   = chunk.get("text", "")
        block  = f"[Source: {source}]\n{text}"
        if total + len(block) > max_chars:
            break
        lines.append(block)
        total += len(block)
    return "\n\n---\n\n".join(lines)


# ---------------------------------------------------------------------------
# LLM backends
# ---------------------------------------------------------------------------

class BaseLLM(ABC):
    @abstractmethod
    def complete(self, system: str, user: str) -> str:
        """Single-turn completion. Returns the assistant reply as a string."""


class OpenAILLM(BaseLLM):
    def __init__(self, model: str = "gpt-4o", temperature: float = 0.0, max_tokens: int = 1024):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai>=1.0 required: pip install openai")
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, system: str, user: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
        )
        return resp.choices[0].message.content.strip()


class ClaudeLLM(BaseLLM):
    def __init__(self, model: str = "claude-3-5-sonnet-20241022", max_tokens: int = 1024):
        try:
            import anthropic
        except ImportError:
            raise ImportError("anthropic required: pip install anthropic")
        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        self.model = model
        self.max_tokens = max_tokens

    def complete(self, system: str, user: str) -> str:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return resp.content[0].text.strip()


class OllamaLLM(BaseLLM):
    """Local Ollama server (e.g. llama3, mistral). No API key required."""
    def __init__(self, model: str = "llama3", base_url: str = "http://localhost:11434"):
        try:
            import requests
            self._requests = requests
        except ImportError:
            raise ImportError("requests required: pip install requests")
        self.model = model
        self.base_url = base_url

    def complete(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "prompt": f"{system}\n\nUser: {user}\nAssistant:",
            "stream": False,
        }
        resp = self._requests.post(f"{self.base_url}/api/generate", json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()


def get_llm(provider: str = "openai", **kwargs) -> BaseLLM:
    """
    Factory for LLM backends.

    Args:
        provider: "openai" | "claude" | "ollama"
        **kwargs: forwarded to the LLM constructor (model, temperature, etc.)
    """
    p = provider.lower()
    if p == "openai":
        return OpenAILLM(**kwargs)
    elif p in ("claude", "anthropic"):
        return ClaudeLLM(**kwargs)
    elif p == "ollama":
        return OllamaLLM(**kwargs)
    else:
        raise ValueError(f"Unknown provider '{provider}'. Choose openai | claude | ollama.")


# ---------------------------------------------------------------------------
# RAG Chain
# ---------------------------------------------------------------------------

class RAGChain:
    def __init__(
        self,
        vector_store,
        llm: BaseLLM,
        top_k: int = 5,
        use_hybrid: bool = True,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ):
        """
        Args:
            vector_store:  VectorStore instance (already built / loaded)
            llm:           BaseLLM instance
            top_k:         number of chunks to retrieve per query
            use_hybrid:    dense + BM25 hybrid retrieval (recommended)
            conversation_history: optional list of {"role": "user"|"assistant", "content": str}
        """
        self.store    = vector_store
        self.llm      = llm
        self.top_k    = top_k
        self.use_hybrid = use_hybrid
        self.history: List[Dict[str, str]] = conversation_history or []

    def query(self, question: str) -> Dict[str, Any]:
        """
        Run a single RAG query.

        Returns dict:
            {
                "question": str,
                "answer": str,
                "sources": List[str],
                "chunks": List[dict],
            }
        """
        # 1. Retrieve
        chunks = self.store.search(question, top_k=self.top_k, use_hybrid=self.use_hybrid)

        # 2. Build context
        context = _build_context(chunks)

        # 3. Build user message (inject conversation history for multi-turn)
        history_str = ""
        if self.history:
            turns = "\n".join(
                f"{t['role'].capitalize()}: {t['content']}" for t in self.history[-6:]
            )
            history_str = f"\n\nConversation so far:\n{turns}\n"

        user_message = (
            f"Context documents:\n\n{context}"
            f"{history_str}"
            f"\n\nQuestion: {question}"
        )

        # 4. Generate
        answer = self.llm.complete(SYSTEM_PROMPT, user_message)

        # 5. Update history
        self.history.append({"role": "user",      "content": question})
        self.history.append({"role": "assistant",  "content": answer})

        sources = list(dict.fromkeys(c.get("source", "") for c in chunks))

        return {
            "question": question,
            "answer":   answer,
            "sources":  sources,
            "chunks":   chunks,
        }

    def reset_history(self) -> None:
        """Clear conversation history (start fresh)."""
        self.history = []
