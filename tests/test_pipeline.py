"""
Unit tests — no API keys, no internet required.
Run: pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
import tempfile
from pathlib import Path

from src.ingestion import chunk_text, ingest_documents


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

class TestChunking:
    def test_basic_chunk(self):
        text = "Hello world. " * 100
        chunks = chunk_text(text, chunk_size=100, chunk_overlap=20)
        assert len(chunks) > 1
        for c in chunks:
            assert len(c) <= 110   # allow slight overshoot at word boundaries

    def test_small_text_single_chunk(self):
        text = "Short text."
        chunks = chunk_text(text, chunk_size=512, chunk_overlap=64)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_overlap_present(self):
        # Two paragraphs both > chunk_size/2 so they must split
        para = "word " * 60   # 300 chars
        text = para + "\n\n" + para
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=50)
        assert len(chunks) >= 2


class TestIngestDocuments:
    def test_txt_ingestion(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "sample.txt"
            f.write_text("This is a sample document.\n\nIt has two paragraphs.")
            records = ingest_documents(d, chunk_size=512, chunk_overlap=64)
        assert len(records) >= 1
        assert records[0]["source"].endswith("sample.txt")
        assert "sample document" in records[0]["text"]

    def test_md_ingestion(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "notes.md"
            f.write_text("# Title\n\nContent paragraph here.")
            records = ingest_documents(d)
        assert any("Content paragraph" in r["text"] for r in records)

    def test_empty_directory(self):
        with tempfile.TemporaryDirectory() as d:
            records = ingest_documents(d)
        assert records == []

    def test_doc_ids_unique(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "big.txt"
            f.write_text(("paragraph content here.\n\n") * 100)
            records = ingest_documents(d, chunk_size=100)
        ids = [r["doc_id"] for r in records]
        assert len(ids) == len(set(ids)), "doc_ids must be unique"


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------

class TestBM25:
    def test_relevance(self):
        from src.vector_store import BM25
        bm25 = BM25()
        corpus = [
            "leave policy annual days vacation",
            "invoice payment terms net thirty",
            "budget approval procurement vendor",
        ]
        bm25.fit(corpus)
        results = bm25.search("annual leave days", top_k=3)
        top_idx = results[0][0]
        assert top_idx == 0   # first doc should be most relevant

    def test_unknown_query_returns_zero(self):
        from src.vector_store import BM25
        bm25 = BM25()
        bm25.fit(["hello world", "foo bar"])
        results = bm25.search("zzzzzzzzz nonexistent query", top_k=2)
        for _, score in results:
            assert score == 0.0


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

class TestEvaluation:
    def test_token_overlap_perfect(self):
        from src.evaluation import _token_overlap
        assert _token_overlap("hello world", "hello world") == 1.0

    def test_token_overlap_zero(self):
        from src.evaluation import _token_overlap
        assert _token_overlap("apple banana", "car truck") == 0.0

    def test_faithfulness_all_faithful(self):
        from src.evaluation import _faithfulness
        context = "employees get 20 days of annual leave per year available"
        answer  = "Employees get 20 days. Leave is annual."
        score   = _faithfulness(answer, context)
        assert score >= 0.5

    def test_faithfulness_hallucination(self):
        from src.evaluation import _faithfulness
        context = "the sky is blue"
        answer  = "quantum entanglement photon spin resonance neutrino cascade"
        score   = _faithfulness(answer, context)
        assert score < 0.3
