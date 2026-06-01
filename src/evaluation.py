"""
Evaluation Module
=================
Lightweight RAG evaluation metrics — no RAGAS dependency required.

Metrics
-------
  context_recall      : fraction of ground-truth answer tokens found in retrieved context
  answer_similarity   : cosine similarity between generated answer and ground truth
  faithfulness_score  : fraction of answer sentences traceable to context
  mrr                 : mean reciprocal rank (if ground-truth doc IDs provided)

Usage
-----
    from src.evaluation import evaluate_rag, print_report

    results = evaluate_rag(chain, eval_set, embedder)
    print_report(results)
"""

from __future__ import annotations
import re
import math
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tokenise(text: str) -> List[str]:
    return re.findall(r"\b\w+\b", text.lower())


def _cosine(a: List[float], b: List[float]) -> float:
    dot  = sum(x * y for x, y in zip(a, b))
    na   = math.sqrt(sum(x * x for x in a))
    nb   = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _token_overlap(ref: str, hyp: str) -> float:
    """Fraction of reference tokens present in hypothesis."""
    ref_toks = set(_tokenise(ref))
    hyp_toks = set(_tokenise(hyp))
    if not ref_toks:
        return 1.0
    return len(ref_toks & hyp_toks) / len(ref_toks)


def _faithfulness(answer: str, context: str) -> float:
    """
    Sentence-level faithfulness:
    for each sentence in the answer, check if > 50% of its tokens
    appear in the context.
    """
    sentences = [s.strip() for s in re.split(r"[.!?]", answer) if s.strip()]
    if not sentences:
        return 0.0
    ctx_tokens = set(_tokenise(context))
    faithful = 0
    for sent in sentences:
        sent_toks = set(_tokenise(sent))
        if not sent_toks:
            continue
        overlap = len(sent_toks & ctx_tokens) / len(sent_toks)
        if overlap >= 0.5:
            faithful += 1
    return faithful / len(sentences)


# ---------------------------------------------------------------------------
# Per-sample evaluation
# ---------------------------------------------------------------------------

def evaluate_sample(
    result: Dict[str, Any],
    ground_truth: str,
    embedder,
    ground_truth_source: Optional[str] = None,
) -> Dict[str, float]:
    """
    Evaluate a single RAG result.

    Args:
        result:               output from RAGChain.query()
        ground_truth:         expected answer string
        embedder:             BaseEmbedder (for semantic similarity)
        ground_truth_source:  optional source filename for MRR calculation
    Returns:
        dict of metric names → float scores (0–1)
    """
    answer  = result.get("answer", "")
    chunks  = result.get("chunks", [])
    sources = result.get("sources", [])

    # Context recall: how much of ground truth is in retrieved context
    full_context = " ".join(c.get("text", "") for c in chunks)
    context_recall = _token_overlap(ground_truth, full_context)

    # Answer similarity: embedding cosine
    try:
        ans_vec = embedder.embed([answer, ground_truth])
        ans_similarity = _cosine(ans_vec[0], ans_vec[1])
    except Exception:
        ans_similarity = _token_overlap(ground_truth, answer)

    # Faithfulness
    faithfulness = _faithfulness(answer, full_context)

    # MRR (if ground_truth_source provided)
    mrr = 0.0
    if ground_truth_source:
        for rank, src in enumerate(sources, start=1):
            if ground_truth_source in src:
                mrr = 1.0 / rank
                break

    return {
        "context_recall":   round(context_recall,  4),
        "answer_similarity": round(ans_similarity, 4),
        "faithfulness":      round(faithfulness,   4),
        "mrr":               round(mrr,            4),
    }


# ---------------------------------------------------------------------------
# Batch evaluation
# ---------------------------------------------------------------------------

def evaluate_rag(
    chain,
    eval_set: List[Dict[str, Any]],
    embedder,
) -> List[Dict[str, Any]]:
    """
    Run evaluation over an eval set.

    eval_set format:
        [
            {
                "question":            "What is the leave policy?",
                "ground_truth":        "Employees get 20 days of annual leave.",
                "ground_truth_source": "hr_policy.pdf",   # optional
            },
            ...
        ]

    Returns list of dicts with question + metrics.
    """
    results = []
    for i, sample in enumerate(eval_set):
        print(f"[eval] Sample {i+1}/{len(eval_set)}: {sample['question'][:60]} …")
        rag_result = chain.query(sample["question"])
        chain.reset_history()   # fresh context per eval sample

        metrics = evaluate_sample(
            rag_result,
            sample["ground_truth"],
            embedder,
            ground_truth_source=sample.get("ground_truth_source"),
        )
        results.append({
            "question":         sample["question"],
            "answer":           rag_result["answer"],
            "ground_truth":     sample["ground_truth"],
            **metrics,
        })

    return results


def print_report(results: List[Dict[str, Any]]) -> None:
    """Pretty-print aggregate evaluation report."""
    if not results:
        print("No results to report.")
        return

    metrics = ["context_recall", "answer_similarity", "faithfulness", "mrr"]
    print("\n" + "=" * 60)
    print("  RAG EVALUATION REPORT")
    print("=" * 60)
    for m in metrics:
        vals = [r[m] for r in results if m in r]
        avg  = sum(vals) / len(vals) if vals else 0.0
        print(f"  {m:<22} avg = {avg:.4f}  (n={len(vals)})")
    print("=" * 60)
    print(f"  Total samples evaluated: {len(results)}")
    print("=" * 60 + "\n")
