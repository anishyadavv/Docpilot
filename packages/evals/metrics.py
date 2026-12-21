"""Retrieval and generation evaluation metrics."""

from __future__ import annotations

import math
import re

_STOPWORDS = {
    "the",
    "is",
    "are",
    "was",
    "were",
    "a",
    "an",
    "and",
    "or",
    "to",
    "of",
    "in",
    "on",
    "for",
    "with",
    "by",
    "as",
    "at",
    "from",
    "that",
    "this",
    "what",
    "when",
    "how",
    "why",
    "who",
    "which",
    "does",
    "do",
    "can",
}


def _terms(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9][a-z0-9_-]*", text.lower())
    return {t for t in tokens if len(t) > 1 and t not in _STOPWORDS}


def recall_at_k(retrieved: list[str], relevant: list[str], k: int = 5) -> float:
    """Fraction of relevant sources found anywhere in the top-k retrieved list."""
    if not relevant:
        return 1.0
    top_k = set(retrieved[:k])
    rel_set = set(relevant)
    hits = sum(1 for item in rel_set if item in top_k)
    return hits / len(rel_set)


def reciprocal_rank(retrieved: list[str], relevant: list[str]) -> float:
    """1 / rank of the FIRST relevant item (0.0 if none found)."""
    rel_set = set(relevant)
    for rank, item in enumerate(retrieved, start=1):
        if item in rel_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: list[str], k: int = 5) -> float:
    """Order-aware ranking metric discounting relevant hits lower in the list."""
    if not relevant:
        return 1.0
    rel_set = set(relevant)
    seen: set[str] = set()
    dcg = 0.0
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in rel_set and item not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(item)
    ideal_hits = min(len(rel_set), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def lexical_faithfulness(answer: str, contexts: list[str]) -> float:
    """Heuristic groundedness: share of answer content terms present in retrieved context."""
    if not answer.strip():
        return 0.0
    if "i don't know" in answer.lower():
        return 1.0
    ans_terms = _terms(answer)
    if not ans_terms:
        return 1.0
    ctx_terms = _terms(" ".join(contexts))
    return round(len(ans_terms & ctx_terms) / len(ans_terms), 4)


def answer_relevance(answer: str, expected_keywords: list[str]) -> float:
    """Check whether non-refusal answer includes expected factual keywords."""
    if "i don't know" in answer.lower():
        return 0.0
    if not expected_keywords:
        return 1.0
    ans_lower = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in ans_lower)
    return round(hits / len(expected_keywords), 4)
