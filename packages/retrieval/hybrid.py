"""Hybrid retrieval: vector cosine + BM25 + RRF + reranking + query rewriting."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from packages.core.llm import ChatMessage, LLMProvider, generate_structured
from packages.ingestion.chunkers import ChunkStrategy
from packages.retrieval.bm25 import BM25Index, tokenize
from packages.retrieval.store import SQLiteVectorStore, StoredChunk

RetrievalMode = Literal["vector", "bm25", "hybrid"]


@dataclass
class RetrievedChunk:
    chunk: StoredChunk
    score: float
    vector_score: float
    bm25_score: float
    rerank_score: float = 0.0
    rank_sources: dict[str, int] = field(default_factory=dict)


@dataclass
class RetrievalConfig:
    mode: RetrievalMode = "hybrid"
    strategy: ChunkStrategy | None = None
    top_k: int = 5
    use_reranker: bool = True
    use_query_rewrite: bool = False
    rrf_k: int = 60


class _RewrittenQuery(BaseModel):
    standalone_query: str = Field(min_length=2, max_length=300)


def reciprocal_rank_fusion(ranked_lists: list[list[str]], k: int = 60) -> dict[str, float]:
    """Merge ranked ID lists using RRF: sum(1 / (k + rank))."""
    scores: dict[str, float] = {}
    for ranking in ranked_lists:
        for rank_idx, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank_idx)
    return scores


def _cosine_all(query_vec: list[float], chunks: list[StoredChunk]) -> list[float]:
    q = np.asarray(query_vec, dtype=np.float32)
    mat = np.asarray([c.embedding for c in chunks], dtype=np.float32)
    q_norm = np.linalg.norm(q) or 1.0
    m_norms = np.linalg.norm(mat, axis=1)
    denom = np.where(m_norms == 0.0, 1.0, m_norms * q_norm)
    return [float(x) for x in ((mat @ q) / denom)]


class HybridRetriever:
    """Tenant-isolated hybrid retriever combining BM25, dense vectors, RRF, and reranking."""

    def __init__(self, store: SQLiteVectorStore, llm: LLMProvider) -> None:
        self.store = store
        self.llm = llm

    def rewrite_query(self, query: str, history: list[dict[str, str]] | None = None) -> str:
        """Use the fast model tier to turn follow-ups into standalone search queries."""
        if not history:
            return query
        recent = "\n".join(f"{m['role']}: {m['content'][:160]}" for m in history[-4:])
        try:
            parsed, _ = generate_structured(
                self.llm,
                messages=[
                    ChatMessage(
                        role="system",
                        content=(
                            "Rewrite the latest question into a standalone search query. "
                            "Preserve all error codes and identifiers."
                        ),
                    ),
                    ChatMessage(role="user", content=f"History:\n{recent}\n\nQuery: {query}"),
                ],
                response_model=_RewrittenQuery,
                model_tier="fast",
                max_retries=1,
            )
            return parsed.standalone_query
        except Exception:
            return query

    def retrieve(
        self,
        *,
        tenant_id: str,
        query: str,
        config: RetrievalConfig | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> tuple[str, list[RetrievedChunk]]:
        cfg = config or RetrievalConfig()
        effective_query = self.rewrite_query(query, history) if cfg.use_query_rewrite else query

        chunks = self.store.list_chunks(tenant_id=tenant_id, strategy=cfg.strategy)
        if not chunks:
            return effective_query, []

        q_vec = self.llm.embed([effective_query])[0]
        vec_scores = _cosine_all(q_vec, chunks)
        bm25_scores = BM25Index([f"{c.section} {c.text}" for c in chunks]).score_all(
            effective_query
        )

        by_id = {c.chunk_id: c for c in chunks}
        vec_map = {c.chunk_id: s for c, s in zip(chunks, vec_scores, strict=True)}
        bm25_map = {c.chunk_id: s for c, s in zip(chunks, bm25_scores, strict=True)}

        vec_ranked = [cid for cid, _ in sorted(vec_map.items(), key=lambda kv: kv[1], reverse=True)]
        bm25_ranked = [
            cid for cid, s in sorted(bm25_map.items(), key=lambda kv: kv[1], reverse=True) if s > 0
        ]

        if cfg.mode == "vector":
            scored = [(cid, vec_map[cid]) for cid in vec_ranked]
        elif cfg.mode == "bm25":
            scored = [(cid, bm25_map[cid]) for cid in bm25_ranked]
        else:
            fused = reciprocal_rank_fusion([vec_ranked[:25], bm25_ranked[:25]], k=cfg.rrf_k)
            scored = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)

        vec_pos = {cid: i + 1 for i, cid in enumerate(vec_ranked)}
        bm25_pos = {cid: i + 1 for i, cid in enumerate(bm25_ranked)}
        candidates = [
            RetrievedChunk(
                chunk=by_id[cid],
                score=round(base_score, 6),
                vector_score=round(vec_map[cid], 6),
                bm25_score=round(bm25_map[cid], 6),
                rank_sources={
                    "vector_rank": vec_pos.get(cid, 999),
                    "bm25_rank": bm25_pos.get(cid, 999),
                },
            )
            for cid, base_score in scored[: max(cfg.top_k * 3, 12)]
        ]

        if cfg.use_reranker and candidates:
            candidates = self._rerank(effective_query, candidates)
        return effective_query, candidates[: cfg.top_k]

    @staticmethod
    def _rerank(query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Second-stage reranker combining term coverage, exact codes, vector, and BM25."""
        q_tokens = set(tokenize(query))
        exact_codes = set(re.findall(r"\b[A-Z]{2,}-\d+(?:-[A-Z0-9]+)*\b", query))
        max_bm25 = max((c.bm25_score for c in candidates), default=1.0) or 1.0

        for item in candidates:
            haystack = f"{item.chunk.section} {item.chunk.text}"
            h_tokens = set(tokenize(haystack))
            coverage = len(q_tokens & h_tokens) / max(1, len(q_tokens))
            exact_bonus = 0.25 if any(code in haystack for code in exact_codes) else 0.0
            norm_bm25 = item.bm25_score / max_bm25
            item.rerank_score = round(
                0.45 * coverage
                + 0.25 * max(0.0, item.vector_score)
                + 0.20 * norm_bm25
                + exact_bonus,
                6,
            )
            item.score = item.rerank_score

        return sorted(candidates, key=lambda c: c.rerank_score, reverse=True)
