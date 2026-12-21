"""Vector similarity search over tenant-filtered chunks using NumPy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from packages.core.llm import LLMProvider
from packages.retrieval.store import SQLiteVectorStore, StoredChunk


@dataclass
class ScoredChunk:
    chunk: StoredChunk
    score: float


def cosine_top_k(
    query_vec: list[float],
    chunks: list[StoredChunk],
    top_k: int = 5,
) -> list[ScoredChunk]:
    """Compute vectorized cosine similarity and return top_k chunks."""
    if not chunks or not query_vec:
        return []

    q = np.asarray(query_vec, dtype=np.float32)
    matrix = np.asarray([c.embedding for c in chunks], dtype=np.float32)

    q_norm = np.linalg.norm(q)
    m_norms = np.linalg.norm(matrix, axis=1)
    denom = np.where(m_norms == 0.0, 1.0, m_norms * (q_norm or 1.0))
    scores = (matrix @ q) / denom

    k = min(top_k, len(chunks))
    top_indices = np.argsort(scores)[::-1][:k]
    return [
        ScoredChunk(chunk=chunks[int(i)], score=round(float(scores[int(i)]), 6))
        for i in top_indices
    ]


class VectorRetriever:
    """Naive dense retriever scoped strictly by tenant_id."""

    def __init__(self, store: SQLiteVectorStore, llm: LLMProvider) -> None:
        self.store = store
        self.llm = llm

    def retrieve(
        self,
        *,
        tenant_id: str,
        query: str,
        top_k: int = 5,
        strategy: str | None = "fixed",
    ) -> list[ScoredChunk]:
        chunks = self.store.list_chunks(tenant_id=tenant_id, strategy=strategy)
        if not chunks:
            return []
        query_vec = self.llm.embed([query])[0]
        return cosine_top_k(query_vec, chunks, top_k=top_k)
