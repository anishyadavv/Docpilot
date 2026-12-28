"""Exact TTL-LRU cache and tenant-scoped semantic similarity cache."""

from __future__ import annotations

import hashlib
import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return (dot / (na * nb)) if (na and nb) else 0.0


@dataclass
class _CacheEntry(Generic[T]):
    value: T
    expires_at: float


class TTLLRUCache(Generic[T]):
    """In-memory LRU cache with per-entry TTL expiration."""

    def __init__(self, max_size: int = 256, ttl_seconds: float = 300.0) -> None:
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, _CacheEntry[T]] = OrderedDict()

    def get(self, key: str) -> T | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        if time.monotonic() > entry.expires_at:
            del self._store[key]
            return None
        self._store.move_to_end(key)
        return entry.value

    def set(self, key: str, value: T) -> None:
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = _CacheEntry(
            value=value,
            expires_at=time.monotonic() + self.ttl_seconds,
        )
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)


@dataclass
class _SemanticEntry(Generic[T]):
    tenant_id: str
    embedding: list[float]
    value: T
    expires_at: float


class SemanticCache(Generic[T]):
    """Tenant-isolated semantic cache using cosine similarity threshold."""

    def __init__(
        self,
        similarity_threshold: float = 0.94,
        ttl_seconds: float = 300.0,
        max_entries: int = 256,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._entries: list[_SemanticEntry[T]] = []

    def lookup(self, tenant_id: str, query_embedding: list[float]) -> tuple[T, float] | None:
        now = time.monotonic()
        self._entries = [e for e in self._entries if e.expires_at > now]
        best_entry: _SemanticEntry[T] | None = None
        best_sim = -1.0
        for entry in self._entries:
            if entry.tenant_id != tenant_id:
                continue
            sim = cosine_similarity(query_embedding, entry.embedding)
            if sim >= self.similarity_threshold and sim > best_sim:
                best_sim = sim
                best_entry = entry
        return (best_entry.value, round(best_sim, 4)) if best_entry else None

    def store(self, tenant_id: str, query_embedding: list[float], value: T) -> None:
        self._entries.append(
            _SemanticEntry(
                tenant_id=tenant_id,
                embedding=query_embedding,
                value=value,
                expires_at=time.monotonic() + self.ttl_seconds,
            )
        )
        if len(self._entries) > self.max_entries:
            self._entries.pop(0)


def make_exact_cache_key(tenant_id: str, query: str, scope: str = "rag") -> str:
    normalized = " ".join(query.lower().strip().split())
    return hashlib.sha256(f"{tenant_id}:{scope}:{normalized}".encode()).hexdigest()
