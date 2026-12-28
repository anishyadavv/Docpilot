"""Chunking strategies: fixed (sentence-aware), semantic, and hierarchical."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from packages.core.llm import deterministic_embed, estimate_tokens

ChunkStrategy = Literal["fixed", "semantic", "hierarchical"]
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9#\[`])")


@dataclass
class TextChunk:
    chunk_index: int
    text: str
    token_count: int
    section: str = "General"
    strategy: ChunkStrategy = "fixed"
    parent_text: str | None = None


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return (dot / (na * nb)) if (na and nb) else 0.0


def split_sentences(text: str) -> list[str]:
    """Split text into sentences while keeping Markdown headings separate."""
    blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
    units: list[str] = []
    for block in blocks:
        buf: list[str] = []
        for line in block.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                if buf:
                    units.extend(_split_paragraph(" ".join(buf)))
                    buf = []
                units.append(stripped)
            elif stripped:
                buf.append(stripped)
        if buf:
            units.extend(_split_paragraph(" ".join(buf)))
    return units


def _split_paragraph(paragraph: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(paragraph) if p.strip()]
    return parts or [paragraph]


def chunk_text(
    text: str,
    strategy: ChunkStrategy = "fixed",
    max_tokens: int = 220,
    overlap_tokens: int = 40,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> list[TextChunk]:
    """Dispatch text to fixed, semantic, or hierarchical chunking."""
    if not text.strip():
        return []
    if strategy == "fixed":
        return fixed_chunk(text, max_tokens=max_tokens, overlap_tokens=overlap_tokens)
    if strategy == "semantic":
        return semantic_chunk(text, max_tokens=max_tokens, embed_fn=embed_fn)
    if strategy == "hierarchical":
        return hierarchical_chunk(
            text,
            parent_tokens=max_tokens * 2,
            child_tokens=max(90, max_tokens // 2),
            overlap_tokens=min(overlap_tokens, 25),
        )
    raise ValueError(f"Unknown chunking strategy: {strategy}")


def fixed_chunk(
    text: str,
    max_tokens: int = 220,
    overlap_tokens: int = 40,
) -> list[TextChunk]:
    """Pack sentences up to max_tokens, carrying trailing sentences for overlap."""
    units = split_sentences(text)
    chunks: list[TextChunk] = []
    current: list[str] = []
    current_tokens = 0
    current_section = "General"

    for unit in units:
        if unit.startswith("#"):
            current_section = unit.lstrip("#").strip()

        unit_tokens = estimate_tokens(unit)
        if current and current_tokens + unit_tokens > max_tokens:
            chunk_str = "\n".join(current)
            chunks.append(
                TextChunk(
                    chunk_index=len(chunks),
                    text=chunk_str,
                    token_count=estimate_tokens(chunk_str),
                    section=current_section,
                    strategy="fixed",
                )
            )
            overlap_buf: list[str] = []
            overlap_tok = 0
            for prev in reversed(current):
                pt = estimate_tokens(prev)
                if overlap_tok + pt > overlap_tokens:
                    break
                overlap_buf.insert(0, prev)
                overlap_tok += pt
            current = overlap_buf
            current_tokens = overlap_tok

        current.append(unit)
        current_tokens += unit_tokens

    if current:
        chunk_str = "\n".join(current)
        chunks.append(
            TextChunk(
                chunk_index=len(chunks),
                text=chunk_str,
                token_count=estimate_tokens(chunk_str),
                section=current_section,
                strategy="fixed",
            )
        )
    return chunks


def semantic_chunk(
    text: str,
    max_tokens: int = 220,
    min_tokens: int = 50,
    similarity_threshold: float = 0.12,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> list[TextChunk]:
    """Group adjacent sentences until topic similarity drops or max_tokens is reached."""
    units = split_sentences(text)
    if len(units) <= 1:
        return fixed_chunk(text, max_tokens=max_tokens, overlap_tokens=0)

    embedder = embed_fn or (lambda items: [deterministic_embed(x) for x in items])
    vectors = embedder(units)

    chunks: list[TextChunk] = []
    current = [units[0]]
    current_tokens = estimate_tokens(units[0])
    current_section = units[0].lstrip("#").strip() if units[0].startswith("#") else "General"

    for idx in range(1, len(units)):
        unit = units[idx]
        unit_tokens = estimate_tokens(unit)
        is_heading = unit.startswith("#")
        sim = _cosine(vectors[idx - 1], vectors[idx])

        should_split = (
            current_tokens + unit_tokens > max_tokens
            or (is_heading and current_tokens >= min_tokens)
            or (sim < similarity_threshold and current_tokens >= min_tokens)
        )
        if should_split:
            chunk_str = "\n".join(current)
            chunks.append(
                TextChunk(
                    chunk_index=len(chunks),
                    text=chunk_str,
                    token_count=estimate_tokens(chunk_str),
                    section=current_section,
                    strategy="semantic",
                )
            )
            current = []
            current_tokens = 0

        if is_heading:
            current_section = unit.lstrip("#").strip()
        current.append(unit)
        current_tokens += unit_tokens

    if current:
        chunk_str = "\n".join(current)
        chunks.append(
            TextChunk(
                chunk_index=len(chunks),
                text=chunk_str,
                token_count=estimate_tokens(chunk_str),
                section=current_section,
                strategy="semantic",
            )
        )
    return chunks


def hierarchical_chunk(
    text: str,
    parent_tokens: int = 440,
    child_tokens: int = 110,
    overlap_tokens: int = 25,
) -> list[TextChunk]:
    """Create parent windows and child chunks; index child, send parent to LLM."""
    parents = fixed_chunk(text, max_tokens=parent_tokens, overlap_tokens=40)
    results: list[TextChunk] = []
    for parent in parents:
        children = fixed_chunk(
            parent.text,
            max_tokens=child_tokens,
            overlap_tokens=overlap_tokens,
        )
        for child in children:
            results.append(
                TextChunk(
                    chunk_index=len(results),
                    text=child.text,
                    token_count=child.token_count,
                    section=child.section or parent.section,
                    strategy="hierarchical",
                    parent_text=parent.text,
                )
            )
    return results
