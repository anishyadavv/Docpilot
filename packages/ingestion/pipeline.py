"""Idempotent ingestion pipeline: hash -> parse -> chunk -> embed -> upsert."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass

from packages.core.llm import LLMProvider
from packages.ingestion.chunkers import ChunkStrategy, chunk_text
from packages.ingestion.parsers import parse_document
from packages.retrieval.store import SQLiteVectorStore, StoredChunk


@dataclass
class IngestResult:
    doc_id: str
    filename: str
    status: str  # "indexed" | "updated" | "skipped_duplicate"
    version: int
    chunk_count: int


class IngestionPipeline:
    def __init__(self, store: SQLiteVectorStore, llm: LLMProvider) -> None:
        self.store = store
        self.llm = llm

    def ingest(
        self,
        *,
        filename: str,
        content: bytes,
        strategy: ChunkStrategy = "fixed",
    ) -> IngestResult:
        content_hash = hashlib.sha256(content).hexdigest()
        existing = self.store.get_document(filename, strategy)

        # Idempotency check: skip identical files so retries never duplicate chunks
        if existing and existing["content_hash"] == content_hash:
            return IngestResult(
                doc_id=existing["doc_id"],
                filename=filename,
                status="skipped_duplicate",
                version=int(existing["version"]),
                chunk_count=int(existing["chunk_count"]),
            )

        parsed = parse_document(filename, content)
        if not parsed.text.strip():
            raise ValueError(f"Document '{filename}' contains no extractable text")

        chunks = chunk_text(
            parsed.text,
            strategy=strategy,
            embed_fn=self.llm.embed if strategy == "semantic" else None,
        )
        embeddings = self.llm.embed([c.text for c in chunks])

        doc_id = existing["doc_id"] if existing else f"doc-{uuid.uuid4().hex[:12]}"
        stored = [
            StoredChunk(
                chunk_id=f"{doc_id}-c{c.chunk_index:03d}",
                doc_id=doc_id,
                filename=filename,
                chunk_index=c.chunk_index,
                text=c.text,
                parent_text=c.parent_text,
                section=c.section,
                strategy=strategy,
                embedding=emb,
            )
            for c, emb in zip(chunks, embeddings, strict=True)
        ]

        active_doc_id, version = self.store.upsert_document(
            doc_id=doc_id,
            filename=filename,
            file_type=parsed.file_type,
            content_hash=content_hash,
            strategy=strategy,
            chunks=stored,
        )
        return IngestResult(
            doc_id=active_doc_id,
            filename=filename,
            status="updated" if existing else "indexed",
            version=version,
            chunk_count=len(stored),
        )
