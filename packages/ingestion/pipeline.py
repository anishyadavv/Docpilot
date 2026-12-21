"""Idempotent ingestion pipeline with optional retry/DLQ queue."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from typing import Any

from packages.core.llm import LLMProvider
from packages.core.security import validate_tenant_id
from packages.ingestion.chunkers import ChunkStrategy, chunk_text
from packages.ingestion.parsers import parse_document
from packages.ingestion.queue import IngestionQueue
from packages.retrieval.store import SQLiteVectorStore, StoredChunk


@dataclass
class IngestResult:
    doc_id: str
    tenant_id: str
    filename: str
    status: str  # "indexed" | "updated" | "skipped_duplicate" | "dlq"
    version: int
    chunk_count: int
    job_id: str = "direct"
    error: str | None = None


class IngestionPipeline:
    def __init__(
        self,
        store: SQLiteVectorStore,
        llm: LLMProvider,
        queue: IngestionQueue | None = None,
    ) -> None:
        self.store = store
        self.llm = llm
        self.queue = queue

    def ingest(
        self,
        *,
        tenant_id: str,
        filename: str,
        content: bytes,
        strategy: ChunkStrategy = "fixed",
    ) -> IngestResult:
        tenant_id = validate_tenant_id(tenant_id)
        content_hash = hashlib.sha256(content).hexdigest()
        existing = self.store.get_document(tenant_id, filename, strategy)

        if existing and existing["content_hash"] == content_hash:
            return IngestResult(
                doc_id=existing["doc_id"],
                tenant_id=tenant_id,
                filename=filename,
                status="skipped_duplicate",
                version=int(existing["version"]),
                chunk_count=int(existing["chunk_count"]),
                job_id="idempotent-noop",
            )

        def _execute() -> dict[str, Any]:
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
                    tenant_id=tenant_id,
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
                tenant_id=tenant_id,
                filename=filename,
                file_type=parsed.file_type,
                content_hash=content_hash,
                strategy=strategy,
                chunks=stored,
            )
            return {
                "doc_id": active_doc_id,
                "version": version,
                "chunk_count": len(stored),
                "status": "updated" if existing else "indexed",
            }

        if self.queue is None:
            out = _execute()
            return IngestResult(
                doc_id=out["doc_id"],
                tenant_id=tenant_id,
                filename=filename,
                status=out["status"],
                version=out["version"],
                chunk_count=out["chunk_count"],
            )

        job = self.queue.enqueue(tenant_id, filename)
        job_status, out, err = self.queue.process_with_retries(job.job_id, _execute)
        if job_status == "dlq" or out is None:
            return IngestResult(
                doc_id="",
                tenant_id=tenant_id,
                filename=filename,
                status="dlq",
                version=0,
                chunk_count=0,
                job_id=job.job_id,
                error=err,
            )
        return IngestResult(
            doc_id=out["doc_id"],
            tenant_id=tenant_id,
            filename=filename,
            status=out["status"],
            version=out["version"],
            chunk_count=out["chunk_count"],
            job_id=job.job_id,
        )
