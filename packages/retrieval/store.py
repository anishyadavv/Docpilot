"""Multi-tenant SQLite store for documents and chunk embeddings.

Local zero-AWS equivalent of OpenSearch Serverless / pgvector + DynamoDB.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from packages.core.security import validate_tenant_id


@dataclass
class StoredChunk:
    chunk_id: str
    doc_id: str
    tenant_id: str
    filename: str
    chunk_index: int
    text: str
    section: str
    strategy: str
    embedding: list[float]
    parent_text: str | None = None


class SQLiteVectorStore:
    """Stores documents, version hashes, and tenant-isolated chunk vectors."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    UNIQUE(tenant_id, filename, strategy)
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    tenant_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    parent_text TEXT,
                    section TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    embedding_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_tenant ON chunks(tenant_id);

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    messages_json TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, tenant_id)
                );
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(chunks)").fetchall()}
            if "parent_text" not in cols:
                conn.execute("ALTER TABLE chunks ADD COLUMN parent_text TEXT")

    def get_document(self, tenant_id: str, filename: str, strategy: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM documents
                WHERE tenant_id = ? AND filename = ? AND strategy = ?
                """,
                (tenant_id, filename, strategy),
            ).fetchone()
        return dict(row) if row else None

    def upsert_document(
        self,
        *,
        doc_id: str,
        tenant_id: str,
        filename: str,
        file_type: str,
        content_hash: str,
        strategy: str,
        chunks: list[StoredChunk],
    ) -> tuple[str, int]:
        """Atomically insert or update a document and replace any stale chunks."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT doc_id, version FROM documents
                WHERE tenant_id = ? AND filename = ? AND strategy = ?
                """,
                (tenant_id, filename, strategy),
            ).fetchone()

            if existing:
                active_doc_id = existing["doc_id"]
                version = int(existing["version"]) + 1
                conn.execute("DELETE FROM chunks WHERE doc_id = ?", (active_doc_id,))
                conn.execute(
                    """
                    UPDATE documents
                    SET content_hash = ?, version = ?, chunk_count = ?, updated_at = ?
                    WHERE doc_id = ?
                    """,
                    (content_hash, version, len(chunks), now, active_doc_id),
                )
            else:
                active_doc_id = doc_id
                version = 1
                conn.execute(
                    """
                    INSERT INTO documents (
                        doc_id, tenant_id, filename, file_type, content_hash,
                        strategy, version, chunk_count, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        active_doc_id,
                        tenant_id,
                        filename,
                        file_type,
                        content_hash,
                        strategy,
                        version,
                        len(chunks),
                        now,
                    ),
                )

            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, tenant_id, filename, chunk_index,
                    text,parent_text, section, strategy, embedding_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id,
                        active_doc_id,
                        tenant_id,
                        c.filename,
                        c.chunk_index,
                        c.text,
                        c.parent_text,
                        c.section,
                        c.strategy,
                        json.dumps(c.embedding),
                    )
                    for c in chunks
                ],
            )
        return active_doc_id, version

    def list_chunks(self, tenant_id: str, strategy: str | None = None) -> list[StoredChunk]:
        """Enforce tenant_id filter in SQL before returning any chunk."""
        tenant_id = validate_tenant_id(tenant_id)
        query = "SELECT * FROM chunks WHERE tenant_id = ?"
        params: list[str] = [tenant_id]
        if strategy:
            query += " AND strategy = ?"
            params.append(strategy)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            StoredChunk(
                chunk_id=r["chunk_id"],
                doc_id=r["doc_id"],
                tenant_id=r["tenant_id"],
                filename=r["filename"],
                chunk_index=r["chunk_index"],
                text=r["text"],
                parent_text=r["parent_text"],
                section=r["section"],
                strategy=r["strategy"],
                embedding=json.loads(r["embedding_json"]),
            )
            for r in rows
        ]

    def list_documents(self, tenant_id: str) -> list[dict[str, Any]]:
        tenant_id = validate_tenant_id(tenant_id)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT doc_id, tenant_id, filename, file_type, content_hash,
                       strategy, version, chunk_count, updated_at
                FROM documents
                WHERE tenant_id = ?
                ORDER BY updated_at DESC
                """,
                (tenant_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_document(self, tenant_id: str, doc_id: str) -> bool:
        tenant_id = validate_tenant_id(tenant_id)
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM documents WHERE doc_id = ? AND tenant_id = ?",
                (doc_id, tenant_id),
            )
            return cur.rowcount > 0

    def append_session_turn(
        self,
        tenant_id: str,
        session_id: str,
        role: str,
        content: str,
        ttl_seconds: int = 3600,
    ) -> list[dict[str, str]]:
        """Persist bounded conversation memory with TTL (local DynamoDB equivalent)."""
        tenant_id = validate_tenant_id(tenant_id)
        now = datetime.now(timezone.utc)
        expires = (now + timedelta(seconds=ttl_seconds)).isoformat()
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now.isoformat(),))
            row = conn.execute(
                "SELECT messages_json FROM sessions WHERE session_id = ? AND tenant_id = ?",
                (session_id, tenant_id),
            ).fetchone()
            history: list[dict[str, str]] = json.loads(row["messages_json"]) if row else []
            history.append({"role": role, "content": content})
            history = history[-12:]
            conn.execute(
                """
                INSERT INTO sessions (session_id, tenant_id, messages_json, expires_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id, tenant_id)
                DO UPDATE SET messages_json = excluded.messages_json,
                              expires_at = excluded.expires_at
                """,
                (session_id, tenant_id, json.dumps(history), expires),
            )
        return history

    def get_session_history(self, tenant_id: str, session_id: str) -> list[dict[str, str]]:
        tenant_id = validate_tenant_id(tenant_id)
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT messages_json FROM sessions
                WHERE session_id = ? AND tenant_id = ? AND expires_at > ?
                """,
                (session_id, tenant_id, now),
            ).fetchone()
        return json.loads(row["messages_json"]) if row else []
