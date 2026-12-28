"""Local event-driven ingestion queue with bounded retries and Dead-Letter Queue (DLQ)."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class IngestionJob:
    job_id: str
    tenant_id: str
    filename: str
    status: str
    attempts: int
    max_attempts: int
    last_error: str | None
    created_at: str
    updated_at: str


class IngestionQueue:
    """SQLite work queue mirroring SQS + Lambda retries + DLQ semantics."""

    def __init__(self, db_path: Path, max_attempts: int = 3) -> None:
        self.db_path = db_path
        self.max_attempts = max_attempts
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ingestion_jobs (
                    job_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS ingestion_dlq (
                    job_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    attempts INTEGER NOT NULL,
                    error_message TEXT NOT NULL,
                    failed_at TEXT NOT NULL
                );
                """
            )

    def enqueue(self, tenant_id: str, filename: str) -> IngestionJob:
        now = datetime.now(timezone.utc).isoformat()
        job = IngestionJob(
            job_id=str(uuid.uuid4()),
            tenant_id=tenant_id,
            filename=filename,
            status="pending",
            attempts=0,
            max_attempts=self.max_attempts,
            last_error=None,
            created_at=now,
            updated_at=now,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ingestion_jobs (
                    job_id, tenant_id, filename, status, attempts, max_attempts,
                    last_error, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.job_id,
                    job.tenant_id,
                    job.filename,
                    job.status,
                    job.attempts,
                    job.max_attempts,
                    job.last_error,
                    job.created_at,
                    job.updated_at,
                ),
            )
        return job

    def process_with_retries(
        self,
        job_id: str,
        worker_fn: Callable[[], dict[str, Any]],
    ) -> tuple[str, dict[str, Any] | None, str | None]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        if not row:
            raise ValueError(f"Unknown job_id: {job_id}")

        attempts = int(row["attempts"])
        max_attempts = int(row["max_attempts"])
        last_err: str | None = None

        while attempts < max_attempts:
            attempts += 1
            now = datetime.now(timezone.utc).isoformat()
            try:
                result = worker_fn()
                with self._connect() as conn:
                    conn.execute(
                        """
                        UPDATE ingestion_jobs
                        SET status = 'completed', attempts = ?, last_error = NULL, updated_at = ?
                        WHERE job_id = ?
                        """,
                        (attempts, now, job_id),
                    )
                return "completed", result, None
            except Exception as exc:
                last_err = str(exc)
                with self._connect() as conn:
                    conn.execute(
                        """
                        UPDATE ingestion_jobs
                        SET attempts = ?, last_error = ?, updated_at = ?
                        WHERE job_id = ?
                        """,
                        (attempts, last_err, now, job_id),
                    )

        failed_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE ingestion_jobs SET status = 'dlq', updated_at = ? WHERE job_id = ?",
                (failed_at, job_id),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO ingestion_dlq (
                    job_id, tenant_id, filename, attempts, error_message, failed_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    row["tenant_id"],
                    row["filename"],
                    attempts,
                    last_err or "Unknown ingestion failure",
                    failed_at,
                ),
            )
        return "dlq", None, last_err

    def list_dlq(self, tenant_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if tenant_id:
                rows = conn.execute(
                    "SELECT * FROM ingestion_dlq WHERE tenant_id = ? ORDER BY failed_at DESC",
                    (tenant_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM ingestion_dlq ORDER BY failed_at DESC"
                ).fetchall()
        return [dict(r) for r in rows]

    def list_jobs(self, tenant_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE tenant_id = ? "
                "ORDER BY created_at DESC LIMIT 50",
                (tenant_id,),
            ).fetchall()
        return [dict(r) for r in rows]
