"""Observability: SQLite trace log and p50/p95 latency & cost-per-request metrics."""

from __future__ import annotations

import json
import math
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from packages.core.security import redact_pii


@dataclass
class TraceEvent:
    trace_id: str
    tenant_id: str
    endpoint: str
    query: str
    model: str
    route: str
    cache_hit: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    status: str = "ok"
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class TraceStore:
    """Local substitute for Langfuse traces + CloudWatch latency/cost metrics."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS traces (
                    trace_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    query TEXT NOT NULL,
                    model TEXT NOT NULL,
                    route TEXT NOT NULL,
                    cache_hit TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    status TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_traces_tenant ON traces(tenant_id, created_at)"
            )

    def record(self, event: TraceEvent) -> None:
        safe_query = redact_pii(event.query)
        safe_meta = redact_pii(json.dumps(event.metadata))
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO traces (
                    trace_id, tenant_id, endpoint, query, model, route, cache_hit,
                    input_tokens, output_tokens, cost_usd, latency_ms, status,
                    metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.trace_id or f"tr-{uuid.uuid4().hex[:12]}",
                    event.tenant_id,
                    event.endpoint,
                    safe_query,
                    event.model,
                    event.route,
                    event.cache_hit,
                    event.input_tokens,
                    event.output_tokens,
                    event.cost_usd,
                    event.latency_ms,
                    event.status,
                    safe_meta,
                    event.created_at,
                ),
            )

    def recent(self, tenant_id: str | None = None, limit: int = 25) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if tenant_id:
                rows = conn.execute(
                    "SELECT * FROM traces WHERE tenant_id = ? ORDER BY created_at DESC LIMIT ?",
                    (tenant_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM traces ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [{**dict(r), "metadata": json.loads(r["metadata_json"])} for r in rows]

    def summary(self, tenant_id: str | None = None) -> dict[str, Any]:
        with self._connect() as conn:
            if tenant_id:
                rows = conn.execute(
                    "SELECT latency_ms, cost_usd, cache_hit, status FROM traces "
                    "WHERE tenant_id = ?",
                    (tenant_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT latency_ms, cost_usd, cache_hit, status FROM traces"
                ).fetchall()

        if not rows:
            return {
                "total_requests": 0,
                "p50_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "avg_cost_usd": 0.0,
                "total_cost_usd": 0.0,
                "cache_hit_rate": 0.0,
                "error_rate": 0.0,
            }

        latencies = sorted(float(r["latency_ms"]) for r in rows)
        costs = [float(r["cost_usd"]) for r in rows]
        hits = sum(1 for r in rows if r["cache_hit"] != "none")
        errors = sum(1 for r in rows if r["status"] != "ok")
        n = len(rows)
        return {
            "total_requests": n,
            "p50_latency_ms": round(_percentile(latencies, 50), 2),
            "p95_latency_ms": round(_percentile(latencies, 95), 2),
            "avg_cost_usd": round(sum(costs) / n, 8),
            "total_cost_usd": round(sum(costs), 8),
            "cache_hit_rate": round(hits / n, 4),
            "error_rate": round(errors / n, 4),
        }


def _percentile(sorted_vals: list[float], pct: float) -> float:
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)
