"""Validated agent tools: document search, read-only SQL, AST math, and ticket creation."""

from __future__ import annotations

import ast
import operator
import re
import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from packages.retrieval.hybrid import HybridRetriever, RetrievalConfig

_UNSAFE_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM)\b",
    re.I,
)


class DocumentSearchInput(BaseModel):
    query: str = Field(min_length=2, max_length=400, description="Search query for company docs")
    top_k: int = Field(default=3, ge=1, le=10)


class ReadOnlySQLInput(BaseModel):
    sql: str = Field(
        min_length=8,
        max_length=500,
        description=(
            "Single SELECT statement over operational tables (monthly_metrics, support_tickets)"
        ),
    )
    limit: int = Field(default=20, ge=1, le=50)


class CalculatorInput(BaseModel):
    expression: str = Field(
        min_length=1,
        max_length=200,
        description="Arithmetic expression using +, -, *, /, **, %, and parentheses",
    )


class CreateTicketInput(BaseModel):
    title: str = Field(min_length=4, max_length=160)
    description: str = Field(min_length=5, max_length=1000)
    priority: Literal["low", "medium", "high", "critical"] = "medium"
    department: Literal["engineering", "hr", "security", "finance", "support"] = "engineering"


@dataclass
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable[[str, BaseModel], dict[str, Any]]


class ToolBox:
    """Initializes sample analytics/ticket tables and executes validated, tenant-scoped tools."""

    def __init__(self, db_path: Path, retriever: HybridRetriever) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.retriever = retriever
        self._init_operational_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_operational_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS monthly_metrics (
                    id INTEGER PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    month TEXT NOT NULL,
                    department TEXT NOT NULL,
                    llm_spend_usd REAL NOT NULL,
                    tickets_resolved INTEGER NOT NULL,
                    p95_latency_ms REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS support_tickets (
                    ticket_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    department TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            count = conn.execute("SELECT COUNT(*) FROM monthly_metrics").fetchone()[0]
            if count == 0:
                seed_rows = [
                    ("default", "2026-09", "engineering", 420.50, 148, 1850.0),
                    ("default", "2026-10", "engineering", 315.20, 162, 1120.0),
                    ("default", "2026-11", "engineering", 248.75, 190, 890.0),
                    ("default", "2026-10", "support", 110.00, 310, 950.0),
                    ("default", "2026-11", "support", 84.40, 345, 760.0),
                ]
                conn.executemany(
                    """
                    INSERT INTO monthly_metrics (
                        tenant_id, month, department, llm_spend_usd,
                        tickets_resolved, p95_latency_ms
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    seed_rows,
                )

    def specs(self) -> dict[str, ToolSpec]:
        return {
            "document_search": ToolSpec(
                name="document_search",
                description="Search internal company policies, runbooks, and postmortems.",
                input_model=DocumentSearchInput,
                handler=self._document_search,
            ),
            "read_only_sql": ToolSpec(
                name="read_only_sql",
                description=(
                    "Run a read-only SELECT query over monthly_metrics(month, department, "
                    "llm_spend_usd, tickets_resolved, p95_latency_ms) or support_tickets."
                ),
                input_model=ReadOnlySQLInput,
                handler=self._read_only_sql,
            ),
            "safe_calculator": ToolSpec(
                name="safe_calculator",
                description="Evaluate deterministic arithmetic expressions safely.",
                input_model=CalculatorInput,
                handler=self._safe_calculator,
            ),
            "mock_ticket_api": ToolSpec(
                name="mock_ticket_api",
                description="Create an internal support or incident ticket.",
                input_model=CreateTicketInput,
                handler=self._create_ticket,
            ),
        }

    def _document_search(self, tenant_id: str, args: BaseModel) -> dict[str, Any]:
        params = DocumentSearchInput.model_validate(args)
        _, hits = self.retriever.retrieve(
            tenant_id=tenant_id,
            query=params.query,
            config=RetrievalConfig(mode="hybrid", top_k=params.top_k, use_reranker=True),
        )
        return {
            "hits": [
                {
                    "chunk_id": h.chunk.chunk_id,
                    "filename": h.chunk.filename,
                    "section": h.chunk.section,
                    "score": h.score,
                    "text": (h.chunk.parent_text or h.chunk.text)[:400],
                }
                for h in hits
            ]
        }

    def _read_only_sql(self, tenant_id: str, args: BaseModel) -> dict[str, Any]:
        params = ReadOnlySQLInput.model_validate(args)
        sql = params.sql.strip().rstrip(";")
        if not sql.lower().startswith("select"):
            raise ValueError("Only SELECT queries are permitted.")
        if ";" in sql or _UNSAFE_SQL_RE.search(sql):
            raise ValueError("Destructive or multi-statement SQL is blocked.")

        uri = f"file:{self.db_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        try:

            def _ro_authorizer(action, _arg1, _arg2, _db, _src):
                if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION):
                    return sqlite3.SQLITE_OK
                return sqlite3.SQLITE_DENY

            conn.set_authorizer(_ro_authorizer)
            wrapped = f"SELECT * FROM ({sql}) AS sub LIMIT {params.limit}"
            rows = conn.execute(wrapped).fetchall()
            filtered: list[dict[str, Any]] = []
            for r in rows:
                row_dict = dict(r)
                if "tenant_id" in row_dict and row_dict["tenant_id"] != tenant_id:
                    continue
                filtered.append(row_dict)
            return {"row_count": len(filtered), "rows": filtered}
        finally:
            conn.close()

    def _safe_calculator(self, _tenant_id: str, args: BaseModel) -> dict[str, Any]:
        params = CalculatorInput.model_validate(args)
        return {"expression": params.expression, "result": safe_eval_math(params.expression)}

    def _create_ticket(self, tenant_id: str, args: BaseModel) -> dict[str, Any]:
        params = CreateTicketInput.model_validate(args)
        ticket_id = f"TKT-{uuid.uuid4().hex[:6].upper()}"
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO support_tickets (
                    ticket_id, tenant_id, title, description,
                    priority, department, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'open', ?)
                """,
                (
                    ticket_id,
                    tenant_id,
                    params.title,
                    params.description,
                    params.priority,
                    params.department,
                    now,
                ),
            )
        return {
            "ticket_id": ticket_id,
            "status": "open",
            "priority": params.priority,
            "department": params.department,
            "title": params.title,
        }


_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_eval_math(expr: str) -> float:
    """Safely evaluate arithmetic AST without using Python eval()."""
    tree = ast.parse(expr.strip(), mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large")
            return _BIN_OPS[type(node.op)](_eval(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"Disallowed expression node: {type(node).__name__}")

    return round(_eval(tree), 6)
