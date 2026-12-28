"""Tests for MCP server, SQL/math safety guards, loop guard, and /v1/agent."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from apps.api.app.config import Settings
from apps.api.app.dependencies import ServiceContainer, get_container
from apps.api.app.main import app
from packages.agents.graph import DocPilotAgent
from packages.agents.mcp_server import DocPilotMCPServer
from packages.agents.tools import ToolBox, safe_eval_math
from packages.core.llm import MockLLMProvider
from packages.evals.runner import run_eval_suite
from packages.retrieval.hybrid import HybridRetriever
from packages.retrieval.store import SQLiteVectorStore


def test_mcp_rpc_and_tool_safety_guards(tmp_path: Path) -> None:
    db = tmp_path / "tools.db"
    llm = MockLLMProvider()
    store = SQLiteVectorStore(db)
    mcp = DocPilotMCPServer(ToolBox(db_path=db, retriever=HybridRetriever(store=store, llm=llm)))

    listed = mcp.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    names = {t["name"] for t in listed["result"]["tools"]}
    assert names == {"document_search", "read_only_sql", "safe_calculator", "mock_ticket_api"}

    sql_ok = mcp.call_tool(
        "read_only_sql",
        {"sql": "SELECT month, llm_spend_usd FROM monthly_metrics ORDER BY month DESC", "limit": 5},
        tenant_id="default",
    )
    assert sql_ok["row_count"] >= 1

    with pytest.raises(ValueError):
        mcp.call_tool("read_only_sql", {"sql": "DROP TABLE monthly_metrics"}, tenant_id="default")

    assert safe_eval_math("(120 + 30) * 2") == 300.0
    with pytest.raises(ValueError):
        safe_eval_math("__import__('os').system('echo pwned')")


def test_agent_loop_guard_stops_repeated_tool_calls(tmp_path: Path) -> None:
    db = tmp_path / "loop.db"
    repeated_action = json.dumps(
        {
            "action": "call_tool",
            "tool_name": "safe_calculator",
            "tool_args": {"expression": "2 + 2"},
            "final_answer": "",
        }
    )
    scripted = [
        json.dumps({"intent": "agent", "reason": "math"}),
        repeated_action,
        repeated_action,  # identical repeated call triggers loop_guard
    ]
    llm = MockLLMProvider(scripted_responses=scripted)
    store = SQLiteVectorStore(db)
    mcp = DocPilotMCPServer(ToolBox(db_path=db, retriever=HybridRetriever(store=store, llm=llm)))
    agent = DocPilotAgent(llm=llm, mcp=mcp, max_steps=6)

    res = agent.run(tenant_id="default", question="Calculate 2 + 2")
    assert any(step.node == "loop_guard" and step.status == "stopped" for step in res.trajectory)
    assert len(res.tools_used) == 1


def test_agent_endpoint_and_eval_accuracy(tmp_path: Path) -> None:
    settings = Settings(llm_provider="mock", db_path=tmp_path / "api_agent.db")
    container = ServiceContainer(settings=settings, llm=MockLLMProvider())
    app.dependency_overrides[get_container] = lambda: container

    try:
        client = TestClient(app)
        tools_res = client.get("/v1/mcp/tools")
        assert tools_res.status_code == 200
        assert len(tools_res.json()["tools"]) == 4

        agent_res = client.post(
            "/v1/agent",
            json={"question": "Create ticket for urgent ERR-429-BEDROCK rate limit alert"},
            headers={"X-Tenant-Id": "default"},
        )
        assert agent_res.status_code == 200
        payload = agent_res.json()
        assert "mock_ticket_api" in payload["tools_used"]
        assert "TKT-" in payload["answer"]
    finally:
        app.dependency_overrides.clear()

    eval_report = run_eval_suite(llm=MockLLMProvider())
    assert eval_report["agent"]["tool_selection_accuracy"] == 1.0
