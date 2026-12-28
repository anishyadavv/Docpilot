from pathlib import Path

from fastapi.testclient import TestClient

from apps.api.app.config import Settings
from apps.api.app.dependencies import ServiceContainer, get_container
from apps.api.app.main import app
from packages.core.llm import MockLLMProvider


def test_upload_ask_refusal_and_sse_stream(tmp_path: Path) -> None:
    settings = Settings(llm_provider="mock", db_path=tmp_path / "api.db", min_retrieval_score=0.05)
    mock = MockLLMProvider()
    container = ServiceContainer(settings=settings, llm=mock)
    app.dependency_overrides[get_container] = lambda: container

    try:
        client = TestClient(app)
        headers = {"X-Tenant-Id": "acme"}

        # 1. Upload document
        up = client.post(
            "/v1/documents/upload",
            files={
                "file": ("hr.md", b"# HR\n\nEmployees get 24 Earned Leave days.", "text/markdown")
            },
            headers=headers,
        )
        assert up.status_code == 200
        doc_id = up.json()["doc_id"]

        # 2. Grounded cited answer
        mock._scripted = [f"Employees receive 24 Earned Leave days [{doc_id}-c000]."]
        ask = client.post(
            "/v1/ask", json={"question": "How many Earned Leave days?"}, headers=headers
        )
        assert ask.status_code == 200
        data = ask.json()
        assert data["refused"] is False
        assert data["citations"][0]["chunk_id"] == f"{doc_id}-c000"

        # 3. Unanswerable question triggers abstention gate (no chunks match threshold 0.99)
        container.rag.min_score = 0.99
        refusal = client.post(
            "/v1/ask", json={"question": "Who won the 1990 cup?"}, headers=headers
        )
        assert refusal.status_code == 200
        assert refusal.json()["refused"] is True

        # 4. SSE stream returns token + done events
        container.rag.min_score = 0.05
        mock._scripted = [f"24 days [{doc_id}-c000]."]
        with client.stream(
            "POST",
            "/v1/ask/stream",
            json={"question": "How many Earned Leave days?"},
            headers=headers,
        ) as resp:
            body = "".join(resp.iter_text())
            assert "event: token" in body
            assert "event: done" in body
    finally:
        app.dependency_overrides.clear()
