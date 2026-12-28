from fastapi.testclient import TestClient

import main
import rag
from evaluate import matches


def test_overlap():
    chunks = list(rag.split_text(" ".join(map(str, range(220)))))
    assert len(chunks) == 2
    assert chunks[0].split()[-20:] == chunks[1].split()[:20]


def test_search():
    assert rag.search(rag.samples(), "earned leave")[0][0] == "hr_leave_policy.md"
    assert rag.search(rag.samples(), "volcanoes") == []
    assert rag.answer("volcanoes", []) == rag.UNKNOWN


def test_api(monkeypatch):
    monkeypatch.setattr(main, "documents", {})
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = TestClient(main.app)
    assert client.get("/").status_code == 200
    assert client.post("/upload", files={"file": ("bad.txt", b" ")}).status_code == 400
    client.post("/upload", files={"file": ("hr.txt", b"Leave lasts 12 days")})
    result = client.post("/ask", json={"question": "Leave?"}).json()
    assert result["passages"] == [["hr.txt", "Leave lasts 12 days"]]
    assert "Search only" in result["answer"]


def test_grading():
    case = {"expected_source": "hr.txt", "expected_keywords": ["Leave", "12"]}
    assert matches("12 days leave", case)
    assert not matches("leave", case)
    assert matches(rag.UNKNOWN, {"expected_source": None})
