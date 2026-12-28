# DocPilot — LangChain + LangGraph Hybrid RAG Platform

DocPilot is a **clean, production-style Hybrid RAG** assistant built with **Python, FastAPI, LangChain, LangGraph, Gemini API, and SQLite**. It covers document parsing, 3 chunking strategies, a custom LangChain `BaseRetriever` (Okapi BM25 + NumPy vector cosine + Reciprocal Rank Fusion + reranker), a LangGraph `StateGraph` orchestrating guardrails/caching/retrieval/abstention/citations, SSE token streaming, PII redaction, and a 4-configuration evaluation harness.

## Architecture (LangChain + LangGraph)

```text
Browser Console (apps/web/index.html)
   │  SSE (/v1/ask/stream), REST (/v1/ask, /v1/documents/upload, /v1/metrics, /v1/evals/run)
   ▼
FastAPI API (apps/api/app/)
   ├── LangGraph StateGraph (packages/retrieval/rag.py):
   │     guard_and_cache -> retrieve -> grade_evidence -> (abstain | generate) -> record_trace
   ├── LangChain Retriever (packages/retrieval/hybrid.py):
   │     HybridRetriever(BaseRetriever) -> BM25 + NumPy Cosine + RRF + Reranker -> Document[]
   ├── LangChain Gemini (packages/core/llm.py):
   │     ChatGoogleGenerativeAI + GoogleGenerativeAIEmbeddings + MockLLMProvider (CI/tests)
   ├── Ingestion (packages/ingestion/): .md/.txt/.docx/.pdf -> fixed/semantic/hierarchical -> SHA-256 idempotency
   └── Observability & Evals (packages/core/observability.py, packages/evals/): p50/p95, cost, 4-config evals
```

## Quickstart

1. Install dependencies:
   ```bash
   uv sync
   # Or with pip: pip install -r requirements.txt
   ```
2. Configure `.env` (or `apps/.env`) with `GEMINI_API_KEY` (or set `LLM_PROVIDER=mock` for offline demo mode).
3. Start the server (auto-seeds [data/sample_docs](data/sample_docs) on startup):
   ```bash
   uv run uvicorn apps.api.app.main:app --reload
   ```
4. Open `http://127.0.0.1:8000` (UI) or `http://127.0.0.1:8000/docs` (Swagger).

## Lint, Tests & Evaluation Harness

```bash
uv run ruff check .
uv run pytest -v
uv run python -m packages.evals.runner          # Live GeminiProvider
uv run python -m packages.evals.runner --mock   # Offline MockLLMProvider (CI)
```

## Reference Docs
- [Project Flowchart](docs/flowchart.md)
- [Architecture Decision Records](docs/ADRs.md)
- [Interview Prep & Demo Script](docs/interview-prep.md)
- [Complete Interview Question Bank](docs/interview-question-bank.md)
