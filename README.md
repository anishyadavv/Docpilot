# DocPilot — Document-Intelligence RAG & MCP Agent Platform

DocPilot is a **local-first, zero-AWS** document-intelligence assistant with hybrid search, an MCP tool-using agent, caching, PII/prompt-injection guardrails, observability, and a 4-configuration evaluation harness—structured cleanly so every backend swaps to AWS (Bedrock, OpenSearch Serverless/`pgvector`, S3/SQS/Lambda, DynamoDB) via interfaces and Terraform IaC.

## Architecture

```text
Browser Console (apps/web/index.html)
   │  SSE (/v1/ask/stream), REST (/v1/ask, /v1/agent, /v1/documents/upload, /v1/metrics)
   ▼
FastAPI API (apps/api/app/)
   ├── Protection & Cache: tenant_id check, prompt-injection scan, PII redaction, TTL-LRU + semantic cache
   ├── Ingestion (packages/ingestion/): .md/.txt/.docx/.pdf -> fixed/semantic/hierarchical -> SHA-256 idempotency + DLQ
   ├── Retrieval (packages/retrieval/): SQLite tenant-isolated store -> BM25 + NumPy Cosine + RRF + Reranker -> Abstention
   ├── Agent + MCP (packages/agents/): JSON-RPC MCP server (search, RO-SQL, AST math, ticket) + bounded state machine
   ├── LLM Router (packages/core/llm.py): GeminiProvider | BedrockProvider | MockLLMProvider + retries & JSON repair
   └── Evals & Traces (packages/evals/, packages/core/observability.py): 4-config harness + p50/p95 & cost metrics
```

## Quickstart (Local, Zero AWS)

1. Configure `apps/.env` (see [apps/.env.example](apps/.env.example)).
2. Start the FastAPI server and built-in console (auto-seeds [data/sample_docs](data/sample_docs)):
   ```powershell
   .\apps\api\.venv\Scripts\uvicorn.exe apps.api.app.main:app --reload
   ```
3. Open `http://127.0.0.1:8000` (or Swagger UI at `http://127.0.0.1:8000/docs`).

## Lint, Tests & Evaluation Harness

```powershell
.\apps\api\.venv\Scripts\ruff.exe check .
.\apps\api\.venv\Scripts\pytest.exe -v
.\apps\api\.venv\Scripts\python.exe -m packages.evals.runner
```

## Measured Offline Benchmark (`MockLLMProvider` + 10 RAG cases + 4 Agent scenarios)

| Configuration | Strategy | Mode | Rerank | Recall@5 | MRR | nDCG@5 | Faithfulness | Relevance | Refusal Acc |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_fixed_vector` | fixed | vector | False | 1.000 | 1.000 | 1.000 | 0.930 | 0.562 | 1.000 |
| `2_fixed_bm25` | fixed | bm25 | False | 1.000 | 1.000 | 1.000 | 0.919 | 0.688 | 1.000 |
| `3_semantic_hybrid_rerank` | semantic | hybrid | True | 1.000 | 1.000 | 1.000 | 0.910 | 0.812 | 1.000 |
| `4_hierarchical_hybrid_rerank` | hierarchical | hybrid | True | 1.000 | 1.000 | 1.000 | 0.910 | 0.812 | 1.000 |

- **Agent Tool-Selection Accuracy:** `100.0%` (4/4 scenarios across `read_only_sql`, `safe_calculator`, `mock_ticket_api`, `document_search`).

## Design Decisions, Trade-offs & Honest Limitations
- **Local SQLite vs Managed Vector DB:** Zero-setup portability and transactional tests now; swap `SQLiteVectorStore` for OpenSearch Serverless or `pgvector` before scaling past ~50k chunks or multiple API workers.
- **Offline CI vs Live LLM Evals:** CI runs deterministic `MockLLMProvider` + hash embeddings (`14` fast unit/integration tests); run `POST /v1/evals/run?use_live_llm=true` and expand [golden_set.json](packages/evals/golden_set.json) to 60–100 hand-written cases for live Gemini benchmarks.
- **Heuristic Guardrails:** Pattern-based prompt-injection filters reduce surface risk, while real safety rests on SQL `tenant_id` enforcement, SQLite read-only authorizers, AST math parsing, and Pydantic schemas.

## Reference Docs
- [Architecture Decision Records](docs/ADRs.md)
- [Interview Prep & Demo Script](docs/interview-prep.md)
- [Reference AWS Terraform IaC](infra/terraform/main.tf)
