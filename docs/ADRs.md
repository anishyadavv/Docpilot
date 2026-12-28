# Architecture Decision Records (ADRs)

## ADR-001: Provider Abstraction (`LLMProvider` Protocol)
- **Context:** Local development runs on Gemini API (`google-genai`) without AWS credentials, while target production roles use AWS Bedrock.
- **Decision:** Define a narrow `LLMProvider` Protocol (`generate`, `stream`, `embed`) in `packages/core/llm.py` with `"fast"` and `"strong"` model tiers, implemented by `GeminiProvider`, `BedrockProvider`, and `MockLLMProvider`.
- **Trade-off:** Thin adapter maintenance per provider in exchange for zero vendor lock-in and deterministic, zero-cost CI testing.

## ADR-002: Hybrid Retrieval (BM25 + Vector + RRF) & Storage Choice
- **Context:** Dense cosine embeddings miss exact identifiers (`ERR-429-BEDROCK`, `HR-WFH-30`, `INC-2026-104`).
- **Decision:** Run Okapi BM25 (`packages/retrieval/bm25.py`) alongside dense vector cosine, fuse with Reciprocal Rank Fusion (`k=60`), and rerank the top ~15 candidates (`packages/retrieval/hybrid.py`). Locally store chunks/vectors in SQLite (`packages/retrieval/store.py`).
- **AWS Parity (OpenSearch Serverless vs `pgvector`):** Use SQLite for local zero-infra development/CI (<10k chunks), `pgvector` on RDS when you want low cost and transactional metadata joins (<1M chunks), and OpenSearch Serverless when you need managed multi-tenant hybrid scale.

## ADR-003: Explicit State-Machine Agent + MCP Over Bedrock Agents
- **Context:** Managed agent services hide prompts, tool-loop controls, and per-step cost attribution.
- **Decision:** Build an explicit state machine (`classify_intent -> execute_tool -> verify_and_answer`) in `packages/agents/graph.py` calling tools over MCP JSON-RPC 2.0 (`packages/agents/mcp_server.py`).
- **Benefit:** Deterministic `max_steps` cap, per-tool `ThreadPoolExecutor` timeouts, duplicate-call `loop_guard`, and full step-by-step trajectory logging for evals.

## ADR-004: Code-Enforced Multi-Tenant & Tool Security
- **Context:** System prompts alone cannot prevent data leaks or destructive actions under indirect prompt injection.
- **Decision:** Enforce `tenant_id` validation (`validate_tenant_id`) and SQL `WHERE tenant_id = ?` predicates in `SQLiteVectorStore` and `SemanticCache`; strip PII in `TraceStore`; run SQL tools via `?mode=ro` + SQLite `set_authorizer`; evaluate math via `ast.parse` instead of `eval()`.
