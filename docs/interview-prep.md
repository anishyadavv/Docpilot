# DocPilot Interview Prep Guide (Phase 5: System Design & Behavioural)

## 1. Framing "No AWS Account" Confidently
> "At TCS I worked on Bedrock, OpenSearch Serverless, Lambda, and DynamoDB. For DocPilot, I kept the exact AWS architecture and Terraform IaC (`infra/terraform/main.tf`), and implemented clean abstractions (`LLMProvider`, `SQLiteVectorStore`, `IngestionQueue`) so the entire system—hybrid RAG, MCP agent, CI evals, caching, and tracing—runs locally on Gemini API and SQLite at zero cloud cost."

---

## 2. Project Questions -> Exact Files in This Repo

| Question | Topic | Exact Code & Behaviour |
| :--- | :--- | :--- |
| **Q2, Q3** | Pydantic & invalid JSON retries | `packages/core/llm.py` (`generate_structured`): injects JSON Schema, feeds `ValidationError` back up to `max_retries=2`. |
| **Q6, Q54** | Idempotency & DLQ | `packages/ingestion/pipeline.py` + `queue.py`: SHA-256 `content_hash` deduplication; transactional chunk replacement; 3 failed attempts move to `ingestion_dlq`. |
| **Q7** | SSE streaming | `apps/api/app/main.py` (`/v1/ask/stream`): `StreamingResponse` with `text/event-stream` and `X-Accel-Buffering: no`. |
| **Q19, Q20** | End-to-end RAG & chunking | `packages/ingestion/chunkers.py`: compares `fixed` (sentence-aware + overlap), `semantic`, and `hierarchical` (child search -> parent context). |
| **Q22, Q30** | Hybrid search & vector DB choice | `packages/retrieval/bm25.py` + `hybrid.py`: BM25 + vector merged with RRF (`k=60`) + reranker. |
| **Q31, Q65** | Multi-tenant isolation | `packages/retrieval/store.py` + `packages/core/cache.py`: `tenant_id` enforced in SQL `WHERE` and `SemanticCache.lookup`. |
| **Q33, Q34, Q40** | Evaluation & golden set | `packages/evals/runner.py` + `golden_set.json`: 4 configs benchmarked across Recall@5, MRR, nDCG@5, faithfulness, relevance, refusal accuracy, and agent tool accuracy. |
| **Q44, Q46, Q47, Q49, Q50** | Agent, MCP & safe tools | `packages/agents/tools.py`, `mcp_server.py`, `graph.py`: Pydantic MCP schemas, `?mode=ro` + SQLite `set_authorizer`, AST calculator, `max_steps`, timeouts, and `loop_guard`. |
| **Q55, Q64, Q66** | Cost control & security | `packages/core/cache.py` + `security.py` + `observability.py`: fast/strong routing, exact TTL-LRU + semantic cache, PII redaction before traces, prompt-injection scan & chunk sanitization. |

---

## 3. System Design Prompts (Q69–Q74) — 35–45 Min Checklist
For every prompt below, structure your answer in 7 steps:
**(1) Clarify scale/latency/ACLs -> (2) High-level components -> (3) Ingest & Query data flow -> (4) Failure modes -> (5) Evaluation -> (6) Cost per query -> (7) Security & rollback.**

- **Q69 (50k-employee HR bot with strict ACLs):** Enforce user/group ACL metadata filters *server-side* from IdP/JWT claims before retrieval; invalidate caches when permissions change; cite exact policy version/effective date.
- **Q70 (Customer-support refund agent with human approval):** Read-only lookup tools (`get_order`) run autonomously; state-changing `issue_refund` pauses at an interrupt/approval checkpoint above a threshold (e.g., > INR 2,000) with idempotency keys on payment calls.
- **Q71 (100k invoices/day extraction):** S3 -> SQS -> batch/async workers; OCR/layout parser (Textract) -> small fast model with strict Pydantic JSON schema -> confidence score routing (low confidence -> human review queue); track field-level F1.
- **Q72 (Large monorepo code search):** AST-aware chunking (function/class boundaries, not 200-token slices), hybrid BM25 (exact symbol names) + code embeddings, incremental indexing on git diff commits, file-path ACLs.
- **Q73 (Multi-language legal RAG with exact citations):** Multilingual embeddings + BM25, hierarchical parent-child chunks preserving clause/paragraph IDs, post-hoc citation span verification, strict `"I don't know"` abstention.
- **Q74 (Pre-release evaluation platform):** Pinned golden datasets + versioning, shadow/offline CI runs, regression thresholds blocking deploy, cost/latency diffs, pairwise human-calibrated judge rubrics, and instant prompt/model rollback via config flags.

---

## 4. Behavioural & Resume Drills (Q75–Q83)
- **Q75 (TCS RAG ownership):** Be crystal clear on *what you personally wrote/debugged* vs your team (e.g., Lambda handler, Bedrock prompt/schema validation, OpenSearch query/metadata filter, or frontend integration).
- **Q76 (Frontend -> GenAI transition):** Emphasize how React/TypeScript strength (streaming UIs, state machines, API contracts, latency sensitivity) directly carries over to SSE streaming, citation panels, and LangGraph state machines.
- **Q79 & Q82 (Biggest trade-off & candid limitations):**
  - *Trade-off:* Using single-node SQLite + in-memory BM25/NumPy for zero-cost local portability instead of managed OpenSearch Serverless.
  - *Honest limitations:* Regex injection filters aren't foolproof; offline CI uses deterministic `MockLLMProvider` + hash embeddings (run live Gemini evals + expand `golden_set.json` from 10 to 60–100 cases before quoting production numbers).

---

## 5. 3-Minute Demo Script (Page 6 Checklist)
1. Start server (`uvicorn apps.api.app.main:app --reload`) and open `http://127.0.0.1:8000`.
2. Upload a `.md`/`.pdf` document (`Fixed` or `Hierarchical`) -> show chunk count & version.
3. Ask `"How many Earned Leave days do employees get?"` -> show **SSE streamed answer** + **citation panel**.
4. Ask `"What was AcmeCloud's Q4 2025 stock dividend?"` -> show explicit **`"I don't know"` refusal**.
5. Toggle **Agent Mode**, ask `"Create ticket for urgent ERR-429-BEDROCK alert"` -> show `mock_ticket_api` execution + **step trajectory**.
6. Click **Run 4-Config Eval** and **Refresh Metrics** -> show before/after eval table, p50/p95 latency, cache hit rate, and `$0` repeat-query cost.
