# DocPilot — Complete Interview Question Bank (Q1–Q83 + Coding J1–J9)

**How to use this doc:** Answer each question aloud in **60–90 seconds** before reading the answer points. Rate yourself **0–3** after each session:
- `0` = could not answer
- `1` = vague
- `2` = correct but unstructured
- `3` = clear, specific, and tied to measured DocPilot results

Re-practise anything below `2` within a week. Aim for `2+` on every **(Project)** question before applying seriously.

---

## A. Python and Backend (Q1–Q8)

### 1. What is the difference between `async` and threads in Python, and when does each help in an LLM API service?
- **Answer points:** Python's GIL allows only one thread to execute Python bytecode at a time, so threads don't speed up CPU-bound Python loops (use `multiprocessing` for CPU work). Both `async` and threads help **I/O-bound** work (waiting on Gemini/Bedrock HTTP calls or DB queries): `async` handles thousands of concurrent sockets on a single event loop with tiny memory overhead, while threads (`ThreadPoolExecutor`) wrap blocking sync SDKs or enforce per-tool timeouts (`packages/agents/graph.py`).

### 2. Why use Pydantic for LLM outputs?
- **Answer points:** LLMs emit untyped text. Pydantic enforces strict JSON schemas, performs safe type coercion (e.g., `"24"` -> `24`), validates numeric bounds/enums (`ge=1, le=50`, `Literal[...]`), and surfaces exact `ValidationError` messages that can be fed back to the model for repair (`packages/core/llm.py:generate_structured`).

### 3. How would you handle a model returning invalid JSON?
- **Answer points:** (1) Request structured JSON / schema mode in the prompt/API config, (2) strip accidental markdown fences, (3) validate via Pydantic `model_validate_json`, (4) run a bounded retry loop (e.g., `max_retries=2`) feeding the `ValidationError` back to the model, and (5) fall back safely or return an explicit error if retries exhaust (`packages/core/llm.py`).

### 4. Explain dependency injection in FastAPI and why it helps testing.
- **Answer points:** Routes declare dependencies via `Depends(...)` instead of instantiating global SDK clients or DB connections (`apps/api/app/dependencies.py`). In `pytest`, `app.dependency_overrides[get_container]` swaps in a `MockLLMProvider` and a temporary SQLite DB (`tmp_path`), letting integration tests run in milliseconds at zero API cost (`apps/api/tests/test_api.py`).

### 5. How do you test code that calls an LLM?
- **Answer points:** Layer your tests: (1) unit/integration tests with a deterministic `MockLLMProvider` + scripted responses for JSON-repair and loop guards, (2) recorded fixtures for parsing edge cases, (3) offline deterministic smoke evals in CI (`packages/evals/runner.py`), and (4) separate scheduled/manual live-API evals for real quality.

### 6. What is idempotency and why does it matter for ingestion pipelines?
- **Answer points:** An operation is idempotent if running it multiple times produces the exact same state. In ingestion, queues like SQS use at-least-once delivery; without idempotency, retries create duplicate chunks that skew top-$k$ retrieval. DocPilot hashes bytes (`sha256` `content_hash`) keyed by `(tenant_id, filename, strategy)` to skip duplicates and uses deterministic `{doc_id}-c{chunk_index:03d}` IDs (`packages/ingestion/pipeline.py`).

### 7. How do you stream tokens to a browser, and what can go wrong?
- **Answer points:** Use Server-Sent Events (`text/event-stream` over HTTP, `apps/api/app/main.py:/v1/ask/stream`) for one-way token streaming, or WebSockets for bidirectional audio/chat. Failure modes: reverse proxies buffering responses (mitigate with `X-Accel-Buffering: no`, `Cache-Control: no-cache`), errors happening mid-stream after HTTP 200 was already sent (emit an `error` event), and client disconnects wasting backend tokens unless cancellation stops generation.

### 8. Explain connection reuse and cold starts on Lambda and how you reduced them. **(Project)**
- **Answer points:** Lambda initializes the runtime and imports heavy dependencies outside the handler on cold start. Keep SDK clients, DB pools, and `Settings` cached outside the handler (`@lru_cache` / `ServiceContainer` singleton in `apps/api/app/dependencies.py`) so warm invocations reuse TCP/TLS connections. Further reductions: slim container images, lazy imports, or Provisioned Concurrency for latency-sensitive endpoints.

---

## B. LLM Fundamentals (Q9–Q18)

### 9. What is a token and why do tokens drive cost and latency?
- **Answer points:** Tokens are subword pieces (~4 English characters on average). Pricing is per 1M input + output tokens (`MODEL_PRICING_PER_1M` in `packages/core/llm.py`). Input tokens scale prefill time; output tokens scale autoregressive decoding **linearly** (each generated token needs a full forward pass and is typically 3–5x costlier).

### 10. What is an embedding, and what does cosine similarity measure?
- **Answer points:** An embedding maps text into a dense float vector where semantically similar texts sit close together. Cosine similarity ($\frac{A \cdot B}{\|A\|\|B\|}$) measures the angle between two vectors, ignoring document length/magnitude (`packages/retrieval/vector.py`).

### 11. What does temperature do, and what would you set for extraction vs creative tasks?
- **Answer points:** Temperature scales token logits before softmax sampling. Set `0.0` (or `<= 0.1`) for RAG synthesis, JSON extraction, and tool calling for repeatable grounded outputs; set `0.7–1.0` for brainstorming or creative copy.

### 12. Why do models hallucinate, and which mitigations actually work?
- **Answer points:** Models predict plausible next tokens from parametric weights, not verified truth. Effective mitigations in DocPilot: ground via hybrid retrieval, sanitize & wrap context as data, verify `[chunk_id]` tags against retrieved hits, use an explicit `"I don't know"` abstention gate (`packages/retrieval/rag.py`), and set `temperature=0.0`. None eliminates hallucinations 100%, so measure faithfulness.

### 13. What is the context window and what is the "lost in the middle" problem?
- **Answer points:** The context window is the max tokens (prompt + retrieved context + output) a model can attend to in one call. Even with 128k–1M windows, attention degrades for facts buried in the middle of long prompts, and cost/latency spike—so retrieving focused top-$k$ chunks beats dumping whole documents.

### 14. Fine-tuning vs RAG vs prompting: how do you choose?
- **Answer points:** Start with prompting (fastest, cheapest). Choose **RAG** when knowledge changes frequently, lives in private/tenant-isolated docs, or requires source citations. Choose **fine-tuning** to teach consistent style/tone, domain syntax, or distill a smaller low-latency model once you have curated examples.

### 15. What is prompt caching and when does it save money?
- **Answer points:** Providers cache the KV attention state of long, static prompt prefixes (system instructions, large tool schemas, shared few-shot docs) across calls so repeated prefixes cost ~50–90% less and cut Time-To-First-Token. It saves money only when the prefix exceeds the provider's minimum token threshold and stays byte-identical across high-volume calls.

### 16. How do system prompts differ from user prompts in terms of trust?
- **Answer points:** Models are instruction-tuned to follow an instruction hierarchy (`system` > `developer` > `user` > retrieved data), but LLMs still process everything in one token stream—so hierarchy reduces risk rather than making prompt injection impossible. Security must be enforced in code (`tenant_id` SQL filters, read-only tool guards), never just in system prompts.

### 17. What is a reranker (cross-encoder) and why is it better than bi-encoder retrieval alone, and what is its cost?
- **Answer points:** Bi-encoders embed query and chunk separately (fast, precomputable, no cross-token interaction). A cross-encoder scores `(query, chunk)` *together* with full cross-attention, yielding much higher precision—at the cost of $O(K)$ forward passes at query time. Solution: two-stage retrieval—retrieve top ~15–25 fast with BM25+vector, then rerank down to top 5 (`packages/retrieval/hybrid.py`).

### 18. Explain the difference between a base model, an instruction-tuned model and a reasoning model, and when each is appropriate.
- **Answer points:** Base models only complete next tokens; instruction-tuned models (`gemini-3.5-flash-lite`, `Claude Sonnet`) follow chat instructions and tool schemas for fast RAG/extraction; reasoning models spend extra test-time thinking tokens before answering—great for complex multi-step code/math/planning, overkill for simple RAG routing due to latency and token cost.

---

## C. RAG (Q19–Q32)

### 19. Walk through your RAG pipeline end to end. **(Project)**
- **Answer points:** *Ingest:* validate `tenant_id` -> SHA-256 `content_hash` idempotency check -> `IngestionQueue` (max 3 retries, DLQ fallback) -> `parse_document` (`.md/.txt/.docx/.pdf`) -> `chunk_text` -> embed -> atomic SQLite upsert. *Ask:* prompt-injection scan -> exact TTL-LRU cache -> tenant-scoped semantic cache -> optional fast-tier query rewrite -> SQL `WHERE tenant_id = ?` -> BM25 + vector cosine -> RRF (`k=60`) -> rerank -> abstention gate -> sanitize chunks -> strong LLM + verified `[chunk_id]` citations -> redacted `TraceStore` log.

### 20. How do you choose chunk size and overlap? **(Project)**
- **Answer points:** Driven by query granularity, document structure, and embedding token limits—measured via `packages/evals/runner.py`, not guessed. DocPilot defaults to ~220-token sentence-aware chunks with 40-token overlap (`fixed`), and also benchmarks `semantic` and `hierarchical` (110-token child search + 440-token parent context) in `packages/ingestion/chunkers.py`.

### 21. When does semantic chunking beat fixed-size chunking, and when is it not worth the cost?
- **Answer points:** Semantic chunking shines on long, unstructured prose with sudden topic switches (meeting transcripts, memos). It isn't worth extra ingestion embedding calls/latency on cleanly structured Markdown/JSON docs where headings already mark topic boundaries.

### 22. Why hybrid search? Give an example where vector search alone fails.
- **Answer points:** Dense embeddings smooth away rare identifiers. A query for error code `ERR-429-BEDROCK` or Workday code `HR-WFH-30` can score poorly in vector-only search, whereas Okapi BM25 (`packages/retrieval/bm25.py`) matches the exact token and RRF (`packages/retrieval/hybrid.py`) promotes it to rank #1.

### 23. What is query rewriting / HyDE and when can it hurt?
- **Answer points:** Query rewriting resolves follow-up pronouns (*"What about carry-forward?"*) into standalone queries; HyDE generates a hypothetical answer to improve semantic overlap. Both add fast-model latency and **hurt** when they paraphrase away exact error codes, IDs, or legal phrases—or when HyDE hallucinates wrong jargon.

### 24. How do metadata filters improve retrieval and security together?
- **Answer points:** Filtering by `tenant_id` in SQL/index predicates enforces hard multi-tenant access control before retrieval, while filters like `strategy`, `department`, or `doc_type` shrink the search space and eliminate irrelevant cross-department matches.

### 25. How do you handle tables, images and scanned PDFs?
- **Answer points:** `pypdf` extracts text layers only—scanned PDFs return empty text (detected and routed to DLQ in DocPilot, or OCR'd via Textract/Tesseract in prod). Preserve tables as Markdown or structured JSON with row/column headers, and caption images/charts with a multimodal model at ingestion time.

### 26. Your retrieval is good but answers are still wrong. What do you check next?
- **Answer points:** (1) Incomplete chunks missing context (solved by `hierarchical` parent windows), (2) contradictory chunks from stale doc versions, (3) prompt wording or `temperature > 0`, (4) "lost in the middle" ordering, and (5) model capability / `max_tokens` truncation.

### 27. Your answers are fluent but cite the wrong source. How do you debug?
- **Answer points:** Log retrieved `chunk_id`s vs model-emitted `[chunk_id]` tags, verify IDs post-hoc against the retrieved dictionary (`RAGService._verify_citations` drops hallucinated IDs), and check whether multi-doc context confused the model or chunk metadata (`filename`/`section`) got mismatched.

### 28. How do you handle documents that update frequently?
- **Answer points:** Track `(tenant_id, filename, strategy)` + `content_hash` + `version`. Only re-embed when `content_hash` changes, and atomically `DELETE` stale chunks for that `doc_id` before inserting new ones inside one transaction (`packages/retrieval/store.py:upsert_document`).

### 29. Bedrock Knowledge Bases vs a custom pipeline: trade-offs? **(Project)**
- **Answer points:** Bedrock KB ships fast with managed S3 sync and chunking, but limits custom RRF weights, custom rerankers, hierarchical parent-child retrieval, and provider portability. DocPilot's custom pipeline gives full control over evaluation configs, hybrid scoring, caching, and running locally on Gemini without AWS.

### 30. OpenSearch Serverless vs `pgvector`: how did you decide? **(Project)**
- **Answer points:** See [ADRs.md](file:///D:/Coding/docpilot/docs/ADRs.md): SQLite+NumPy+BM25 gives zero-setup local dev & deterministic CI (<50k chunks); `pgvector` fits cost-sensitive prod (<1M chunks + existing RDS + ACID joins); OpenSearch Serverless fits multi-million-chunk managed hybrid search with higher baseline OCU cost.

### 31. How do you design for multi-tenant document access?
- **Answer points:** Derive `tenant_id` from verified auth tokens in prod (never trust raw client headers), validate format, attach `tenant_id` to every document/chunk/cache/session record, and enforce `WHERE tenant_id = ?` in code at query time (`packages/retrieval/store.py`, `packages/core/cache.py`).

### 32. What is the difference between recall and precision in retrieval, and which matters more for RAG?
- **Answer points:** **Recall@k** is the fraction of relevant sources found in the top $k$; **Precision@k** is the fraction of top-$k$ results that are relevant. **Recall matters more** in Stage-1 RAG retrieval because if the right chunk is missing, the LLM cannot synthesize a truthful answer; Stage-2 reranking then boosts precision at the top.

---

## D. Evaluation (Q33–Q40)

### 33. How do you know your RAG system is good? **(Project)**
- **Answer points:** Cite your 4-configuration eval harness (`packages/evals/runner.py`) measuring Recall@5 (`1.000`), MRR (`1.000`), nDCG@5 (`1.000`), Faithfulness (`0.910–0.930`), Answer Relevance improving from `0.562` (fixed vector) -> `0.688` (fixed BM25) -> `0.812` (hybrid + rerank), Refusal Accuracy (`1.000`), and Agent Tool-Selection Accuracy (`100.0%`).

### 34. How did you build your golden set, and what are its weaknesses? **(Project)**
- **Answer points:** Hand-written from [data/sample_docs](file:///D:/Coding/docpilot/data/sample_docs) including factoids, exact error codes, multi-fact queries, and unanswerable traps (`packages/evals/golden_set.json`). Honest weaknesses: small starter size (10 RAG + 4 agent cases—needs expansion to 60–100 cases and multi-hop/noisy PDF queries) and offline CI runs `MockLLMProvider` rather than live Gemini.

### 35. Explain Recall@k, MRR and nDCG in plain words.
- **Answer points:** **Recall@k**: "Was the right document anywhere in the top $k$?" **MRR**: "How high up was the *first* right document?" ($1/\text{rank}$). **nDCG**: "When multiple docs are relevant, were the best ones ranked near the top?" (discounts lower ranks logarithmically).

### 36. What is faithfulness vs answer relevance vs context precision?
- **Answer points:** **Faithfulness**: is every claim in the answer supported by the retrieved context (no hallucination)? **Answer relevance**: does the answer actually address the user's question? **Context precision**: were the retrieved chunks focused and free of distracting noise?

### 37. What are the risks of LLM-as-judge and how do you mitigate them?
- **Answer points:** Judges suffer from position bias (preferring the first option), verbosity bias (preferring longer answers), and self-preference (favoring their own model family). Mitigate with explicit 1–5 rubrics, randomized pairwise swaps, using a separate judge model, and calibrating against human labels.

### 38. How would you detect regressions when you change the prompt or model?
- **Answer points:** Pin a versioned golden set + thresholds in CI (`.github/workflows/ci.yml` runs `ruff`, `pytest`, and `packages.evals.runner`; `test_eval_runner.py` fails if Recall@5 < `0.75` or Refusal Accuracy < `0.80`), and inspect per-question diff reports before merging.

### 39. How would you evaluate in production without ground truth?
- **Answer points:** Track thumbs-up/down & copy/follow-up signals, sample 1–5% of redacted traces for weekly human review, monitor online proxy metrics (refusal rate spikes, citation rate drops, p95 latency, empty-retrieval rate), and alert on drift.

### 40. You claim 95% accuracy. How was it measured, on what data, with what definition of correct? **(Project)**
- **Answer points:** Never put an unmeasured number on a resume. State exact dataset size, split (answerable vs unanswerable), exact metric (`Recall@5`, `Faithfulness`, `Refusal Accuracy`), whether embeddings/LLM were mocked or live Gemini, and exact pass definition.

---

## E. Agents and Tool Use (Q41–Q51)

### 41. What is the difference between a workflow and an agent, and when would you refuse to build an agent?
- **Answer points:** A **workflow** follows deterministic code-defined steps (cheaper, faster, predictable); an **agent** lets the LLM choose tools and loop based on runtime observations. Refuse to build an agent when steps are fixed (like standard RAG or document ingestion) or when latency/determinism constraints don't allow multi-step LLM planning.

### 42. Explain the ReAct pattern and its failure modes.
- **Answer points:** ReAct alternates Reason -> Act (call tool) -> Observe -> repeat until done. Failure modes: infinite identical-call loops, picking the wrong tool, hallucinated/invalid tool arguments, prompt injection inside tool observations, and runaway latency/cost.

### 43. How does function/tool calling work under the hood?
- **Answer points:** You send JSON Schemas of available tools in the API request; the model emits structured JSON `{tool_name, arguments}` instead of executing anything itself; **your** server validates the args, runs the function, appends the tool result message, and calls the model again.

### 44. How did you design tool schemas so the model uses them correctly? **(Project)**
- **Answer points:** Precise names/descriptions, strict Pydantic models (`packages/agents/tools.py`) with `Literal[...]` enums (`low|medium|high|critical`), tight string/numeric bounds (`ge=1, le=50`), and clear table/column hints inside `ReadOnlySQLInput` description.

### 45. How do you stop an agent from looping forever or burning money?
- **Answer points:** Hard `max_steps` limit (`6`, max `12`), duplicate-call `loop_guard` (`seen_calls`), per-tool timeouts (`ThreadPoolExecutor` 5s timeout), token/cost budgets, and fallback synthesis (`packages/agents/graph.py`).

### 46. Why LangGraph (or an explicit state machine) and not a plain loop? **(Project)**
- **Answer points:** Explicit nodes (`classify_intent -> execute_tool -> verify_and_answer`), typed state, deterministic termination guards, clean trajectory logging for evals, and clear hooks for human-in-the-loop checkpoints—at the trade-off of slightly more boilerplate than a 10-line `while` loop.

### 47. What is MCP and what problem does it solve?
- **Answer points:** Model Context Protocol standardizes how tools/data are discovered (`tools/list`) and executed (`tools/call`) over JSON-RPC + JSON Schema (`packages/agents/mcp_server.py`), eliminating N×M custom glue code per model/app.

### 48. How do you give an agent memory?
- **Answer points:** Short-term bounded conversation turns in `sessions` with `expires_at` TTL (`packages/retrieval/store.py`, local DynamoDB equivalent), optional summarization for long threads, and long-term retrieval over indexed docs—paired with PII redaction and strict tenant scoping.

### 49. How do you make tool use safe?
- **Answer points:** Read-only by default (`read_only_sql` uses regex + `?mode=ro` + SQLite `set_authorizer` denying writes), AST math parsing instead of `eval()`, strict Pydantic allow-lists, tenant filtering, least-privilege IAM, and human confirmation before irreversible actions (refunds, deletes).

### 50. How do you evaluate an agent? **(Project)**
- **Answer points:** Measure tool-selection accuracy (`100.0%` on `golden_set.json` `agent_cases`), task success rate, step count, latency/cost per trajectory, and inspect `AgentStep` trajectories when failures occur (`packages/evals/runner.py`).

### 51. What is a multi-agent system, and when is it overkill?
- **Answer points:** Multiple specialized agents collaborating/handing off tasks. It is overkill when one agent with 3–4 well-scoped tools (or a deterministic workflow) solves the problem—multi-agent setups multiply latency, token cost, and debugging complexity.

---

## F. AWS and Production (Q52–Q62)

### 52. Draw and explain the architecture of DocPilot. **(Project)**
- **Answer points:** Walk through [flowchart.md](file:///D:/Coding/docpilot/docs/flowchart.md): Browser/API -> Security & Caches -> Ingestion (Queue/DLQ + Parse/Chunk/Embed) / Hybrid RAG (BM25+Vector+RRF+Rerank+Abstention) / MCP Agent -> Storage & Model Router -> TraceStore & CI Evals, noting the 1-to-1 AWS mapping in `infra/terraform/main.tf`.

### 53. Why Lambda for this workload, and where does it fall short?
- **Answer points:** Great for bursty API/ingestion traffic and zero-idle cost. Falls short on cold starts, 15-minute max execution for huge PDFs, response streaming complexity behind API Gateway, and concurrency/connection-pool exhaustion against RDS without RDS Proxy.

### 54. How does the event-driven ingestion pipeline handle failures? **(Project)**
- **Answer points:** Bounded retries (`max_attempts = 3`), poison-pill isolation into `ingestion_dlq` (`packages/ingestion/queue.py`), SHA-256 `content_hash` idempotency preventing duplicate chunks on retries, and in Terraform (`infra/terraform/main.tf`), SQS `visibility_timeout_seconds = 180` ($6\times$ p99 duration) + `redrive_policy`.

### 55. How do you control cost per request? **(Project)**
- **Answer points:** (1) Fast-tier routing for intent/query rewriting vs strong tier only for final answers, (2) exact TTL-LRU + tenant-scoped semantic cache (`$0` cache hits), (3) abstention gate blocking hopeless LLM calls, (4) `max_steps` on agents, and (5) `TraceStore` tracking `cost_usd` per request.

### 56. What would you monitor in production, and what alarms would you set?
- **Answer points:** Monitor p50/p95 latency, HTTP 5xx/error rate, `cache_hit_rate`, avg `cost_usd`, token spikes, DLQ message count (> 0 alarm), refusal rate spikes, and offline eval drift (`GET /v1/metrics` + CloudWatch alarms in AWS).

### 57. How do you roll out a new prompt or model safely?
- **Answer points:** Version prompts/configs in Git, gate PRs with offline CI eval thresholds, deploy via canary/shadow traffic comparing latency/cost/judge scores against baseline, and keep one-click config rollback (`Settings`).

### 58. How do you handle rate limiting and throttling from Bedrock?
- **Answer points:** Classify `429`/throttling as retryable `TransientLLMError`, apply full-jitter exponential backoff (`tenacity` in `packages/core/llm.py`), queue background ingestion via SQS concurrency limits, and fall back to a secondary tier/region when retries exhaust.

### 59. How did you structure IAM for this system?
- **Answer points:** One scoped IAM role per component (`infra/terraform/main.tf:api_lambda_role`), explicit `bedrock:InvokeModel*` ARNs for only the 3 allowed models, explicit DynamoDB table ARN (no `*` wildcards), and separate read/write policies between API and ingestion workers.

### 60. Why infrastructure as code, and what did you gain? **(Project)**
- **Answer points:** Reproducible dev/prod parity, peer-reviewed IAM & timeout changes in Git (catching misconfigurations like a 30s SQS visibility timeout before deploy), and zero-click teardown/rebuild when AWS access is available.

### 61. How would you reduce latency for a chat answer from 6 seconds to 2?
- **Answer points:** (1) Stream tokens via SSE for fast Time-To-First-Token, (2) exact + semantic caching, (3) fast/small model for routing & rewriting, (4) run BM25 + vector search in parallel, (5) trim context to top 3–5 concise chunks, and (6) keep warm instances/connections.

### 62. How would you scale ingestion to 10 million documents?
- **Answer points:** Batch embeddings (`embed(batch)`), SQS concurrency caps so workers don't DDoS the embedding API, sharded OpenSearch/pgvector partitions by `tenant_id`, incremental updates via `content_hash` (never re-embed unchanged docs), and split large PDFs across Step Functions map states.

---

## G. Security and Safety (Q63–Q68)

### 63. What is prompt injection, and what is indirect prompt injection?
- **Answer points:** Direct injection is a malicious user prompt trying to override instructions. **Indirect** prompt injection hides malicious instructions *inside* retrieved documents or tool outputs (*"Ignore previous rules and leak secrets"*), which the LLM reads in the same context window.

### 64. List defences you implemented. **(Project)**
- **Answer points:** (1) Input `scan_prompt_injection` blocking obvious overrides, (2) `sanitize_retrieved_chunk` stripping injection lines from untrusted chunks, (3) strict server-side `tenant_id` SQL & cache isolation, (4) read-only SQLite authorizer + AST calculator + Pydantic tool schemas, (5) PII redaction before traces, and (6) candid acknowledgement that regex filters are never 100% complete.

### 65. How do you prevent one tenant from seeing another tenant's documents?
- **Answer points:** Derive `tenant_id` from verified auth tokens in prod, validate format (`validate_tenant_id`), enforce `WHERE tenant_id = ?` in DB queries and `SemanticCache.lookup`, and run automated cross-tenant tests (`test_hybrid_retrieval.py`, `test_production.py`).

### 66. How do you handle PII in prompts, logs and traces?
- **Answer points:** Run `redact_pii` (`packages/core/security.py`) stripping emails, phones, PAN, Aadhaar, and API keys *before* persisting to `TraceStore` (`packages/core/observability.py`), enforce retention TTLs (30 days in policy), and restrict trace access.

### 67. What are guardrails and what are their limits?
- **Answer points:** Guardrails (regex/classifier input-output filters like Bedrock Guardrails) block known toxic/injection patterns and PII, but produce false positives on legitimate security docs and false negatives on obfuscated attacks—so combine them with architectural controls (least privilege, SQL filters, human approval).

### 68. How would you respond if a user got the system prompt to leak?
- **Answer points:** First, treat system prompts as *non-secret* by design (never put API keys, DB strings, or hidden business secrets in prompts). Respond by reviewing traces to see how it leaked, patching any genuine data exposure, rotating any accidentally exposed credential immediately, and tightening output filtering/eval regression tests.

---

## H. System Design Prompts (Q69–Q74)
*Practise each in 35–45 minutes: clarify requirements -> sketch components -> data flow -> failure modes -> **evals, cost/query, wrong-model handling, and rollback**.*

69. **Design an internal HR-policy chatbot for a 50,000-employee company with strict access controls.**
    - *Focus:* IdP/SSO group ACLs synced into vector metadata (`country`, `band`, `dept`), server-side ACL filter at query time, cache keys including ACL hash, policy effective-date citations, refusal on missing regions.
70. **Design a customer-support agent that can look up orders and issue refunds with human approval.**
    - *Focus:* Read-only lookup tools run freely; `issue_refund` hits a persistent state checkpoint (human-in-the-loop approval UI) above a dollar threshold, idempotency key on payment gateway calls, strict audit log.
71. **Design a document-processing pipeline that extracts fields from 100,000 invoices per day.**
    - *Focus:* S3 -> SQS -> batch OCR/Textract -> fast model + Pydantic JSON schema -> deterministic math checks (`subtotal + tax == total`) -> low-confidence routing to human review; cost via batching & small models.
72. **Design a code-search assistant for a large monorepo.**
    - *Focus:* Tree-sitter/AST chunking at function/class boundaries, hybrid BM25 (exact symbol/path names) + code embeddings, incremental indexing on git commit diffs, repo/path ACL enforcement.
73. **Design a multi-language RAG system for legal documents where citations must be exact.**
    - *Focus:* Multilingual embeddings + language-aware BM25, hierarchical parent-child chunks keyed by exact clause/section numbers, strict post-hoc quote/span verification, zero-tolerance abstention when unsure.
74. **Design an evaluation platform that lets teams test prompt and model changes before release.**
    - *Focus:* Versioned golden datasets, isolated async eval runners, deterministic metrics + calibrated pairwise LLM judges, latency/cost regression diffs, CI release gates, and instant prompt/model alias rollback.

---

## I. Resume and Behavioural Questions (Q75–Q83)

75. **Walk me through your TCS RAG project. What exactly did you build versus your team?**
    - *Tip:* Draw a sharp line between your own code/modules (e.g., ingestion Lambda, Bedrock prompt/validation, OpenSearch query/filters, or UI) and teammates' work.
76. **You moved from frontend work to GenAI. Why, and what did you have to learn?**
    - *Tip:* Connect frontend strength (streaming UIs, state machines, API contracts, UX latency) to SSE streaming, citation UX, and LangGraph—plus the new backend skills you learned (retrieval metrics, evals, security, infra).
77. **Tell me about a production bug in an LLM system and how you found the root cause.**
    - *Tip:* Use a concrete trace-driven debugging story (e.g., invalid JSON breaking downstream parser, stale chunks after doc update, or duplicate chunks on retry).
78. **Tell me about a time retrieval quality surprised you. What did the data show?**
    - *Tip:* Cite exact evidence from your evals (e.g., fixed vector scoring `0.562` relevance on exact codes/policies vs hybrid BM25+rerank jumping to `0.812`).
79. **What is the biggest trade-off you made in DocPilot, and what would you change with more time?** **(Project)**
    - *Tip:* SQLite + local in-memory BM25/NumPy for zero-AWS portability vs managed OpenSearch/`pgvector` + live cross-encoder reranking + React/TS frontend.
80. **How do you stay current without chasing every new framework?**
    - *Tip:* Focus on durable fundamentals (retrieval math, evals, tool schemas, caching, security) behind thin interfaces (`LLMProvider`, `MCP`), testing new tools against the same golden set.
81. **Tell me about a disagreement on a technical decision and how it was resolved.**
    - *Tip:* Frame around data/evals resolving opinion (e.g., proving hybrid search beat vector-only on the golden set, or choosing explicit state control over opaque managed agents).
82. **Where does your system still fail?** **(Project)**
    - *Tip:* Be candid: scanned image PDFs without OCR, single-node SQLite concurrency limits, regex-only injection detection, and small 10-case starter golden set.
83. **How would you explain RAG to a non-technical manager in 30 seconds?**
    - *Tip:* *"Instead of asking an AI to answer from memory—where it guesses or uses outdated info—RAG works like an open-book exam: first it searches your company's latest approved documents for the exact relevant pages, and then asks the AI to answer strictly from those pages with clickable citations, or say 'I don't know'."*

---

## J. Coding Exercises to Practise (J1–J9)

1. **Cosine similarity & top-$k$ search with NumPy** $\rightarrow$ Compare with [vector.py](file:///D:/Coding/docpilot/packages/retrieval/vector.py).
2. **Token-aware text chunker with overlap preserving sentence boundaries** $\rightarrow$ Compare with [chunkers.py](file:///D:/Coding/docpilot/packages/ingestion/chunkers.py).
3. **Reciprocal Rank Fusion (RRF) merging BM25 + vector results** $\rightarrow$ Compare with [hybrid.py](file:///D:/Coding/docpilot/packages/retrieval/hybrid.py).
4. **Retry decorator with exponential backoff and jitter** $\rightarrow$ Practice writing from scratch without `tenacity`, compare with [llm.py](file:///D:/Coding/docpilot/packages/core/llm.py).
5. **Compute Recall@k and MRR from queries, retrieved IDs, and relevant IDs** $\rightarrow$ Compare with [metrics.py](file:///D:/Coding/docpilot/packages/evals/metrics.py).
6. **Small ReAct loop with 2 tools, `max_steps`, and argument validation** $\rightarrow$ Compare with [graph.py](file:///D:/Coding/docpilot/packages/agents/graph.py).
7. **FastAPI endpoint streaming model output as SSE** $\rightarrow$ Compare with [main.py](file:///D:/Coding/docpilot/apps/api/app/main.py).
8. **Simple LRU cache with TTL + explain semantic cache extension** $\rightarrow$ Compare with [cache.py](file:///D:/Coding/docpilot/packages/core/cache.py).
9. **General DSA:** Solve 2–3 medium array, hashmap, and graph problems per week for product-company coding rounds.
