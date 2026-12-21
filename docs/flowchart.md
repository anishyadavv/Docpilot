# DocPilot — End-to-End Project Flowchart

```mermaid
flowchart TD
    UI["Client / Browser UI (apps/web/index.html)"] --> API["FastAPI App (apps/api/app/main.py)"]

    %% 1. INGESTION FLOW
    subgraph ING["1. Event-Driven Ingestion Flow"]
        direction TB
        API -->|"POST /v1/documents/upload"| TID1["validate_tenant_id (security.py)"]
        TID1 --> HASH["SHA-256 content_hash Check (pipeline.py)"]
        HASH -->|"Same hash exists"| SKIP["Return skipped_duplicate"]
        HASH -->|"New or updated"| QUEUE["IngestionQueue (queue.py, max 3 attempts)"]
        QUEUE -->|"Retries exhausted"| DLQ["Isolate in ingestion_dlq"]
        QUEUE --> PARSE["parse_document (.md/.txt/.docx/.pdf)"]
        PARSE --> CHUNK["chunk_text (fixed / semantic / hierarchical)"]
        CHUNK --> EMB["LLMProvider.embed (Gemini or Mock)"]
        EMB --> UPSERT["SQLiteVectorStore.upsert_document (delete stale chunks)"]
    end

    %% 2. RAG Q&A FLOW
    subgraph RAG["2. Hybrid RAG + Streaming Flow"]
        direction TB
        API -->|"POST /v1/ask or /v1/ask/stream"| GUARD1["validate_tenant_id + scan_prompt_injection"]
        GUARD1 -->|"Injection flagged"| BLOCK1["Block Request (model=guardrail)"]
        GUARD1 -->|"Clean"| ECACHE["TTLLRUCache Lookup (exact key)"]
        ECACHE -->|"Hit"| RET1["Return Cached Answer ($0)"]
        ECACHE -->|"Miss"| SCACHE["SemanticCache Lookup (cosine >= 0.94, tenant-scoped)"]
        SCACHE -->|"Hit"| RET1
        SCACHE -->|"Miss"| REWRITE["Optional Query Rewrite (fast tier)"]
        REWRITE --> SQLF["SQLiteVectorStore.list_chunks (WHERE tenant_id = ?)"]
        SQLF --> PAR["BM25Index + NumPy Vector Cosine"]
        PAR --> RRF["Reciprocal Rank Fusion (k=60) + Reranker"]
        RRF --> ABST{"Sufficient Evidence?"}
        ABST -->|"No"| REFUSE["Return 'I don't know' (abstention_gate)"]
        ABST -->|"Yes"| SAN["sanitize_retrieved_chunk + Strong LLM"]
        SAN --> CITE["Verify [chunk_id] Citations + Save Session TTL"]
        CITE --> TRACE1["TraceStore.record (redact_pii, cost, latency)"]
    end

    %% 3. AGENT + MCP FLOW
    subgraph AGT["3. Bounded Agent + MCP Flow"]
        direction TB
        API -->|"POST /v1/agent"| GUARD2["validate_tenant_id + scan_prompt_injection"]
        GUARD2 -->|"Injection flagged"| BLOCK2["Block Request (intent=blocked)"]
        GUARD2 -->|"Clean"| INTENT["classify_intent (fast tier: rag vs agent)"]
        INTENT --> LOOP{"Step < max_steps?"}
        LOOP -->|"Yes"| PLAN["Plan Next Action (strong tier)"]
        PLAN -->|"action=finish"| FIN["Synthesize Final Answer"]
        PLAN -->|"Repeated tool+args"| LGUARD["loop_guard Stops Repeat"] --> FIN
        PLAN -->|"action=call_tool"| MCP["DocPilotMCPServer JSON-RPC (timeout 5s)"]
        MCP --> T1["document_search (HybridRetriever)"]
        MCP --> T2["read_only_sql (?mode=ro + authorizer)"]
        MCP --> T3["safe_calculator (AST parser)"]
        MCP --> T4["mock_ticket_api (Pydantic enum + SQLite)"]
        T1 & T2 & T3 & T4 --> LOOP
        LOOP -->|"Limit reached"| FIN
        FIN --> TRACE2["TraceStore.record (trajectory + cost)"]
    end

    %% 4. OBSERVABILITY, EVALS & CI
    subgraph OPS["4. Observability, Evals & CI"]
        direction TB
        API -->|"GET /v1/metrics"| METRICS["TraceStore.summary (p50/p95 latency, avg cost, cache rate)"]
        API -->|"POST /v1/evals/run"| EVAL["run_eval_suite (4 RAG configs + Agent scenarios)"]
        GOLDEN["golden_set.json + data/sample_docs"] --> EVAL
        CI["GitHub Actions (.github/workflows/ci.yml)"] -->|"ruff + pytest + runner"| EVAL
    end
```

## Module Quick Reference
- **API & UI:** `apps/api/app/main.py`, `apps/api/app/dependencies.py`, `apps/web/index.html`
- **Core (LLM, Security, Cache, Traces):** `packages/core/llm.py`, `security.py`, `cache.py`, `observability.py`
- **Ingestion:** `packages/ingestion/parsers.py`, `chunkers.py`, `queue.py`, `pipeline.py`
- **Retrieval & RAG:** `packages/retrieval/store.py`, `bm25.py`, `hybrid.py`, `rag.py`
- **Agents & MCP:** `packages/agents/tools.py`, `mcp_server.py`, `graph.py`
- **Evals & Infra:** `packages/evals/metrics.py`, `golden_set.json`, `runner.py`, `infra/terraform/main.tf`
