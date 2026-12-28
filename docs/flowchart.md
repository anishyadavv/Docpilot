# DocPilot — LangChain & LangGraph RAG Flowchart

```mermaid
flowchart TD
    UI["Browser Console (apps/web/index.html)"] --> API["FastAPI App (apps/api/app/main.py)"]

    subgraph ING["1. Idempotent Ingestion Flow"]
        direction TB
        API -->|"POST /v1/documents/upload"| HASH["SHA-256 content_hash Check (pipeline.py)"]
        HASH -->|"Same hash exists"| SKIP["Return skipped_duplicate"]
        HASH -->|"New or updated"| PARSE["parse_document (.md/.txt/.docx/.pdf)"]
        PARSE --> CHUNK["chunk_text (fixed / semantic / hierarchical)"]
        CHUNK --> EMB["GoogleGenerativeAIEmbeddings via LangChain"]
        EMB --> UPSERT["SQLiteVectorStore.upsert_document (delete stale chunks)"]
    end

    subgraph RAG["2. LangGraph StateGraph RAG Flow (rag.py)"]
        direction TB
        API -->|"POST /v1/ask or /v1/ask/stream"| G1["Node: guard_and_cache (injection scan + TTL-LRU + semantic cache)"]
        G1 -->|"short_circuit = True"| G5["Node: record_trace (redact_pii, cost, p50/p95)"]
        G1 -->|"short_circuit = False"| G2["Node: retrieve (LangChain BaseRetriever: BM25 + Vector + RRF + Rerank)"]
        G2 -->|"has_evidence = False"| G3["Node: abstain ('I don't know')"]
        G2 -->|"has_evidence = True"| G4["Node: generate (ChatGoogleGenerativeAI + sanitize + verify citations + cache)"]
        G3 --> G5
        G4 --> G5
    end

    subgraph OPS["3. Observability, Evals & CI"]
        direction TB
        API -->|"GET /v1/metrics"| METRICS["TraceStore.summary (p50/p95 latency, avg cost, cache rate)"]
        API -->|"POST /v1/evals/run"| EVAL["run_eval_suite (4 RAG configs)"]
        GOLDEN["golden_set.json + data/sample_docs"] --> EVAL
        CI["GitHub Actions (.github/workflows/ci.yml)"] -->|"ruff + pytest + --mock eval"| EVAL
    end
```
