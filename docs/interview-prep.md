# DocPilot Interview Prep Guide (LangChain + LangGraph RAG)

## 1. 30-Second Pitch
> "DocPilot is a production-style Hybrid RAG platform built with Python, FastAPI, LangChain, LangGraph, Gemini API, and SQLite. It uses a LangGraph `StateGraph` to orchestrate prompt-injection checks, two-tier caching, a custom LangChain `BaseRetriever` (BM25 + vector cosine + RRF + reranking), an explicit 'I don't know' abstention branch, verified citations over SSE, PII trace redaction, and a 4-configuration evaluation harness."

---

## 2. Project Questions -> Exact Files in This Repo

| Topic | Exact File & Mechanism |
| :--- | :--- |
| **LangChain LLM & embeddings** | `packages/core/llm.py` (`GeminiProvider` wrapping `ChatGoogleGenerativeAI` & `GoogleGenerativeAIEmbeddings`, plus `generate_structured` JSON retry loop). |
| **LangChain `BaseRetriever` & Hybrid search** | `packages/retrieval/hybrid.py` (`HybridRetriever(BaseRetriever)`): Okapi BM25 + NumPy cosine merged with RRF (`k=60`) + reranker returning `Document` objects. |
| **LangGraph `StateGraph` RAG** | `packages/retrieval/rag.py` (`RAGService._build_graph`): `guard_and_cache -> retrieve -> (abstain | generate) -> record_trace` with conditional edges. |
| **Idempotent ingestion & chunking** | `packages/ingestion/pipeline.py` + `chunkers.py`: SHA-256 `content_hash` skip/update + `fixed`, `semantic`, and `hierarchical` strategies. |
| **SSE streaming** | `apps/api/app/main.py` (`/v1/ask/stream`): JSON-encoded SSE payloads preserving newlines + cache/trace support. |
| **Evaluation harness** | `packages/evals/runner.py` + `golden_set.json`: benchmarks 4 configs on Recall@5, MRR, nDCG@5, faithfulness, relevance, refusal accuracy, and latency. |
| **Cost & latency control** | `packages/core/cache.py` + `observability.py`: fast/strong routing, exact TTL-LRU + semantic cache, p50/p95 & `cost_usd` tracking. |
| **Security & PII** | `packages/core/security.py`: blocks prompt injections, sanitizes retrieved chunks, strips emails/phones/PAN/Aadhaar/keys before trace logging. |
