# Architecture Decision Records (ADRs)

## ADR-001: LangChain Gemini Integration + Swappable `LLMProvider`
- **Context:** We want idiomatic LangChain components (`ChatGoogleGenerativeAI`, `GoogleGenerativeAIEmbeddings`) for live inference while keeping unit tests and CI fast, deterministic, and key-free.
- **Decision:** Implement `GeminiProvider` with `langchain-google-genai` behind our narrow `LLMProvider` Protocol (`packages/core/llm.py`), paired with `MockLLMProvider` for tests/CI.
- **Trade-off:** Standard LangChain models/messages for live Gemini calls, zero API spend or flakiness in `pytest`.

## ADR-002: Custom LangChain `BaseRetriever` for Hybrid Search
- **Context:** Standard vector retrievers miss exact identifiers (`ERR-429-BEDROCK`, `HR-WFH-30`).
- **Decision:** Subclass `langchain_core.retrievers.BaseRetriever` in `packages/retrieval/hybrid.py` (`HybridRetriever`) to fuse Okapi BM25 + NumPy vector cosine with Reciprocal Rank Fusion (`k=60`) and second-stage reranking, returning standard LangChain `Document` objects.
- **Storage Trade-off:** SQLite (`packages/retrieval/store.py`) keeps local setup zero-dependency; `HybridRetriever` can later swap its backend to `pgvector` or Qdrant without changing the LangGraph graph.

## ADR-003: LangGraph `StateGraph` for Explicit RAG Orchestration
- **Context:** A linear RAG chain makes conditional branching (security blocks, two-tier cache short-circuits, abstention routing, and trace logging) messy.
- **Decision:** Compile the RAG pipeline as a `langgraph.graph.StateGraph` (`guard_and_cache -> retrieve -> abstain | generate -> record_trace`) in `packages/retrieval/rag.py`.
- **Benefit:** Explicit typed state (`RAGState`), clean conditional edges, and easy step-by-step observability.
