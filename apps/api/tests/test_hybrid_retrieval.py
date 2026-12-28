from pathlib import Path

from packages.core.llm import MockLLMProvider
from packages.ingestion.pipeline import IngestionPipeline
from packages.retrieval.hybrid import HybridRetriever, RetrievalConfig, reciprocal_rank_fusion
from packages.retrieval.store import SQLiteVectorStore


def test_reciprocal_rank_fusion_orders_shared_top_hits_first() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d", "a"]], k=60)
    assert fused["b"] > fused["c"]
    assert fused["a"] > fused["d"]


def test_hybrid_ranks_exact_error_code_first(tmp_path: Path) -> None:
    store = SQLiteVectorStore(tmp_path / "hybrid.db")
    llm = MockLLMProvider()
    pipeline = IngestionPipeline(store=store, llm=llm)
    retriever = HybridRetriever(store=store, llm=llm)

    pipeline.ingest(
        filename="hr.md",
        content=b"## Leave\nEmployees receive 24 Earned Leave days per year.",
        strategy="hierarchical",
    )
    pipeline.ingest(
        filename="runbook.md",
        content=(
            b"## Error ERR-429-BEDROCK\nApply exponential backoff with jitter up to 3 attempts."
        ),
        strategy="hierarchical",
    )

    _, hits = retriever.retrieve(
        query="ERR-429-BEDROCK",
        config=RetrievalConfig(mode="hybrid", strategy="hierarchical", top_k=2),
    )
    assert len(hits) == 2
    assert hits[0].chunk.filename == "runbook.md"
    assert hits[0].bm25_score > 0

    # Also works as a standard LangChain BaseRetriever returning Document objects
    docs = retriever.invoke("ERR-429-BEDROCK")
    assert len(docs) == 2
    assert docs[0].metadata["filename"] == "runbook.md"
