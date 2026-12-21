from pathlib import Path

from packages.core.llm import MockLLMProvider
from packages.ingestion.pipeline import IngestionPipeline
from packages.retrieval.hybrid import HybridRetriever, RetrievalConfig, reciprocal_rank_fusion
from packages.retrieval.store import SQLiteVectorStore


def test_reciprocal_rank_fusion_orders_shared_top_hits_first() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d", "a"]], k=60)
    assert fused["b"] > fused["c"]
    assert fused["a"] > fused["d"]


def test_hybrid_finds_exact_error_code_and_isolates_tenants(tmp_path: Path) -> None:
    store = SQLiteVectorStore(tmp_path / "hybrid.db")
    llm = MockLLMProvider()
    pipeline = IngestionPipeline(store=store, llm=llm)
    retriever = HybridRetriever(store=store, llm=llm)

    pipeline.ingest(
        tenant_id="acme",
        filename="runbook.md",
        content=(
            b"## Error ERR-429-BEDROCK\nApply exponential backoff with jitter up to 3 attempts."
        ),
        strategy="hierarchical",
    )
    pipeline.ingest(
        tenant_id="other",
        filename="secret.md",
        content=b"## Secret\nERR-429-BEDROCK confidential notes for other tenant.",
        strategy="hierarchical",
    )

    _, hits = retriever.retrieve(
        tenant_id="acme",
        query="ERR-429-BEDROCK",
        config=RetrievalConfig(mode="hybrid", strategy="hierarchical", top_k=3),
    )
    assert len(hits) == 1
    assert hits[0].chunk.tenant_id == "acme"
    assert hits[0].bm25_score > 0
