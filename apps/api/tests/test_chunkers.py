from pathlib import Path

from packages.core.llm import MockLLMProvider
from packages.ingestion.chunkers import chunk_text
from packages.ingestion.pipeline import IngestionPipeline
from packages.retrieval.store import SQLiteVectorStore

SAMPLE_MD = """# Engineering Handbook

## Deployment Rules
Deployments run Monday through Thursday before 16:00 IST. Every service needs passing CI tests,
lint checks, and an evaluation report before merging into main. Rollbacks use the previous tag.

## Incident Escalation
Page the primary on-call engineer for any SEV-1 outage lasting more than 5 minutes.
Postmortems are due within 48 hours with concrete action items and owners.
"""


def test_all_three_chunking_strategies_and_hierarchical_parents(tmp_path: Path) -> None:
    fixed = chunk_text(SAMPLE_MD, strategy="fixed", max_tokens=60, overlap_tokens=15)
    semantic = chunk_text(SAMPLE_MD, strategy="semantic", max_tokens=60)
    hier = chunk_text(SAMPLE_MD, strategy="hierarchical", max_tokens=60)

    assert len(fixed) >= 2
    assert len(semantic) >= 2
    assert len(hier) >= len(fixed)
    assert all(c.parent_text is not None for c in hier)
    assert any(len(c.parent_text or "") > len(c.text) for c in hier)

    # Same document can be indexed under multiple strategies cleanly
    store = SQLiteVectorStore(tmp_path / "chunks.db")
    pipeline = IngestionPipeline(store=store, llm=MockLLMProvider())
    r_fix = pipeline.ingest(
        tenant_id="acme", filename="handbook.md", content=SAMPLE_MD.encode(), strategy="fixed"
    )
    r_hier = pipeline.ingest(
        tenant_id="acme",
        filename="handbook.md",
        content=SAMPLE_MD.encode(),
        strategy="hierarchical",
    )
    assert r_fix.status == "indexed"
    assert r_hier.status == "indexed"
    hier_stored = store.list_chunks(tenant_id="acme", strategy="hierarchical")
    assert len(hier_stored) >= 1
    assert all(c.parent_text is not None for c in hier_stored)
