from pathlib import Path

from packages.core.llm import MockLLMProvider
from packages.ingestion.pipeline import IngestionPipeline
from packages.retrieval.store import SQLiteVectorStore


def test_idempotent_ingestion_update_and_tenant_isolation(tmp_path: Path) -> None:
    store = SQLiteVectorStore(tmp_path / "test.db")
    pipeline = IngestionPipeline(store=store, llm=MockLLMProvider())

    doc_v1 = b"# Leave Policy\n\nFull-time employees receive 24 days of Earned Leave."
    r1 = pipeline.ingest(tenant_id="acme", filename="leave.md", content=doc_v1)
    assert r1.status == "indexed"
    assert r1.version == 1

    # Duplicate delivery must not create extra chunks or bump version
    r_dup = pipeline.ingest(tenant_id="acme", filename="leave.md", content=doc_v1)
    assert r_dup.status == "skipped_duplicate"
    assert r_dup.version == 1

    # Updated content replaces stale chunks cleanly
    doc_v2 = b"# Leave Policy\n\nFull-time employees receive 26 days of Earned Leave."
    r2 = pipeline.ingest(tenant_id="acme", filename="leave.md", content=doc_v2)
    assert r2.status == "updated"
    assert r2.version == 2

    acme_chunks = store.list_chunks(tenant_id="acme")
    assert all("26 days" in c.text for c in acme_chunks)

    # Tenant B must see zero chunks from Tenant A
    assert store.list_chunks(tenant_id="other-tenant") == []
