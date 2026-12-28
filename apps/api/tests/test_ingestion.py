from pathlib import Path

from packages.core.llm import MockLLMProvider
from packages.ingestion.pipeline import IngestionPipeline
from packages.retrieval.store import SQLiteVectorStore


def test_idempotent_ingestion_and_version_update(tmp_path: Path) -> None:
    store = SQLiteVectorStore(tmp_path / "test.db")
    pipeline = IngestionPipeline(store=store, llm=MockLLMProvider())

    doc_v1 = b"# Leave Policy\n\nFull-time employees receive 24 days of Earned Leave."
    r1 = pipeline.ingest(filename="leave.md", content=doc_v1)
    assert r1.status == "indexed"
    assert r1.version == 1

    # Duplicate upload skips re-embedding
    r_dup = pipeline.ingest(filename="leave.md", content=doc_v1)
    assert r_dup.status == "skipped_duplicate"
    assert r_dup.version == 1

    # Updated content replaces stale chunks cleanly
    doc_v2 = b"# Leave Policy\n\nFull-time employees receive 26 days of Earned Leave."
    r2 = pipeline.ingest(filename="leave.md", content=doc_v2)
    assert r2.status == "updated"
    assert r2.version == 2

    chunks = store.list_chunks()
    assert all("26 days" in c.text for c in chunks)
