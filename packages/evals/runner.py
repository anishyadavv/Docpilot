"""4-configuration RAG evaluation runner comparing chunking and retrieval choices."""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from apps.api.app.config import get_settings
from packages.agents.graph import DocPilotAgent
from packages.agents.mcp_server import DocPilotMCPServer
from packages.agents.tools import ToolBox
from packages.core.llm import GeminiProvider, LLMProvider, MockLLMProvider
from packages.evals.metrics import (
    answer_relevance,
    lexical_faithfulness,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from packages.ingestion.chunkers import ChunkStrategy
from packages.ingestion.pipeline import IngestionPipeline
from packages.retrieval.hybrid import HybridRetriever, RetrievalConfig
from packages.retrieval.rag import RAGService
from packages.retrieval.store import SQLiteVectorStore

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SAMPLE_DOCS = REPO_ROOT / "data" / "sample_docs"
DEFAULT_GOLDEN_SET = Path(__file__).resolve().parent / "golden_set.json"


@dataclass
class ConfigEvalResult:
    name: str
    strategy: ChunkStrategy
    mode: str
    use_reranker: bool
    recall_at_5: float
    mrr: float
    ndcg_at_5: float
    faithfulness: float
    answer_relevance: float
    refusal_accuracy: float
    avg_latency_ms: float


def _default_eval_provider() -> LLMProvider:
    settings = get_settings()
    if settings.llm_provider == "gemini" and settings.gemini_api_key:
        return GeminiProvider(
            api_key=settings.gemini_api_key,
            fast_model=settings.gemini_model_id,
            strong_model=settings.gemini_strong_model_id,
        )
    return MockLLMProvider()


def run_eval_suite(
    *,
    llm: LLMProvider | None = None,
    sample_docs_dir: Path = DEFAULT_SAMPLE_DOCS,
    golden_set_path: Path = DEFAULT_GOLDEN_SET,
) -> dict[str, Any]:
    """Benchmark 4 retrieval configurations against the hand-written golden set."""
    provider = llm or _default_eval_provider()
    golden = json.loads(golden_set_path.read_text(encoding="utf-8"))
    rag_cases = golden["rag_cases"]
    agent_cases = golden.get("agent_cases", [])

    configs: list[tuple[str, ChunkStrategy, RetrievalConfig]] = [
        (
            "1_fixed_vector",
            "fixed",
            RetrievalConfig(mode="vector", strategy="fixed", top_k=5, use_reranker=False),
        ),
        (
            "2_fixed_bm25",
            "fixed",
            RetrievalConfig(mode="bm25", strategy="fixed", top_k=5, use_reranker=False),
        ),
        (
            "3_semantic_hybrid_rerank",
            "semantic",
            RetrievalConfig(mode="hybrid", strategy="semantic", top_k=5, use_reranker=True),
        ),
        (
            "4_hierarchical_hybrid_rerank",
            "hierarchical",
            RetrievalConfig(mode="hybrid", strategy="hierarchical", top_k=5, use_reranker=True),
        ),
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "eval.db"
        store = SQLiteVectorStore(db_path)
        pipeline = IngestionPipeline(store=store, llm=provider)
        retriever = HybridRetriever(store=store, llm=provider)
        rag = RAGService(retriever=retriever, llm=provider, min_score=0.10)

        doc_files = sorted(sample_docs_dir.glob("*.md"))
        for strategy in ("fixed", "semantic", "hierarchical"):
            for path in doc_files:
                pipeline.ingest(
                    tenant_id="eval",
                    filename=path.name,
                    content=path.read_bytes(),
                    strategy=strategy,
                )

        results: list[ConfigEvalResult] = []
        for label, strategy, rcfg in configs:
            recalls, mrrs, ndcgs, faiths, rels, refusals, lats = (
                [],
                [],
                [],
                [],
                [],
                [],
                [],
            )
            for case in rag_cases:
                ans = rag.answer(tenant_id="eval", question=case["question"], config=rcfg)
                lats.append(ans.latency_ms)
                retrieved_files = [rc.chunk.filename for rc in ans.retrieved_chunks]

                if case["answerable"]:
                    expected = [case["expected_source"]]
                    recalls.append(recall_at_k(retrieved_files, expected, k=5))
                    mrrs.append(reciprocal_rank(retrieved_files, expected))
                    ndcgs.append(ndcg_at_k(retrieved_files, expected, k=5))
                    ctx_texts = [
                        rc.chunk.parent_text or rc.chunk.text for rc in ans.retrieved_chunks
                    ]
                    faiths.append(lexical_faithfulness(ans.answer, ctx_texts))
                    rels.append(answer_relevance(ans.answer, case["expected_keywords"]))
                else:
                    refusals.append(1.0 if ans.refused else 0.0)

            results.append(
                ConfigEvalResult(
                    name=label,
                    strategy=strategy,
                    mode=rcfg.mode,
                    use_reranker=rcfg.use_reranker,
                    recall_at_5=round(_mean(recalls), 4),
                    mrr=round(_mean(mrrs), 4),
                    ndcg_at_5=round(_mean(ndcgs), 4),
                    faithfulness=round(_mean(faiths), 4),
                    answer_relevance=round(_mean(rels), 4),
                    refusal_accuracy=round(_mean(refusals), 4),
                    avg_latency_ms=round(_mean(lats), 2),
                )
            )

        toolbox = ToolBox(db_path=db_path, retriever=retriever)
        mcp = DocPilotMCPServer(toolbox)
        agent = DocPilotAgent(llm=provider, mcp=mcp)
        agent_rows: list[dict[str, Any]] = []
        for ac in agent_cases:
            res = agent.run(tenant_id="eval", question=ac["question"])
            agent_rows.append(
                {
                    "id": ac["id"],
                    "expected_tool": ac["expected_tool"],
                    "tools_used": res.tools_used,
                    "tool_match": ac["expected_tool"] in res.tools_used,
                    "steps": res.steps_taken,
                }
            )

    tool_acc = round(
        sum(1 for r in agent_rows if r["tool_match"]) / max(1, len(agent_rows)),
        4,
    )
    return {
        "provider": type(provider).__name__,
        "configs": [asdict(r) for r in results],
        "agent": {
            "tool_selection_accuracy": tool_acc,
            "cases": agent_rows,
        },
        "golden_set_counts": {
            "answerable": sum(1 for c in rag_cases if c["answerable"]),
            "unanswerable": sum(1 for c in rag_cases if not c["answerable"]),
            "agent_scenarios": len(agent_cases),
        },
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# DocPilot Evaluation Report (4 Configurations)",
        "",
        (
            "| Configuration | Strategy | Mode | Rerank | Recall@5 | MRR | nDCG@5 | "
            "Faithfulness | Relevance | Refusal Acc | Avg Latency (ms) |"
        ),
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in report["configs"]:
        lines.append(
            f"| {c['name']} | {c['strategy']} | {c['mode']} | {c['use_reranker']} | "
            f"{c['recall_at_5']:.3f} | {c['mrr']:.3f} | {c['ndcg_at_5']:.3f} | "
            f"{c['faithfulness']:.3f} | {c['answer_relevance']:.3f} | "
            f"{c['refusal_accuracy']:.3f} | {c['avg_latency_ms']:.2f} |"
        )
    if "provider" in report:
        lines.insert(1, f"Provider: `{report['provider']}`")
    if "agent" in report:
        acc = report["agent"]["tool_selection_accuracy"]
        lines.extend(["", f"**Agent Tool-Selection Accuracy:** {acc:.1%}"])
    return "\n".join(lines)


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run DocPilot 4-config & agent evaluation.")
    parser.add_argument("--mock", action="store_true", help="Force offline MockLLMProvider")
    cli_args = parser.parse_args()
    chosen = MockLLMProvider() if cli_args.mock else None
    print(format_markdown_report(run_eval_suite(llm=chosen)))
