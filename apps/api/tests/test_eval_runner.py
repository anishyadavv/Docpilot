from packages.core.llm import MockLLMProvider
from packages.evals.runner import run_eval_suite


def test_eval_suite_benchmarks_four_configurations() -> None:
    report = run_eval_suite(llm=MockLLMProvider())
    assert len(report["configs"]) == 4

    hybrid_configs = [c for c in report["configs"] if c["mode"] == "hybrid"]
    assert all(c["recall_at_5"] >= 0.75 for c in hybrid_configs)
    assert all(c["refusal_accuracy"] >= 0.80 for c in report["configs"])
