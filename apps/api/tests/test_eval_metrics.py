from packages.evals.metrics import (
    answer_relevance,
    lexical_faithfulness,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_retrieval_and_generation_metrics() -> None:
    retrieved = ["a.md", "b.md", "c.md", "d.md"]

    assert recall_at_k(retrieved, ["c.md"], k=5) == 1.0
    assert recall_at_k(retrieved, ["c.md"], k=2) == 0.0
    assert reciprocal_rank(retrieved, ["b.md"]) == 0.5
    assert reciprocal_rank(retrieved, ["missing.md"]) == 0.0
    assert 0.0 < ndcg_at_k(retrieved, ["b.md", "c.md"], k=5) < 1.0

    # Faithfulness detects ungrounded hallucinated terms
    assert (
        lexical_faithfulness("24 days Earned Leave", ["Employees get 24 days Earned Leave"]) == 1.0
    )
    assert lexical_faithfulness("24 days bonus Ferrari", ["Employees get 24 days"]) < 1.0

    assert answer_relevance("Code HR-WFH-30 applies.", ["HR-WFH-30"]) == 1.0
    assert answer_relevance("I don't know.", ["HR-WFH-30"]) == 0.0
