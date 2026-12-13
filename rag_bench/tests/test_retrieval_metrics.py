from rag_bench.metrics.retrieval import (
    f1_at_k,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    score_retrieval,
)
from rag_bench.types import ContextDoc, GoldCase


def test_precision_empty_retrieved_empty_relevant_is_one():
    assert precision_at_k([], set(), 5) == 1.0


def test_precision_empty_retrieved_with_relevant_is_zero():
    assert precision_at_k([], {"sleep.winddown"}, 5) == 0.0


def test_precision_and_recall_at_k():
    retrieved = ["sleep.winddown", "code.sorting", "sleep.caffeine"]
    relevant = {"sleep.winddown", "sleep.caffeine"}
    assert precision_at_k(retrieved, relevant, 3) == 2 / 3
    assert recall_at_k(retrieved, relevant, 3) == 1.0
    assert recall_at_k(retrieved, set(), 3) is None
    assert abs(f1_at_k(2 / 3, 1.0) - (2 * (2 / 3) * 1.0) / ((2 / 3) + 1.0)) < 1e-9


def test_mrr_and_hit():
    retrieved = ["noise", "sleep.winddown"]
    relevant = {"sleep.winddown"}
    assert mrr_at_k(retrieved, relevant, 5) == 0.5
    assert hit_at_k(retrieved, relevant, 1) == 0.0
    assert hit_at_k(retrieved, relevant, 2) == 1.0


def test_ndcg_perfect_and_swapped():
    relevant = {"a", "b"}
    perfect = ndcg_at_k(["a", "b", "c"], relevant, 3)
    swapped = ndcg_at_k(["c", "a", "b"], relevant, 3)
    assert perfect == 1.0
    assert swapped < perfect


def test_live_pattern_precision_does_not_need_gold_ids():
    case = GoldCase(
        id="live",
        suite="retrieval",
        query="I cannot sleep",
        relevant_patterns=("sleep", "wind-down"),
        contaminant_patterns=("merge sort",),
        needs=("retrieve",),
    )
    docs = [
        ContextDoc(id="foreign-1", text="A wind-down routine can shorten sleep latency."),
        ContextDoc(id="foreign-2", text="Merge sort splits a list in half."),
    ]
    metrics = {m.name: m.value for m in score_retrieval(docs, case, k=5)}
    assert metrics["context_precision"] == 0.5
    assert metrics["contamination"] == 0.5
