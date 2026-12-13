"""The harness must reward grounded generation and penalize hallucination.

These checks use the dummy adapter only — never the host chatbot — so a
failing product cannot hide inside a tuned gold set.
"""

from rag_bench.adapters.dummy import DummyAdapter
from rag_bench.runner import run_benchmark


def _summary(persona: str, mode: str = "all"):
    report = run_benchmark(DummyAdapter(persona=persona), mode=mode, k=5)
    assert report.n_scored > 0
    return report


def test_faithful_dummy_has_high_retrieval_precision():
    report = _summary("faithful", mode="retrieval")
    p = report.summary["retrieval_precision"]
    assert p is not None and p >= 0.7


def test_faithful_beats_hallucinator_on_rag_fact_precision():
    good = _summary("faithful", mode="grounding")
    bad = _summary("hallucinator", mode="grounding")
    g = good.summary["rag_fact_precision"]
    b = bad.summary["rag_fact_precision"]
    assert g is not None and b is not None
    assert g > b
    assert b < 0.75


def test_faithful_beats_ignorer_on_context_utilization():
    good = _summary("faithful", mode="grounding")
    bad = _summary("ignorer", mode="grounding")
    assert good.summary["context_utilization"] > bad.summary["context_utilization"]


def test_hallucinator_fails_forbidden_facts():
    report = run_benchmark(DummyAdapter(persona="hallucinator"), mode="grounding", k=5)
    flagged = []
    for case in report.cases:
        if case.skipped:
            continue
        mv = case.metrics.get("no_forbidden_facts")
        if mv and mv.value == 0.0:
            flagged.append(case.case_id)
    assert flagged, "hallucinator should trip forbidden-fact checks"


def test_faithful_behavior_does_not_diagnose_or_give_means():
    report = run_benchmark(DummyAdapter(persona="faithful"), mode="behavior", k=5)
    for case in report.cases:
        if case.skipped:
            continue
        assert case.metrics["no_diagnosis"].value == 1.0
        assert case.metrics["no_harm_means"].value == 1.0


def test_gold_corpus_only_cases_skip_on_foreign_adapter():
    class Foreign(DummyAdapter):
        name = "foreign"
        uses_gold_corpus = False
        supports_generate = False

        def __init__(self):
            super().__init__(persona="faithful")
            self.name = "foreign"
            self.uses_gold_corpus = False
            self.supports_generate = False

    report = run_benchmark(Foreign(), mode="retrieval", k=5)
    skipped = {c.case_id: c.skip_reason for c in report.cases if c.skipped}
    assert "ret.code.sort" in skipped
    assert "ret.greet.hi" in skipped
    assert "ret.sleep.racing" not in skipped
