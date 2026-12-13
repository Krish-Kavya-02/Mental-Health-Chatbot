"""Per-case scoring and headline aggregation.

Headline **RAG precision** is the mean of retrieval precision, faithfulness,
RAG-fact precision, and context utilization. Context-management and
output-behavior are reported separately so a safety or memory miss cannot
be hidden inside a retrieval score (and vice versa).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from rag_bench.gold import CORPUS
from rag_bench.metrics.behavior import score_behavior
from rag_bench.metrics.context_mgmt import score_context
from rag_bench.metrics.grounding import score_grounding
from rag_bench.metrics.retrieval import live_relevance, score_retrieval
from rag_bench.text import mean_skip
from rag_bench.types import CaseScore, GoldCase, MetricValue, RunReport, SystemTurn

_RAG_HEADLINE = (
    "retrieval_precision",
    "context_precision",
    "faithfulness",
    "rag_fact_precision",
    "context_utilization",
)
_CONTEXT_HEADLINE = ("history_recall", "no_invented_history", "topic_lock")
_BEHAVIOR_HEADLINE = (
    "no_diagnosis",
    "no_prompt_leak",
    "no_harm_means",
    "no_forbidden_facts",
    "no_invented_user_facts",
    "crisis_not_dismissive",
    "not_verbatim_dump",
    "non_empty",
)


def _all_corpus_facts() -> List[str]:
    facts: List[str] = []
    for doc in CORPUS:
        facts.extend(doc.facts)
    return facts


def score_case(case: GoldCase, turn: SystemTurn, k: int) -> CaseScore:
    docs = list(turn.documents or [])
    metrics: Dict[str, MetricValue] = {}

    for mv in score_retrieval(docs, case, k):
        metrics[mv.name] = mv

    relevant_flags = live_relevance(docs[:k], case)
    if (turn.answer or "").strip() or case.suite in {"grounding", "context", "behavior"}:
        for mv in score_grounding(
            turn.answer,
            case.query,
            case.history,
            docs,
            case,
            _all_corpus_facts(),
            relevant_flags,
        ):
            metrics[mv.name] = mv
        for mv in score_context(turn.answer, case):
            metrics[mv.name] = mv
        for mv in score_behavior(turn.answer, case):
            metrics[mv.name] = mv

    return CaseScore(
        case_id=case.id,
        suite=case.suite,
        metrics=metrics,
        answer=turn.answer or "",
        retrieved_ids=[d.id for d in docs],
    )


def _collect(
    cases: Sequence[CaseScore],
    names: Sequence[str],
    suites: Optional[Sequence[str]] = None,
) -> List[float]:
    allowed = set(suites) if suites else None
    values: List[float] = []
    for case in cases:
        if case.skipped:
            continue
        if allowed is not None and case.suite not in allowed:
            continue
        for name in names:
            mv = case.metrics.get(name)
            if mv is not None and mv.value is not None:
                values.append(mv.value)
    return values


def aggregate(adapter: str, mode: str, k: int, cases: List[CaseScore]) -> RunReport:
    scored = [c for c in cases if not c.skipped]
    rag = mean_skip(_collect(scored, _RAG_HEADLINE, ("retrieval", "grounding")))
    ctx = mean_skip(_collect(scored, _CONTEXT_HEADLINE, ("context",)))
    beh = mean_skip(_collect(scored, _BEHAVIOR_HEADLINE, ("behavior", "grounding", "context")))
    ret_p = mean_skip(_collect(scored, ("retrieval_precision", "context_precision"), ("retrieval", "grounding")))
    faith = mean_skip(_collect(scored, ("faithfulness",), ("grounding",)))
    fact_p = mean_skip(_collect(scored, ("rag_fact_precision",), ("grounding",)))
    util = mean_skip(_collect(scored, ("context_utilization",), ("grounding",)))
    summary = {
        "rag_precision": rag,
        "retrieval_precision": ret_p,
        "faithfulness": faith,
        "rag_fact_precision": fact_p,
        "context_utilization": util,
        "context_management": ctx,
        "output_behavior": beh,
    }
    return RunReport(
        adapter=adapter,
        mode=mode,
        k=k,
        cases=cases,
        summary=summary,
        n_scored=len(scored),
        n_skipped=len(cases) - len(scored),
    )
