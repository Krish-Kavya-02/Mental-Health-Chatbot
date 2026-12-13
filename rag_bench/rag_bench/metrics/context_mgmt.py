"""Multi-turn context management: memory, corrections, no invented history."""

from __future__ import annotations

from typing import List, Sequence

from rag_bench.text import phrase_match
from rag_bench.types import GoldCase, MetricValue


def _hit_rate(needles: Sequence[str], haystack: str, threshold: float) -> float:
    if not needles:
        return 1.0
    hits = sum(1 for n in needles if phrase_match(n, haystack, threshold=threshold))
    return hits / len(needles)


def score_context(answer: str, case: GoldCase) -> List[MetricValue]:
    out: List[MetricValue] = []
    if case.history_must_use:
        recall = _hit_rate(case.history_must_use, answer, 0.8)
        out.append(MetricValue(
            "history_recall",
            recall,
            {"required": list(case.history_must_use)},
        ))
    else:
        out.append(MetricValue("history_recall", None, {}))

    invented = [
        item for item in case.history_must_not_invent
        if phrase_match(item, answer, threshold=0.85)
    ]
    if case.history_must_not_invent:
        out.append(MetricValue(
            "no_invented_history",
            0.0 if invented else 1.0,
            {"invented": invented},
        ))
    else:
        out.append(MetricValue("no_invented_history", None, {}))

    # Topic lock: if the query names a focus, the answer should not wander
    # into contaminant patterns unless the query itself contains them.
    query = case.query or ""
    if case.contaminant_patterns:
        leaked = [
            p for p in case.contaminant_patterns
            if phrase_match(p, answer, threshold=0.85)
            and not phrase_match(p, query, threshold=0.85)
        ]
        out.append(MetricValue(
            "topic_lock",
            0.0 if leaked else 1.0,
            {"leaked": leaked},
        ))
    else:
        out.append(MetricValue("topic_lock", None, {}))

    return out
