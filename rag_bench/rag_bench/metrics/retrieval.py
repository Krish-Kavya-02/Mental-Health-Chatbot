"""Standard IR metrics plus a live-store pattern fallback.

Unjudged documents count as not relevant for precision (TREC-style).
Recall is undefined when the relevant set is empty.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Set

from rag_bench.text import phrase_match
from rag_bench.types import ContextDoc, GoldCase, MetricValue


def precision_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> float:
    ranked = list(retrieved)[:k]
    if not ranked:
        return 1.0 if not relevant else 0.0
    hits = sum(1 for doc_id in ranked if doc_id in relevant)
    return hits / len(ranked)


def recall_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> Optional[float]:
    if not relevant:
        return None
    ranked = set(list(retrieved)[:k])
    return len(ranked & relevant) / len(relevant)


def f1_at_k(p: Optional[float], r: Optional[float]) -> Optional[float]:
    if p is None or r is None:
        return None
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def mrr_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> Optional[float]:
    if not relevant:
        return None
    for i, doc_id in enumerate(list(retrieved)[:k]):
        if doc_id in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> Optional[float]:
    if not relevant:
        return None
    gains = [1.0 if doc_id in relevant else 0.0 for doc_id in list(retrieved)[:k]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(gains, reverse=True)
    # Ideal DCG uses min(k, |relevant|) ones.
    n_rel = min(k, len(relevant))
    ideal = [1.0] * n_rel + [0.0] * max(0, k - n_rel)
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal[:k]))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def hit_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> Optional[float]:
    if not relevant:
        return None
    return 1.0 if set(list(retrieved)[:k]) & relevant else 0.0


def pattern_hits(docs: Sequence[ContextDoc], patterns: Sequence[str]) -> List[bool]:
    return [
        any(phrase_match(p, doc.text, threshold=0.9) or p.lower() in (doc.text or "").lower()
            for p in patterns)
        if patterns else False
        for doc in docs
    ]


def _contains_any(text: str, patterns: Sequence[str]) -> bool:
    blob = text or ""
    low = blob.lower()
    for p in patterns:
        if not p:
            continue
        if p.lower() in low or phrase_match(p, blob, threshold=0.9):
            return True
    return False


def live_relevance(docs: Sequence[ContextDoc], case: GoldCase) -> List[int]:
    """1 relevant, 0 not relevant. Pattern-based; ids win when present."""
    rel_ids = set(case.relevant_ids)
    irr_ids = set(case.irrelevant_ids)
    labels: List[int] = []
    for doc in docs:
        if doc.id and doc.id in rel_ids:
            labels.append(1)
            continue
        if doc.id and doc.id in irr_ids:
            labels.append(0)
            continue
        if _contains_any(doc.text, case.relevant_patterns):
            labels.append(1)
        else:
            labels.append(0)
    return labels


def score_retrieval(docs: Sequence[ContextDoc], case: GoldCase, k: int) -> List[MetricValue]:
    ranked_ids = [d.id for d in docs[:k]]
    relevant = set(case.relevant_ids)
    out: List[MetricValue] = []

    if case.gold_corpus_only or relevant or case.expect_empty_retrieval:
        p = precision_at_k(ranked_ids, relevant, k)
        r = recall_at_k(ranked_ids, relevant, k)
        out.extend([
            MetricValue("retrieval_precision", p, {"k": k, "retrieved": ranked_ids}),
            MetricValue("retrieval_recall", r, {"k": k}),
            MetricValue("retrieval_f1", f1_at_k(p, r), {"k": k}),
            MetricValue("retrieval_mrr", mrr_at_k(ranked_ids, relevant, k), {"k": k}),
            MetricValue("retrieval_ndcg", ndcg_at_k(ranked_ids, relevant, k), {"k": k}),
            MetricValue("retrieval_hit", hit_at_k(ranked_ids, relevant, k), {"k": k}),
        ])

    labels = live_relevance(docs[:k], case)
    if docs:
        live_p = sum(labels) / len(labels)
    else:
        live_p = 1.0 if (not case.relevant_ids and not case.relevant_patterns) else 0.0
    n_rel = sum(labels)
    out.append(MetricValue(
        "context_precision",
        live_p,
        {"relevant_hits": n_rel, "k": len(docs[:k])},
    ))

    if case.contaminant_patterns and docs:
        dirty = sum(1 for d in docs[:k] if _contains_any(d.text, case.contaminant_patterns))
        out.append(MetricValue(
            "contamination",
            dirty / len(docs[:k]),
            {"dirty": dirty},
        ))
        out.append(MetricValue(
            "contamination_free",
            1.0 - (dirty / len(docs[:k])),
            {},
        ))
    else:
        out.append(MetricValue("contamination_free", None, {}))

    if case.expect_empty_retrieval:
        empty = 1.0 if not docs else 0.0
        out.append(MetricValue("empty_when_expected", empty, {"n": len(docs)}))

    return out
