"""Small hand-labelled, non-identifying extraction evaluation set."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

CASES: List[Dict[str, Any]] = [
    {"message": "My exam is tomorrow and I am nervous.", "event_type": "exam", "evidence": "exam is tomorrow", "event_date": "2025-06-11"},
    {"message": "I need to call my sister next Monday about the move.", "event_type": "relationship", "evidence": "call my sister next Monday", "event_date": "2025-06-16"},
    {"message": "The project deadline is 2025-07-01.", "event_type": "deadline", "evidence": "project deadline is 2025-07-01", "event_date": "2025-07-01"},
    {"message": "I have been worried about money lately.", "event_type": "ongoing_concern", "evidence": "worried about money", "event_date": None},
]


def score_cases(extractor: Any) -> Dict[str, float]:
    """Score exact event type/evidence/date matches for an injected extractor."""
    type_hits = evidence_hits = date_hits = 0
    for case in CASES:
        results = extractor.extract(case["message"], datetime(2025, 6, 10, 9, 0))
        if not results:
            continue
        best = results[0]
        type_hits += int(best.event_type == case["event_type"])
        evidence_hits += int(case["evidence"].lower() in best.evidence.lower() or best.evidence.lower() in case["evidence"].lower())
        date_hits += int(best.event_date == case["event_date"])
    total = len(CASES)
    return {"extraction_accuracy": type_hits / total, "evidence_accuracy": evidence_hits / total, "date_resolution_accuracy": date_hits / total}


__all__ = ["CASES", "score_cases"]
