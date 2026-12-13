"""Typed records used by the Life Map feature."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class LifeEvent:
    event_type: str
    description: str
    evidence: str
    confidence: float
    event_date: Optional[str] = None
    deadline: Optional[str] = None
    relationship: Optional[str] = None
    concern: Optional[str] = None
    source_message_id: Optional[int] = None
    observed_at: Optional[str] = None
    event_id: Optional[int] = None
    status: str = "active"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PatternResult:
    feature: str
    event_type: str
    correlation: Optional[float]
    p_value: Optional[float]
    q_value: Optional[float]
    ci_low: Optional[float]
    ci_high: Optional[float]
    n_samples: int
    n_exposed: int
    status: str
    explanation: str
    source_event_ids: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
