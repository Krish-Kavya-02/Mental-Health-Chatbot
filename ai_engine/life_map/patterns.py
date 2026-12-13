"""Conservative, local pattern discovery for life context and mood."""

from __future__ import annotations

from datetime import datetime, timezone
from math import atanh, isfinite, tanh
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
from scipy import stats

from .models import LifeEvent, PatternResult


def _timestamp(value: Any) -> datetime:
    text = str(value or "").replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _event_value(event: Mapping[str, Any]) -> Dict[str, str]:
    values: Dict[str, str] = {}
    event_type = str(event.get("event_type") or "unknown").strip().lower()
    values["event:" + event_type] = event_type
    for field in ("relationship", "concern"):
        value = str(event.get(field) or "").strip().lower()
        if value:
            values[f"{field}:{value}"] = event_type
    return values


def _active(event: Mapping[str, Any], when: datetime) -> bool:
    if str(event.get("status") or "active") == "deleted":
        return False
    observed = _timestamp(event.get("observed_at"))
    if observed > when:
        return False
    target = event.get("event_date") or event.get("deadline")
    if not target:
        return True
    due = _timestamp(str(target) + "T23:59:59+00:00")
    # An event is a context signal from observation through its date. An
    # undated event remains an ongoing concern, but a dated event does not get
    # treated as causal forever after it has happened.
    return when <= due


def _bh_correction(p_values: Sequence[float]) -> List[float]:
    if not p_values:
        return []
    order = np.argsort(np.asarray(p_values, dtype=float))
    adjusted = np.ones(len(p_values), dtype=float)
    running = 1.0
    m = len(p_values)
    for rank in range(m, 0, -1):
        index = int(order[rank - 1])
        running = min(running, float(p_values[index]) * m / rank)
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def _confidence_interval(r: float, n: int) -> Tuple[float, float]:
    if n <= 3 or abs(r) >= 1.0:
        return (-1.0 if r < 0 else 1.0, -1.0 if r < 0 else 1.0)
    z = atanh(max(-0.999999, min(0.999999, r)))
    spread = 1.96 / np.sqrt(n - 3)
    return tanh(z - spread), tanh(z + spread)


def discover_patterns(events: Sequence[Mapping[str, Any]], mood_samples: Sequence[Mapping[str, Any]], minimum_samples: int = 12, alpha: float = 0.05) -> List[PatternResult]:
    """Return guarded results, including explicit insufficient-data rows.

    Crisis and invalid samples are excluded before any hypothesis is tested.
    The Benjamini-Hochberg correction is applied across all tested features.
    Correlation is descriptive association, never a causal claim.
    """

    usable = []
    for sample in mood_samples:
        try:
            score = float(sample.get("score"))
        except (TypeError, ValueError):
            continue
        if not isfinite(score) or bool(sample.get("is_crisis")) or sample.get("valid", 1) is False or score <= -0.95:
            continue
        usable.append((sample, score, _timestamp(sample.get("created_at"))))
    feature_events: Dict[str, Tuple[str, List[int]]] = {}
    for index, event in enumerate(events):
        event_id = int(event.get("id") or event.get("event_id") or index + 1)
        for feature, event_type in _event_value(event).items():
            current = feature_events.setdefault(feature, (event_type, []))
            current[1].append(event_id)
    raw: List[PatternResult] = []
    p_values: List[float] = []
    for feature, (event_type, event_ids) in sorted(feature_events.items()):
        n = len(usable)
        if n < minimum_samples:
            raw.append(PatternResult(feature, event_type, None, None, None, None, None, n, 0, "insufficient_data", f"Need at least {minimum_samples} valid non-crisis mood samples; only {n} are available.", sorted(set(event_ids))))
            continue
        exposure = np.asarray([1.0 if any(_active(event, when) and feature in _event_value(event) for event in events if int(event.get("id") or event.get("event_id") or 0) in event_ids) else 0.0 for _sample, _score, when in usable], dtype=float)
        mood = np.asarray([score for _sample, score, _when in usable], dtype=float)
        n_exposed = int(exposure.sum())
        if n_exposed == 0 or n_exposed == n:
            raw.append(PatternResult(feature, event_type, None, None, None, None, None, n, n_exposed, "insufficient_data", "The context has no contrast with which to compare mood samples.", sorted(set(event_ids))))
            continue
        try:
            correlation, p_value = stats.pearsonr(exposure, mood)
            correlation, p_value = float(correlation), float(p_value)
        except Exception:
            raw.append(PatternResult(feature, event_type, None, None, None, None, None, n, n_exposed, "insufficient_data", "The sample variance was not sufficient for a stable estimate.", sorted(set(event_ids))))
            continue
        low, high = _confidence_interval(correlation, n)
        raw.append(PatternResult(feature, event_type, correlation, p_value, None, low, high, n, n_exposed, "candidate", "Uncorrected association awaiting multiple-testing correction.", sorted(set(event_ids))))
        p_values.append(p_value)
    q_values = iter(_bh_correction(p_values))
    for result in raw:
        if result.p_value is None:
            continue
        result.q_value = next(q_values)
        meaningful = result.q_value <= alpha and result.ci_low is not None and result.ci_high is not None and (result.ci_low > 0 or result.ci_high < 0)
        if meaningful:
            result.status = "discovered"
            result.explanation = "A statistically detectable association after Benjamini-Hochberg correction; this does not establish causality."
        else:
            result.status = "no_clear_pattern"
            result.explanation = "The observed association did not clear the corrected threshold or its uncertainty interval crossed zero."
    return raw


__all__ = ["discover_patterns"]
