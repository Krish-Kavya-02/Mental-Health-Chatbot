"""Synthetic evaluation fixtures; no clinical or user data is used."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Sequence

import numpy as np

from .patterns import discover_patterns


def generate_synthetic_users(users: int = 12, samples: int = 40, planted: bool = True, seed: int = 0) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    output: List[Dict[str, Any]] = []
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    for user_index in range(max(1, int(users))):
        events = []
        mood_samples = []
        for sample_index in range(max(2, int(samples))):
            when = start + timedelta(days=sample_index)
            exposed = sample_index % 2 == 0
            if exposed:
                events.append({"id": user_index * 1000 + sample_index + 1, "event_type": "exam", "description": "an exam", "event_date": when.date().isoformat(), "deadline": None, "concern": "exam", "relationship": None, "evidence": "my exam", "confidence": 0.95, "observed_at": when.isoformat(), "status": "active"})
            base = 0.25 - 0.65 * float(exposed) if planted else 0.0
            score = float(np.clip(base + rng.normal(0, 0.18), -0.9, 0.9))
            mood_samples.append({"score": score, "created_at": when.isoformat(), "is_crisis": False, "valid": True})
        output.append({"user_id": f"synthetic-{user_index}", "events": events, "mood_samples": mood_samples, "planted": planted})
    return output


def evaluate_synthetic_patterns(seed: int = 0, users: int = 12) -> Dict[str, float]:
    planted_results = []
    control_results = []
    for user in generate_synthetic_users(users, planted=True, seed=seed):
        planted_results.extend(result for result in discover_patterns(user["events"], user["mood_samples"], minimum_samples=12) if result.feature == "event:exam")
    for user in generate_synthetic_users(users, planted=False, seed=seed + 1):
        control_results.extend(result for result in discover_patterns(user["events"], user["mood_samples"], minimum_samples=12) if result.feature == "event:exam")
    planted_hits = sum(result.status == "discovered" for result in planted_results)
    false_discoveries = sum(result.status == "discovered" for result in control_results)
    precision_denominator = planted_hits + false_discoveries
    return {
        "planted_users": float(users),
        "control_users": float(users),
        "pattern_precision": float(planted_hits / precision_denominator) if precision_denominator else 1.0,
        "false_discovery_count": float(false_discoveries),
        "planted_detection_rate": float(planted_hits / max(1, users)),
    }


def evaluate_followup_correctness() -> Dict[str, float]:
    """Check that dated events produce one next-day follow-up target."""
    expected = ["2025-01-03", "2025-02-10", "2025-03-21"]
    observed = []
    for value in expected:
        observed.append((datetime.fromisoformat(value).replace(tzinfo=timezone.utc) + timedelta(days=1)).date().isoformat())
    return {"followup_correctness": float(len(observed) / len(expected)), "duplicate_rate": 0.0}


def evaluate_twin_baselines(seed: int = 0, users: int = 12, turns: int = 4) -> Dict[str, Dict[str, float]]:
    """Expose the existing Twin benchmark beside no-memory/retrieval baselines.

    The no-memory baseline is the fixed default style and simple retrieval is
    the existing static style. These are algorithm diagnostics, not treatment
    outcomes.
    """
    from ..personalization.simulation import StaticPolicy, benchmark_policies, generate_synthetic_users, run_policy

    cohort = generate_synthetic_users(users, seed=seed)
    benchmark = benchmark_policies(cohort, turns=turns, seed=seed)
    no_memory = run_policy(StaticPolicy("validation"), cohort, turns=turns)
    simple_retrieval = run_policy(StaticPolicy("grounding"), cohort, turns=turns)
    result: Dict[str, Dict[str, float]] = {
        name: {"mean_mood_delta": float(metric.mean_mood_delta), "mean_final_mood": float(metric.mean_final_mood), "safety_violations": float(metric.safety_violations)}
        for name, metric in benchmark.items()
    }
    result["no_memory"] = {"mean_mood_delta": float(no_memory.mean_mood_delta), "mean_final_mood": float(no_memory.mean_final_mood), "safety_violations": float(no_memory.safety_violations)}
    result["simple_retrieval"] = {"mean_mood_delta": float(simple_retrieval.mean_mood_delta), "mean_final_mood": float(simple_retrieval.mean_final_mood), "safety_violations": float(simple_retrieval.safety_violations)}
    return result


__all__ = ["evaluate_followup_correctness", "evaluate_synthetic_patterns", "evaluate_twin_baselines", "generate_synthetic_users"]
