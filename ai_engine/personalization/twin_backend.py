"""Safety-aware integration boundary for the Digital Therapeutic Twin.

The backend composes local perception, the numerical Twin core, and the
counterfactual planner.  It deliberately does not replace the existing RAG
or safety response path: callers still decide whether to use the returned
strategy instruction, and crisis observations always return a safety gate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from .perception import DeterministicPerception, PerceptionObservation
from .planner import CounterfactualPlan, CounterfactualPlanner
from .safety import SAFETY_REPLY, SAFETY_WHY, is_crisis_message
from .strategies import STRATEGY_IDS
from .twin_core import DigitalTherapeuticTwinCore


def observation_vector(observation: PerceptionObservation) -> np.ndarray:
    """Map bounded perception fields onto the core's default four dimensions."""

    return np.asarray(
        [
            float(observation.mood),
            float(observation.stress * 2.0 - 1.0),
            float(observation.stress),
            float(observation.engagement * 2.0 - 1.0),
        ],
        dtype=float,
    )


@dataclass(frozen=True)
class TwinTurnContext:
    """All Twin outputs needed by the UI and event logger for one turn."""

    perception: PerceptionObservation
    plan: Optional[CounterfactualPlan]
    preferred_strategy: Optional[str]
    state_mean: Sequence[float]
    state_uncertainty: Sequence[float]
    explanation: str
    safety_gated: bool = False
    safety_reply: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        plan = None
        if self.plan is not None:
            plan = {
                "selected_strategy": self.plan.selected_strategy,
                "horizon": self.plan.horizon,
                "safety_gated": self.plan.safety_gated,
                "safety_action": self.plan.safety_action,
                "candidates": [
                    {
                        "strategy_id": candidate.strategy_id,
                        "sampled_value": candidate.sampled_value,
                        "score": candidate.score,
                        "risk": candidate.risk,
                        "safety_blocked": candidate.safety_blocked,
                        "states": [state.__dict__ for state in candidate.states],
                    }
                    for candidate in self.plan.candidates
                ],
            }
        return {
            "perception": self.perception.as_dict(),
            "plan": plan,
            "preferred_strategy": self.preferred_strategy,
            "state_mean": [float(value) for value in self.state_mean],
            "state_uncertainty": [float(value) for value in self.state_uncertainty],
            "explanation": self.explanation,
            "safety_gated": self.safety_gated,
            "safety_reply": self.safety_reply,
            "extra": dict(self.extra),
        }


@dataclass(frozen=True)
class ResponseValidation:
    """Local response-quality signal; never overrides the safety governor."""

    strategy_id: Optional[str]
    fidelity_score: float
    fidelity_label: str
    is_crisis: bool
    acceptable: bool
    reasons: Sequence[str] = ()

    def as_dict(self) -> Dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "fidelity_score": float(self.fidelity_score),
            "fidelity_label": self.fidelity_label,
            "is_crisis": self.is_crisis,
            "acceptable": self.acceptable,
            "reasons": list(self.reasons),
        }


class TwinBackend:
    """Composable local Twin backend with explicit safety and replay hooks."""

    def __init__(
        self,
        *,
        perception: Optional[DeterministicPerception] = None,
        core: Optional[DigitalTherapeuticTwinCore] = None,
        planner: Optional[CounterfactualPlanner] = None,
        seed: int = 0,
    ) -> None:
        self.perception = perception or DeterministicPerception()
        self.core = core or DigitalTherapeuticTwinCore()
        self.planner = planner or CounterfactualPlanner(seed=seed, perception=self.perception)
        self.last_context: Optional[TwinTurnContext] = None
        self.last_validation: Optional[ResponseValidation] = None
        self._context_stats: Dict[str, Dict[str, Dict[str, float]]] = {}
        self._active_context_key: Optional[str] = None

    @staticmethod
    def _safe_life_context(life_context: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        """Keep only consented, evidence-backed context; never trust free text."""
        if not isinstance(life_context, Mapping) or not life_context.get("consented", True):
            return {"events": []}
        safe = []
        for item in list(life_context.get("events") or [])[:8]:
            if not isinstance(item, Mapping):
                continue
            try:
                confidence = float(item.get("confidence") or 0)
            except (TypeError, ValueError):
                confidence = 0.0
            if confidence < 0.6 or not item.get("event_type") or not item.get("evidence"):
                continue
            safe.append({key: str(item.get(key) or "")[:180] for key in ("event_type", "description", "event_date", "deadline", "relationship", "concern", "evidence")})
        return {"events": safe}

    def _context_key(self, context: Mapping[str, Any]) -> Optional[str]:
        types = sorted({str(item.get("event_type")) for item in context.get("events", []) if item.get("event_type")})
        return "|".join(types)[:120] if types else None

    def begin_turn(
        self,
        user_message: str,
        *,
        retrieval_hint: Optional[str] = None,
        life_context: Optional[Mapping[str, Any]] = None,
    ) -> TwinTurnContext:
        safe_life_context = self._safe_life_context(life_context)
        observation = self.perception.observe(user_message)
        self.core.predict()
        state_mean, covariance = self.core.update(observation_vector(observation))
        uncertainty = np.sqrt(np.maximum(np.diag(covariance), 0.0))

        if observation.crisis or is_crisis_message(user_message):
            self._active_context_key = None
            context = TwinTurnContext(
                perception=observation,
                plan=None,
                preferred_strategy=None,
                state_mean=state_mean,
                state_uncertainty=uncertainty,
                explanation=SAFETY_WHY,
                safety_gated=True,
                safety_reply=SAFETY_REPLY,
                extra={"reason": "safety_override", "life_context": {"events": []}},
            )
            self.last_context = context
            return context

        plan = self.planner.plan(observation)
        preferred = plan.selected_strategy
        context_key = self._context_key(safe_life_context)
        self._active_context_key = context_key
        if context_key and context_key in self._context_stats:
            eligible = [(strategy, values) for strategy, values in self._context_stats[context_key].items() if values.get("n", 0) >= 2]
            if eligible:
                preferred = max(eligible, key=lambda item: item[1].get("mean", 0.0))[0]
        if retrieval_hint in STRATEGY_IDS:
            preferred = retrieval_hint or preferred
        if preferred is None:
            explanation = "The Twin found no low-risk strategy; the default supportive path remains active."
        else:
            selected = next(
                (candidate for candidate in plan.candidates if candidate.strategy_id == preferred),
                None,
            )
            if selected is None:
                explanation = f"The Twin selected {preferred} from its three-turn forecast."
            else:
                explanation = (
                    f"The Twin selected {preferred}: forecast score {selected.score:+.2f}, "
                    f"maximum estimated risk {selected.risk:.2f}, over three turns."
                )
        context = TwinTurnContext(
            perception=observation,
            plan=plan,
            preferred_strategy=preferred,
            state_mean=state_mean,
            state_uncertainty=uncertainty,
            explanation=explanation,
            extra={"retrieval_hint": retrieval_hint, "life_context": safe_life_context, "context_key": context_key},
        )
        self.last_context = context
        return context

    def validate_response(
        self,
        response_text: str,
        strategy_id: Optional[str],
        *,
        crisis: bool = False,
    ) -> ResponseValidation:
        if strategy_id is not None and strategy_id not in STRATEGY_IDS:
            raise ValueError(f"unknown strategy: {strategy_id}")
        actual_crisis = bool(crisis or is_crisis_message(response_text))
        fidelity = self.perception.classify_strategy_fidelity(response_text, strategy_id)
        reasons = []
        if not response_text.strip():
            reasons.append("empty_response")
        if actual_crisis and strategy_id is not None:
            reasons.append("crisis_strategy_must_be_bypassed")
        acceptable = not reasons
        validation = ResponseValidation(
            strategy_id=strategy_id,
            fidelity_score=fidelity.score,
            fidelity_label=fidelity.label,
            is_crisis=actual_crisis,
            acceptable=acceptable,
            reasons=tuple(reasons),
        )
        self.last_validation = validation
        return validation

    def observe_outcome(
        self,
        strategy_id: Optional[str],
        before: Any,
        after: Any,
    ) -> Optional[float]:
        if strategy_id is None:
            return None
        reward = self.planner.observe(strategy_id, before, after)
        if reward is not None:
            self.core.record_reward(strategy_id, reward)
            if self._active_context_key and not bool((after or {}).get("crisis") if isinstance(after, Mapping) else False):
                by_strategy = self._context_stats.setdefault(self._active_context_key, {}).setdefault(strategy_id, {"n": 0.0, "mean": 0.0})
                n = float(by_strategy.get("n", 0.0))
                by_strategy["mean"] = (by_strategy.get("mean", 0.0) * n + float(reward)) / (n + 1.0)
                by_strategy["n"] = n + 1.0
        return reward

    def invalidate_life_context(self) -> None:
        """Drop context-conditioned learning when a source memory changes."""
        self._context_stats.clear()
        self._active_context_key = None

    def snapshot(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "core": self.core.snapshot(),
            "planner": self.planner.snapshot(),
            "last_context": self.last_context.as_dict() if self.last_context else None,
            "last_validation": self.last_validation.as_dict() if self.last_validation else None,
            "context_strategy_stats": self._context_stats,
        }

    def to_json(self) -> str:
        return json.dumps(self.snapshot(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any]) -> "TwinBackend":
        core = DigitalTherapeuticTwinCore.from_snapshot(snapshot["core"])
        planner_data = snapshot.get("planner") or {}
        backend = cls(
            core=core,
            planner=CounterfactualPlanner.from_snapshot(planner_data),
        )
        backend._context_stats = dict(snapshot.get("context_strategy_stats") or {})
        return backend


__all__ = [
    "ResponseValidation",
    "TwinBackend",
    "TwinTurnContext",
    "observation_vector",
]
