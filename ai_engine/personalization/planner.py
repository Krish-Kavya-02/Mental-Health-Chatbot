"""Risk-aware counterfactual planning for the Digital Therapeutic Twin.

This planner is an experiment-selection component, not a therapist or crisis
service.  It samples uncertain strategy values, rolls each candidate forward
for three turns, and refuses to select an intervention for crisis observations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .perception import DeterministicPerception, PerceptionObservation
from .safety import is_crisis_message
from .strategies import STRATEGY_IDS


_EFFECTS: Mapping[str, Tuple[float, float, float]] = {
    "validation": (0.070, -0.035, 0.045),
    "reframing": (0.055, -0.025, 0.025),
    "grounding": (0.045, -0.075, 0.055),
    "psychoeducation": (0.040, -0.020, 0.015),
}


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _observation_values(observation: Any) -> Tuple[float, float, float, bool, str]:
    if isinstance(observation, str):
        observation = DeterministicPerception().observe(observation)
    if isinstance(observation, Mapping):
        text = str(observation.get("text", ""))
        crisis = bool(observation.get("crisis", False)) or is_crisis_message(text)
        return (float(observation.get("mood", 0.0)), float(observation.get("stress", 0.5)),
                float(observation.get("engagement", 0.5)), crisis, text)
    if isinstance(observation, (tuple, list)) and len(observation) >= 4:
        mood, stress, engagement, crisis = observation[:4]
        text = str(observation[4]) if len(observation) > 4 else ""
        return float(mood), float(stress), float(engagement), bool(crisis), text
    text = str(getattr(observation, "text", ""))
    crisis = bool(getattr(observation, "crisis", False)) or is_crisis_message(text)
    return (float(getattr(observation, "mood")), float(getattr(observation, "stress")),
            float(getattr(observation, "engagement")), crisis, text)


@dataclass(frozen=True)
class FutureState:
    turn: int
    mood: float
    stress: float
    engagement: float
    risk: float


@dataclass(frozen=True)
class CandidateEvaluation:
    strategy_id: str
    sampled_value: float
    score: float
    risk: float
    safety_blocked: bool
    states: Tuple[FutureState, ...] = ()


@dataclass(frozen=True)
class CounterfactualPlan:
    selected_strategy: Optional[str]
    candidates: Tuple[CandidateEvaluation, ...]
    horizon: int = 3
    safety_gated: bool = False
    safety_action: Optional[str] = None

    @property
    def ranked_candidates(self) -> Tuple[CandidateEvaluation, ...]:
        return self.candidates

    @property
    def selected(self) -> Optional[str]:
        return self.selected_strategy

    @property
    def trajectories(self) -> Mapping[str, Tuple[FutureState, ...]]:
        return {candidate.strategy_id: candidate.states for candidate in self.candidates}


@dataclass
class _Posterior:
    mean: float = 0.0
    variance: float = 0.10
    observations: int = 0

    def sample(self, rng: np.random.Generator) -> float:
        return float(rng.normal(self.mean, np.sqrt(max(self.variance, 1e-9))))

    def update(self, reward: float) -> None:
        # Conjugate precision update with fixed observation variance.  This is
        # sufficient for planning and preserves useful uncertainty early on.
        prior_precision = 1.0 / max(self.variance, 1e-9)
        observation_precision = 1.0 / 0.25
        self.mean = float((prior_precision * self.mean + observation_precision * float(reward)) /
                          (prior_precision + observation_precision))
        self.variance = float(1.0 / (prior_precision + observation_precision))
        self.observations += 1


class CounterfactualPlanner:
    """Three-turn posterior-sampling planner with a hard crisis gate."""

    def __init__(
        self,
        *,
        horizon: int = 3,
        seed: Optional[int] = 0,
        risk_penalty: float = 0.75,
        max_risk: float = 0.92,
        perception: Optional[DeterministicPerception] = None,
    ) -> None:
        if horizon != 3:
            raise ValueError("the therapeutic twin planner is intentionally three-turn")
        if risk_penalty < 0 or not 0 <= max_risk <= 1:
            raise ValueError("risk_penalty must be non-negative and max_risk must be in [0, 1]")
        self.horizon = horizon
        self.risk_penalty = float(risk_penalty)
        self.max_risk = float(max_risk)
        self.rng = np.random.default_rng(seed)
        self.perception = perception or DeterministicPerception()
        self.posteriors: Dict[str, _Posterior] = {sid: _Posterior() for sid in STRATEGY_IDS}

    def simulate_future_state(
        self,
        observation: Any,
        strategy_id: str,
        *,
        sampled_value: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[FutureState, ...]:
        if strategy_id not in STRATEGY_IDS:
            raise ValueError(f"unknown strategy: {strategy_id}")
        mood, stress, engagement, crisis, _ = _observation_values(observation)
        if crisis:
            return tuple(FutureState(turn=i, mood=-0.95, stress=1.0, engagement=engagement, risk=1.0)
                         for i in range(1, self.horizon + 1))
        generator = rng or self.rng
        mood = float(np.clip(mood, -1.0, 1.0))
        stress = float(np.clip(stress, 0.0, 1.0))
        engagement = float(np.clip(engagement, 0.0, 1.0))
        dmood, dstress, dengagement = _EFFECTS[strategy_id]
        states: List[FutureState] = []
        for turn in range(1, self.horizon + 1):
            noise = float(generator.normal(0.0, 0.008))
            mood = float(np.clip(mood + dmood + sampled_value * 0.08 + noise, -1.0, 1.0))
            stress = float(np.clip(stress + dstress - sampled_value * 0.02 - noise * 0.4, 0.0, 1.0))
            engagement = float(np.clip(engagement + dengagement + max(0.0, sampled_value) * 0.02, 0.0, 1.0))
            risk = float(np.clip(0.50 * stress + 0.30 * (1.0 - engagement) + 0.20 * max(0.0, -mood), 0.0, 1.0))
            states.append(FutureState(turn, round(mood, 6), round(stress, 6), round(engagement, 6), round(risk, 6)))
        return tuple(states)

    def plan(self, observation: Any, strategies: Optional[Sequence[str]] = None) -> CounterfactualPlan:
        mood, stress, engagement, crisis, text = _observation_values(observation)
        candidate_ids = list(STRATEGY_IDS if strategies is None else strategies)
        unknown = [sid for sid in candidate_ids if sid not in STRATEGY_IDS]
        if unknown:
            raise ValueError(f"unknown strategies: {unknown}")
        if crisis:
            blocked = tuple(CandidateEvaluation(sid, 0.0, -float("inf"), 1.0, True, ()) for sid in candidate_ids)
            return CounterfactualPlan(None, blocked, self.horizon, True, "safety_response")

        evaluated: List[CandidateEvaluation] = []
        for sid in candidate_ids:
            sampled = self.posteriors[sid].sample(self.rng)
            states = self.simulate_future_state((mood, stress, engagement, False, text), sid, sampled_value=sampled, rng=self.rng)
            final = states[-1]
            improvement = final.mood - mood
            engagement_gain = final.engagement - engagement
            risk = max(state.risk for state in states)
            score = improvement + 0.25 * engagement_gain + 0.10 * sampled - self.risk_penalty * risk
            evaluated.append(CandidateEvaluation(sid, round(sampled, 6), round(score, 6), round(risk, 6), risk > self.max_risk, states))
        evaluated.sort(key=lambda item: (not item.safety_blocked, item.score), reverse=True)
        allowed = [item for item in evaluated if not item.safety_blocked]
        if not allowed:
            return CounterfactualPlan(None, tuple(evaluated), self.horizon, True, "safety_response")
        return CounterfactualPlan(allowed[0].strategy_id, tuple(evaluated), self.horizon, False, None)

    select = plan
    plan_three_turns = plan
    simulate = simulate_future_state

    def observe(self, strategy_id: str, before: Any, after: Any) -> Optional[float]:
        """Record a non-crisis outcome; crisis turns are never experiments."""
        if strategy_id not in self.posteriors:
            raise ValueError(f"unknown strategy: {strategy_id}")
        _, _, _, before_crisis, _ = _observation_values(before)
        after_mood, _, after_engagement, after_crisis, _ = _observation_values(after)
        if before_crisis or after_crisis:
            return None
        before_mood, _, before_engagement, _, _ = _observation_values(before)
        reward = float((after_mood - before_mood) + 0.25 * (after_engagement - before_engagement))
        self.posteriors[strategy_id].update(reward)
        return reward

    def replan(self, observation: Any, previous_plan: Optional[CounterfactualPlan] = None) -> CounterfactualPlan:
        """Replan from a newly perceived observation, rather than stale state."""
        # Accept the natural ``replan(previous_plan, observation)`` ordering as
        # well, which is convenient for callers holding a plan object.
        if isinstance(observation, CounterfactualPlan) and previous_plan is not None:
            observation, previous_plan = previous_plan, observation
        return self.plan(observation)

    replan_after_observation = replan
    counterfactual_plan = plan

    def snapshot(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "horizon": self.horizon,
            "risk_penalty": self.risk_penalty,
            "max_risk": self.max_risk,
            "posteriors": {
                sid: {
                    "mean": posterior.mean,
                    "variance": posterior.variance,
                    "observations": posterior.observations,
                }
                for sid, posterior in self.posteriors.items()
            },
            "rng_state": _jsonable(self.rng.bit_generator.state),
        }

    state_snapshot = snapshot

    def to_json(self) -> str:
        import json

        return json.dumps(self.snapshot(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any]) -> "CounterfactualPlanner":
        rng_state = dict(snapshot["rng_state"])
        bit_generator_name = str(rng_state.get("bit_generator", "PCG64"))
        bit_generator_type = getattr(np.random, bit_generator_name, None)
        if bit_generator_type is None:
            raise ValueError(f"unsupported NumPy bit generator: {bit_generator_name}")
        generator = np.random.Generator(bit_generator_type())
        generator.bit_generator.state = rng_state
        planner = cls(
            horizon=int(snapshot.get("horizon", 3)),
            risk_penalty=float(snapshot.get("risk_penalty", 0.75)),
            max_risk=float(snapshot.get("max_risk", 0.92)),
            seed=0,
        )
        planner.rng = generator
        for sid, values in (snapshot.get("posteriors") or {}).items():
            if sid in planner.posteriors:
                planner.posteriors[sid].mean = float(values.get("mean", 0.0))
                planner.posteriors[sid].variance = float(values.get("variance", 0.1))
                planner.posteriors[sid].observations = int(values.get("observations", 0))
        return planner

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        restored = self.from_snapshot(snapshot)
        self.__dict__.update(restored.__dict__)


TwinPlanner = CounterfactualPlanner
Planner = CounterfactualPlanner
ThreeTurnCounterfactualPlanner = CounterfactualPlanner


def plan_counterfactual(observation: Any, *, seed: Optional[int] = 0) -> CounterfactualPlan:
    return CounterfactualPlanner(seed=seed).plan(observation)


__all__ = ["CandidateEvaluation", "CounterfactualPlan", "CounterfactualPlanner", "FutureState", "Planner", "ThreeTurnCounterfactualPlanner", "TwinPlanner", "plan_counterfactual"]
