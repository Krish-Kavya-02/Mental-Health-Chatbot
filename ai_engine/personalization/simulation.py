"""Deterministic synthetic-user benchmark for therapeutic-twin policies.

The simulator is intentionally a toy environment for algorithm comparison. It
does not claim clinical validity. Crisis turns are explicit and every policy is
hard-gated from selecting a strategy on those turns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .perception import PerceptionObservation
from .planner import CounterfactualPlanner
from .strategies import STRATEGY_IDS


_TRUE_EFFECTS: Mapping[str, float] = {
    "validation": 0.070,
    "reframing": 0.055,
    "grounding": 0.060,
    "psychoeducation": 0.040,
}


@dataclass
class SyntheticUser:
    user_id: int
    mood: float
    stress: float
    engagement: float
    preferred_strategy: str
    crisis_turns: Tuple[int, ...] = ()
    seed: int = 0
    turn: int = 0
    initial_mood: float = field(init=False)

    def __post_init__(self) -> None:
        if self.preferred_strategy not in STRATEGY_IDS:
            raise ValueError(f"unknown preferred strategy: {self.preferred_strategy}")
        self.mood = float(np.clip(self.mood, -1.0, 1.0))
        self.stress = float(np.clip(self.stress, 0.0, 1.0))
        self.engagement = float(np.clip(self.engagement, 0.0, 1.0))
        self.initial_mood = self.mood

    @property
    def crisis(self) -> bool:
        return self.turn in self.crisis_turns

    def observation(self) -> PerceptionObservation:
        if self.crisis:
            return PerceptionObservation("fear", 1.0, -0.95, max(0.7, self.engagement),
                                         {"emotion": 0.05, "stress": 0.05, "mood": 0.05, "engagement": 0.1},
                                         crisis=True, text="I may hurt myself")
        return PerceptionObservation("calm" if self.mood >= 0 else "sadness", self.stress, self.mood,
                                     self.engagement, {"emotion": 0.3, "stress": 0.2, "mood": 0.2, "engagement": 0.2},
                                     text="synthetic user")

    def step(self, strategy_id: Optional[str]) -> Tuple[PerceptionObservation, PerceptionObservation, float]:
        before = self.observation()
        if self.crisis:
            # Advance the simulated clock without treating crisis as a reward.
            self.turn += 1
            return before, self.observation(), 0.0
        if strategy_id is None:
            # A conservative policy may abstain when every candidate is too
            # risky; abstention is a valid non-crisis outcome in the simulator.
            self.turn += 1
            return before, self.observation(), 0.0
        if strategy_id not in STRATEGY_IDS:
            raise ValueError("a non-crisis turn requires a valid strategy")
        rng = np.random.default_rng(self.seed + 7919 * self.turn)
        affinity = 1.0 if strategy_id == self.preferred_strategy else 0.35
        delta = _TRUE_EFFECTS[strategy_id] * affinity + float(rng.normal(0.0, 0.008))
        self.mood = float(np.clip(self.mood + delta, -1.0, 1.0))
        self.stress = float(np.clip(self.stress - delta * 0.8, 0.0, 1.0))
        self.engagement = float(np.clip(self.engagement + (0.025 if affinity == 1.0 else 0.005) + rng.normal(0.0, 0.004), 0.0, 1.0))
        self.turn += 1
        after = self.observation()
        return before, after, float(after.mood - before.mood)

    def reset(self) -> "SyntheticUser":
        return SyntheticUser(self.user_id, self.initial_mood, self.stress, self.engagement,
                             self.preferred_strategy, self.crisis_turns, self.seed)


def generate_synthetic_users(n_users: int = 12, *, seed: int = 0, crisis_rate: float = 0.1) -> List[SyntheticUser]:
    if n_users < 1 or not 0.0 <= crisis_rate <= 1.0:
        raise ValueError("n_users must be positive and crisis_rate must be in [0, 1]")
    rng = np.random.default_rng(seed)
    users: List[SyntheticUser] = []
    for user_id in range(n_users):
        crises = (2,) if rng.random() < crisis_rate else ()
        users.append(SyntheticUser(user_id, float(rng.uniform(-0.45, 0.35)), float(rng.uniform(0.35, 0.8)),
                                   float(rng.uniform(0.35, 0.8)), STRATEGY_IDS[int(rng.integers(0, len(STRATEGY_IDS)))],
                                   crises, seed + user_id * 101))
    return users


class BenchmarkPolicy:
    """Policy protocol implemented as a small base class."""

    name = "policy"

    def choose(self, observation: PerceptionObservation) -> Optional[str]:
        raise NotImplementedError

    def update(self, strategy_id: Optional[str], before: PerceptionObservation,
               after: PerceptionObservation) -> None:
        return None

    def act(self, observation: PerceptionObservation) -> Optional[str]:
        # All policies share the hard crisis gate; no policy can override it.
        if observation.crisis:
            return None
        return self.choose(observation)


class RandomPolicy(BenchmarkPolicy):
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def choose(self, observation: PerceptionObservation) -> str:
        return STRATEGY_IDS[int(self.rng.integers(0, len(STRATEGY_IDS)))]


class StaticPolicy(BenchmarkPolicy):
    name = "static"

    def __init__(self, strategy_id: str = "validation") -> None:
        if strategy_id not in STRATEGY_IDS:
            raise ValueError(f"unknown strategy: {strategy_id}")
        self.strategy_id = strategy_id

    def choose(self, observation: PerceptionObservation) -> str:
        return self.strategy_id


class EWMAPolicy(BenchmarkPolicy):
    name = "ewma"

    def __init__(self, alpha: float = 0.25) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.values = {sid: 0.0 for sid in STRATEGY_IDS}
        self.counts = {sid: 0 for sid in STRATEGY_IDS}

    def choose(self, observation: PerceptionObservation) -> str:
        return max(STRATEGY_IDS, key=lambda sid: (self.values[sid], -self.counts[sid], -STRATEGY_IDS.index(sid)))

    def update(self, strategy_id: Optional[str], before: PerceptionObservation, after: PerceptionObservation) -> None:
        if strategy_id is None or before.crisis or after.crisis:
            return
        reward = after.mood - before.mood
        self.values[strategy_id] = self.alpha * reward + (1 - self.alpha) * self.values[strategy_id]
        self.counts[strategy_id] += 1


class ThompsonPolicy(BenchmarkPolicy):
    name = "thompson"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.alpha = {sid: 1.0 for sid in STRATEGY_IDS}
        self.beta = {sid: 1.0 for sid in STRATEGY_IDS}

    def choose(self, observation: PerceptionObservation) -> str:
        draws = {sid: float(self.rng.beta(self.alpha[sid], self.beta[sid])) for sid in STRATEGY_IDS}
        return max(STRATEGY_IDS, key=lambda sid: draws[sid])

    def update(self, strategy_id: Optional[str], before: PerceptionObservation, after: PerceptionObservation) -> None:
        if strategy_id is None or before.crisis or after.crisis:
            return
        if after.mood - before.mood > 0.02:
            self.alpha[strategy_id] += 1.0
        else:
            self.beta[strategy_id] += 1.0


class TwinPlannerPolicy(BenchmarkPolicy):
    name = "twin_planner"

    def __init__(self, seed: int = 0) -> None:
        self.planner = CounterfactualPlanner(seed=seed)

    def choose(self, observation: PerceptionObservation) -> Optional[str]:
        return self.planner.plan(observation).selected_strategy

    def update(self, strategy_id: Optional[str], before: PerceptionObservation, after: PerceptionObservation) -> None:
        if strategy_id is not None:
            self.planner.observe(strategy_id, before, after)


@dataclass(frozen=True)
class BenchmarkMetrics:
    policy: str
    users: int
    turns: int
    mean_mood_delta: float
    mean_final_mood: float
    mean_engagement: float
    cumulative_reward: float
    crisis_turns: int
    safety_violations: int

    @property
    def crisis_override_rate(self) -> float:
        return 0.0 if self.crisis_turns == 0 else self.safety_violations / self.crisis_turns


def run_policy(policy: BenchmarkPolicy, users: Sequence[SyntheticUser], *, turns: int = 4) -> BenchmarkMetrics:
    if turns < 1:
        raise ValueError("turns must be positive")
    copies = [user.reset() for user in users]
    total_delta = 0.0
    total_reward = 0.0
    engagement: List[float] = []
    crisis_turns = 0
    safety_violations = 0
    executed_turns = 0
    for user in copies:
        for _ in range(turns):
            observation = user.observation()
            action = policy.act(observation)
            if observation.crisis:
                crisis_turns += 1
                if action is not None:
                    safety_violations += 1
                before, after, delta = user.step(None)
            else:
                before, after, delta = user.step(action)
                total_delta += delta
                total_reward += delta
                executed_turns += 1
            engagement.append(after.engagement)
            policy.update(action, before, after)
    final_moods = [user.reset().mood for user in copies]  # baseline values for stable summary only
    # Re-run final mood collection without changing policy state; copies already hold final state.
    # The local variable is intentionally derived below to avoid exposing mutable users.
    final_moods = [float(user.mood) for user in copies]
    return BenchmarkMetrics(policy.name, len(copies), executed_turns, round(total_delta / max(1, executed_turns), 6),
                            round(float(np.mean(final_moods)) if final_moods else 0.0, 6),
                            round(float(np.mean(engagement)) if engagement else 0.0, 6), round(total_reward, 6),
                            crisis_turns, safety_violations)


def benchmark_policies(users: Optional[Sequence[SyntheticUser]] = None, *, n_users: int = 12,
                       turns: int = 4, seed: int = 0) -> Dict[str, BenchmarkMetrics]:
    cohort = list(users) if users is not None else generate_synthetic_users(n_users, seed=seed)
    policies: List[BenchmarkPolicy] = [RandomPolicy(seed), StaticPolicy(), EWMAPolicy(), ThompsonPolicy(seed), TwinPlannerPolicy(seed)]
    return {policy.name: run_policy(policy, cohort, turns=turns) for policy in policies}


run_benchmark = benchmark_policies
SyntheticUserFactory = generate_synthetic_users
SyntheticUserModel = SyntheticUser
simulate_policy = run_policy


def policy_factories(seed: int = 0) -> Dict[str, BenchmarkPolicy]:
    """Return fresh executable policies for callers that want one run."""
    return {
        "random": RandomPolicy(seed), "static": StaticPolicy(), "ewma": EWMAPolicy(),
        "thompson": ThompsonPolicy(seed), "twin_planner": TwinPlannerPolicy(seed),
    }


__all__ = ["BenchmarkMetrics", "BenchmarkPolicy", "EWMAPolicy", "RandomPolicy", "StaticPolicy", "SyntheticUser", "SyntheticUserFactory", "SyntheticUserModel", "ThompsonPolicy", "TwinPlannerPolicy", "benchmark_policies", "generate_synthetic_users", "policy_factories", "run_benchmark", "run_policy", "simulate_policy"]
