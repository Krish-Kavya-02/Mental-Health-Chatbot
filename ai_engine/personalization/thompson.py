"""Thompson Sampling (Beta-Bernoulli) over response strategies.

Each strategy is modeled as Beta(alpha, beta), the posterior of a Bernoulli
probability that the following user message shows an estimated mood improvement.

Sampling from the posterior naturally balances exploration and exploitation:
uncertain arms are tried more often; arms with better observed outcomes are
gradually favored.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

from .strategies import DEFAULT_STRATEGY, STRATEGY_IDS

# Prior: uniform. One imaginary success and one failure.
PRIOR_ALPHA = 1.0
PRIOR_BETA = 1.0

# Mood-delta threshold for a "positive" Bernoulli reward.
POSITIVE_DELTA_THRESHOLD = 0.05


@dataclass
class ArmState:
    strategy: str
    alpha: float = PRIOR_ALPHA
    beta: float = PRIOR_BETA
    n: int = 0
    n_positive: int = 0
    sum_delta: float = 0.0

    @property
    def mean_delta(self) -> float:
        if self.n <= 0:
            return 0.0
        return self.sum_delta / self.n

    @property
    def positive_rate(self) -> Optional[float]:
        if self.n <= 0:
            return None
        return self.n_positive / self.n

    @property
    def p_positive_mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def confidence(self) -> float:
        """0-1 score that grows with observations. Not a clinical confidence."""
        return self.n / (self.n + 6.0)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy,
            "alpha": float(self.alpha),
            "beta": float(self.beta),
            "n": int(self.n),
            "n_positive": int(self.n_positive),
            "sum_delta": float(self.sum_delta),
            "mean_delta": float(self.mean_delta),
            "p_positive_mean": float(self.p_positive_mean),
            "confidence": float(self.confidence),
        }


def reward_from_delta(delta: float, threshold: float = POSITIVE_DELTA_THRESHOLD) -> int:
    return 1 if float(delta) > threshold else 0


class ThompsonBandit:
    def __init__(
        self,
        strategies: Optional[Sequence[str]] = None,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.strategies = list(STRATEGY_IDS if strategies is None else strategies)
        self.rng = rng or random.Random()
        self.arms: Dict[str, ArmState] = {
            sid: ArmState(strategy=sid) for sid in self.strategies
        }

    def load(self, rows: Iterable[Mapping[str, object]]) -> None:
        self.arms = {sid: ArmState(strategy=sid) for sid in self.strategies}
        for row in rows:
            sid = str(row.get("strategy") or "")
            if sid not in self.arms:
                continue
            arm = self.arms[sid]
            arm.alpha = float(row.get("alpha") or PRIOR_ALPHA)
            arm.beta = float(row.get("beta") or PRIOR_BETA)
            arm.n = int(row.get("n") or 0)
            arm.n_positive = int(row.get("n_positive") or 0)
            arm.sum_delta = float(row.get("sum_delta") or 0.0)
            if arm.alpha < 1e-6:
                arm.alpha = PRIOR_ALPHA
            if arm.beta < 1e-6:
                arm.beta = PRIOR_BETA

    def select(self, prefer: Optional[str] = None) -> str:
        """Draw one sample per arm; return the argmax (ties broken by rng).

        ``prefer`` (from retrieved example style) adds a small bonus so the
        Twin can use dataset context without abandoning exploration.
        """
        best_sid = self.strategies[0] if self.strategies else DEFAULT_STRATEGY
        best_sample = -1.0
        order = list(self.strategies)
        self.rng.shuffle(order)
        for sid in order:
            arm = self.arms[sid]
            sample = self.rng.betavariate(arm.alpha, arm.beta)
            if prefer and sid == prefer:
                sample = min(1.0, sample + 0.08)
            if sample > best_sample:
                best_sample = sample
                best_sid = sid
        return best_sid

    def update(self, strategy: str, delta: float) -> ArmState:
        if strategy not in self.arms:
            raise KeyError(f"Unknown strategy: {strategy}")
        arm = self.arms[strategy]
        reward = reward_from_delta(delta)
        if reward:
            arm.alpha += 1.0
        else:
            arm.beta += 1.0
        arm.n += 1
        arm.n_positive += reward
        arm.sum_delta += float(delta)
        return arm

    def snapshot(self) -> Dict[str, ArmState]:
        return dict(self.arms)
