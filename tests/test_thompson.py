import pytest
import random

from ai_engine.personalization.strategies import STRATEGY_IDS
from ai_engine.personalization.thompson import (
    PRIOR_ALPHA,
    PRIOR_BETA,
    ThompsonBandit,
    reward_from_delta,
)


def test_reward_threshold():
    assert reward_from_delta(0.2) == 1
    assert reward_from_delta(0.05) == 0
    assert reward_from_delta(-0.3) == 0
    assert reward_from_delta(0.051) == 1


def test_uniform_prior_explores_all_arms():
    rng = random.Random(0)
    bandit = ThompsonBandit(rng=rng)
    counts = {sid: 0 for sid in STRATEGY_IDS}
    for _ in range(200):
        counts[bandit.select()] += 1
    # With a flat prior, every strategy should be tried.
    assert min(counts.values()) >= 10
    assert set(counts) == set(STRATEGY_IDS)


def test_exploitation_favors_rewarded_arm():
    rng = random.Random(1)
    bandit = ThompsonBandit(rng=rng)
    # Simulate strong evidence that grounding helps and others don't.
    for _ in range(40):
        bandit.update("grounding", 0.4)
        bandit.update("validation", -0.2)
        bandit.update("reframing", -0.2)
        bandit.update("psychoeducation", -0.2)

    picks = [bandit.select() for _ in range(80)]
    grounding_share = picks.count("grounding") / len(picks)
    assert grounding_share >= 0.6


def test_update_changes_posterior():
    bandit = ThompsonBandit(rng=random.Random(2))
    arm = bandit.update("validation", 0.3)
    assert arm.n == 1
    assert arm.n_positive == 1
    assert arm.alpha == PRIOR_ALPHA + 1
    assert arm.beta == PRIOR_BETA
    arm = bandit.update("validation", -0.2)
    assert arm.n == 2
    assert arm.n_positive == 1
    assert arm.beta == PRIOR_BETA + 1


def test_unknown_arm_update_raises():
    bandit = ThompsonBandit(rng=random.Random(4))
    with pytest.raises(KeyError):
        bandit.update("hypnosis", 0.2)


def test_select_with_no_strategies_uses_default():
    bandit = ThompsonBandit(strategies=[], rng=random.Random(5))
    assert bandit.select() == "validation"


def test_load_restores_state():
    bandit = ThompsonBandit(rng=random.Random(3))
    bandit.load(
        [
            {
                "strategy": "reframing",
                "alpha": 8,
                "beta": 2,
                "n": 8,
                "n_positive": 7,
                "sum_delta": 1.4,
            }
        ]
    )
    arm = bandit.arms["reframing"]
    assert arm.alpha == 8
    assert arm.n == 8
    assert round(arm.mean_delta, 3) == 0.175
