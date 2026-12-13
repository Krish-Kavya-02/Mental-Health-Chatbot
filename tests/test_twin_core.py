import json

import numpy as np

from ai_engine.personalization.strategies import STRATEGY_IDS
from ai_engine.personalization.twin_core import (
    AugmentedKalmanFilter,
    DigitalTherapeuticTwinCore,
    LatentStateSpaceModel,
    UncertaintyAwareStrategyLearner,
)


def test_filter_covariance_is_symmetric_and_psd_after_predict_update():
    model = LatentStateSpaceModel()
    estimator = AugmentedKalmanFilter(model)

    estimator.predict()
    estimator.update(np.ones(model.observation_dim))
    covariance = estimator.posterior_covariance

    assert np.allclose(covariance, covariance.T, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(covariance)) >= -1e-12


def test_filter_estimates_and_uncertainty_bounds_respect_state_bounds():
    model = LatentStateSpaceModel()
    estimator = AugmentedKalmanFilter(
        model,
        initial_mean=np.full(model.state_dim, 10.0),
        initial_covariance=np.eye(model.state_dim),
    )

    for _ in range(4):
        estimator.predict()
        estimator.update(np.full(model.observation_dim, -10.0))

    lower, upper = estimator.uncertainty_bounds
    assert np.all(estimator.posterior_mean >= model.lower_bounds)
    assert np.all(estimator.posterior_mean <= model.upper_bounds)
    assert np.all(lower >= model.lower_bounds)
    assert np.all(upper <= model.upper_bounds)


def test_observations_shrink_filter_uncertainty():
    model = LatentStateSpaceModel(
        process_covariance=np.eye(4) * 1e-6,
        observation_covariance=np.eye(4) * 0.01,
    )
    estimator = AugmentedKalmanFilter(model, initial_covariance=np.eye(4) * 0.8)
    estimator.predict()
    before = np.trace(estimator.posterior_covariance)
    estimator.update(np.zeros(model.observation_dim))
    after = np.trace(estimator.posterior_covariance)

    assert after < before


def test_strategy_posterior_updates_and_uncertainty_decreases():
    learner = UncertaintyAwareStrategyLearner(seed=7)
    prior = learner.posterior("grounding")
    prior_variance = prior.variance

    learner.update("grounding", 0.8)
    posterior = learner.posterior("grounding")

    assert posterior.observations == 1
    assert posterior.reward_sum == 0.8
    assert posterior.mean > 0.0
    assert posterior.variance < prior_variance
    assert set(learner.posteriors) == set(STRATEGY_IDS)


def test_rng_and_state_snapshots_replay_deterministically():
    learner = UncertaintyAwareStrategyLearner(seed=11)
    learner.update("validation", 0.5)
    snapshot = learner.snapshot()
    restored = UncertaintyAwareStrategyLearner.from_snapshot(snapshot)

    assert json.dumps(snapshot, sort_keys=True, separators=(",", ":")) == restored.to_json()
    assert [learner.sample_strategy() for _ in range(5)] == [
        restored.sample_strategy() for _ in range(5)
    ]

    core = DigitalTherapeuticTwinCore()
    core_snapshot = core.to_json()
    assert DigitalTherapeuticTwinCore.from_snapshot(json.loads(core_snapshot)).to_json() == core_snapshot
