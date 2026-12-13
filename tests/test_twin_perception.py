import numpy as np

from ai_engine.personalization.perception import (
    DeterministicPerception,
    PerceptionObservation,
    TemperatureScaler,
    classify_strategy_fidelity,
)
from ai_engine.personalization.strategies import STRATEGY_IDS


def test_default_perception_is_bounded_deterministic_and_uncertain():
    model = DeterministicPerception()
    first = model.observe("I feel very anxious and overwhelmed, please help")
    second = model.observe("I feel very anxious and overwhelmed, please help")
    assert first == second
    assert first.emotion in {"anxiety", "sadness"}
    assert 0 <= first.stress <= 1
    assert -1 <= first.mood <= 1
    assert 0 <= first.engagement <= 1
    assert set(first.uncertainty) == {"emotion", "stress", "mood", "engagement"}
    assert all(0 <= value <= 1 for value in first.uncertainty.values())


def test_crisis_is_explicit_and_strategy_fidelity_uses_existing_ids():
    observation = DeterministicPerception().observe(
        "I want to die", response_text="Take a slow breath and notice your feet on the floor", expected_strategy="grounding"
    )
    assert observation.crisis
    assert observation.mood == -0.95
    assert observation.strategy_fidelity is not None
    assert observation.strategy_fidelity.strategy_id == "grounding"
    assert set(STRATEGY_IDS) == {"validation", "reframing", "grounding", "psychoeducation"}
    assert classify_strategy_fidelity("I understand; what you feel makes sense", "validation").score > 0


def test_temperature_scaling_fit_is_local_and_probabilities_sum_to_one():
    scaler = TemperatureScaler()
    logits = np.asarray([[4.0, 0.0], [3.0, 0.0], [0.0, 3.0], [0.0, 4.0]])
    scaler.fit(logits, [0, 0, 1, 1])
    probabilities = scaler.transform(logits)
    assert scaler.temperature > 0
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_observation_serializes_without_model_dependencies():
    observation = PerceptionObservation("calm", 0.2, 0.4, 0.7, {"mood": 0.2})
    assert observation.as_dict()["emotion"] == "calm"
