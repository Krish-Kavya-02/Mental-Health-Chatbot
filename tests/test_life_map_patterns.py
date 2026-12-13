from ai_engine.life_map.patterns import discover_patterns
from ai_engine.life_map.synthetic import evaluate_followup_correctness, evaluate_synthetic_patterns, evaluate_twin_baselines, generate_synthetic_users


def test_patterns_report_insufficient_data():
    user = generate_synthetic_users(users=1, samples=6, planted=True, seed=2)[0]
    results = discover_patterns(user["events"], user["mood_samples"], minimum_samples=12)
    assert results
    assert all(result.status == "insufficient_data" for result in results)


def test_synthetic_planted_pattern_is_detectable_and_controls_are_measured():
    metrics = evaluate_synthetic_patterns(seed=4, users=8)
    assert 0.0 <= metrics["pattern_precision"] <= 1.0
    assert metrics["false_discovery_count"] >= 0
    assert metrics["planted_detection_rate"] > 0.0


def test_crisis_samples_are_excluded():
    user = generate_synthetic_users(users=1, samples=20, planted=True, seed=1)[0]
    user["mood_samples"][0]["is_crisis"] = True
    results = discover_patterns(user["events"], user["mood_samples"], minimum_samples=12)
    assert all(result.n_samples == 19 for result in results)


def test_followup_and_twin_evaluation_surfaces_include_baselines():
    assert evaluate_followup_correctness()["followup_correctness"] == 1.0
    result = evaluate_twin_baselines(seed=1, users=3, turns=2)
    assert {"no_memory", "simple_retrieval", "twin_planner"}.issubset(result)
