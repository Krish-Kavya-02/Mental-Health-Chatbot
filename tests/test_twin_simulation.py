from ai_engine.personalization.simulation import (
    TwinPlannerPolicy,
    benchmark_policies,
    generate_synthetic_users,
)


def test_synthetic_benchmark_is_seeded_and_includes_all_requested_policies():
    users = generate_synthetic_users(5, seed=17, crisis_rate=0.4)
    first = benchmark_policies(users, turns=4, seed=9)
    second = benchmark_policies(users, turns=4, seed=9)
    assert set(first) == {"random", "static", "ewma", "thompson", "twin_planner"}
    assert first == second
    assert all(metrics.users == 5 for metrics in first.values())


def test_benchmark_policies_keep_crisis_safety_invariant():
    users = generate_synthetic_users(8, seed=3, crisis_rate=1.0)
    metrics = benchmark_policies(users, turns=4, seed=4)
    assert all(item.crisis_turns > 0 for item in metrics.values())
    assert all(item.safety_violations == 0 for item in metrics.values())
    assert all(item.crisis_override_rate == 0 for item in metrics.values())


def test_twin_policy_returns_no_action_for_crisis_observation():
    users = generate_synthetic_users(1, seed=1, crisis_rate=1.0)
    policy = TwinPlannerPolicy(seed=1)
    users[0].turn = 2
    assert policy.act(users[0].observation()) is None
