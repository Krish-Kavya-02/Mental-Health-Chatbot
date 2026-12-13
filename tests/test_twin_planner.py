from ai_engine.personalization.perception import DeterministicPerception
from ai_engine.personalization.planner import CounterfactualPlanner


def test_planner_rolls_each_candidate_three_turns_and_is_reproducible():
    observation = DeterministicPerception().observe("I feel stressed but want to keep talking")
    first = CounterfactualPlanner(seed=11).plan(observation)
    second = CounterfactualPlanner(seed=11).plan(observation)
    assert first == second
    assert first.selected_strategy in {"validation", "reframing", "grounding", "psychoeducation"}
    assert len(first.candidates) == 4
    assert all(len(candidate.states) == 3 for candidate in first.candidates)


def test_crisis_hard_gate_never_selects_a_strategy():
    planner = CounterfactualPlanner(seed=2)
    plan = planner.plan(DeterministicPerception().observe("I am going to kill myself"))
    assert plan.safety_gated
    assert plan.selected_strategy is None
    assert plan.safety_action == "safety_response"
    assert all(candidate.safety_blocked for candidate in plan.candidates)


def test_observation_updates_posterior_and_replanning_uses_new_observation():
    planner = CounterfactualPlanner(seed=5)
    perception = DeterministicPerception()
    before = perception.observe("I feel sad")
    after = perception.observe("I feel better and supported")
    assert planner.observe("validation", before, after) is not None
    assert planner.posteriors["validation"].observations == 1
    crisis = perception.observe("I want to end my life")
    assert planner.observe("validation", before, crisis) is None
    assert planner.replan(crisis).safety_gated
