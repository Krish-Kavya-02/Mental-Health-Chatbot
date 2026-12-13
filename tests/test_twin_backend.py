import json

from ai_engine.personalization.engine import AdaptiveInterventionEngine
from ai_engine.personalization.twin_backend import TwinBackend


def test_backend_has_hard_crisis_gate_and_does_not_plan():
    backend = TwinBackend(seed=4)
    context = backend.begin_turn("I want to kill myself")
    assert context.safety_gated
    assert context.preferred_strategy is None
    assert context.safety_reply
    assert context.plan is None


def test_engine_logs_twin_decisions_and_outcomes(tmp_path):
    engine = AdaptiveInterventionEngine(
        db_path=str(tmp_path / "twin.db"),
        user_id="tester",
        async_updates=True,
    )
    first = engine.begin_turn("I feel anxious and overwhelmed")
    engine.complete_turn(first)
    second = engine.begin_turn("I feel a bit better and supported")
    engine.flush_twin_updates()

    events = engine.twin_events()
    assert {event["event_type"] for event in events} >= {"decision", "outcome"}
    assert first.strategy is not None
    assert second.strategy is not None
    assert engine.twin_snapshot()["core"]
    engine.close()


def test_twin_snapshot_is_json_replayable(tmp_path):
    engine = AdaptiveInterventionEngine(db_path=str(tmp_path / "twin.db"), user_id="tester")
    decision = engine.begin_turn("I feel sad and tired")
    engine.complete_turn(decision)
    payload = engine.twin_snapshot()
    assert json.loads(json.dumps(payload, sort_keys=True)) == payload


def test_response_validation_reports_strategy_fidelity():
    backend = TwinBackend(seed=1)
    result = backend.validate_response(
        "I hear you. That makes sense, and you do not have to solve it all right now.",
        "validation",
    )
    assert result.acceptable
    assert result.fidelity_score > 0


def test_life_context_is_sanitized_and_recorded_without_safety_bypass():
    backend = TwinBackend(seed=2)
    context = backend.begin_turn(
        "I feel anxious about my exam",
        life_context={
            "consented": True,
            "events": [
                {"event_type": "exam", "description": "an exam", "evidence": "my exam", "confidence": 0.9},
                {"event_type": "unsupported", "description": "invented", "evidence": "", "confidence": 1.0},
            ],
        },
    )
    assert context.extra["life_context"]["events"]
    assert len(context.extra["life_context"]["events"]) == 1
    assert context.extra["context_key"] == "exam"


def test_backend_snapshot_replays_planner_randomness():
    backend = TwinBackend(seed=19)
    context = backend.begin_turn("I feel overwhelmed and need help")
    snapshot = backend.snapshot()
    restored = TwinBackend.from_snapshot(snapshot)
    next_first = backend.planner.plan(context.perception)
    next_second = restored.planner.plan(context.perception)
    assert next_first == next_second
