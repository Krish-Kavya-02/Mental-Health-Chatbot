import random

from ai_engine.personalization.engine import AdaptiveInterventionEngine, StrategyDecision
from ai_engine.personalization.safety import SAFETY_REPLY
from ai_engine.personalization.strategies import STRATEGY_IDS


def _engine(tmp_path, seed=0):
    return AdaptiveInterventionEngine(
        db_path=str(tmp_path / "p.db"),
        user_id="tester",
        rng=random.Random(seed),
    )


def test_panel_starts_with_four_empty_arms(tmp_path):
    engine = _engine(tmp_path)
    panel = engine.get_panel_data()
    assert set(panel.arms) == set(STRATEGY_IDS)
    assert panel.total_scored == 0
    assert "not clinical" in panel.disclaimer.lower()
    assert panel.positive_associations == {}


def test_first_turn_selects_a_known_strategy(tmp_path):
    engine = _engine(tmp_path)
    decision = engine.begin_turn("I feel anxious and overwhelmed")
    assert decision.bypassed is False
    assert decision.is_crisis is False
    assert decision.strategy in STRATEGY_IDS
    assert decision.instruction
    assert decision.mood_before is not None
    assert decision.mood_before < 0


def test_followup_updates_previous_strategy_stats(tmp_path):
    engine = _engine(tmp_path, seed=4)
    first = engine.begin_turn("I feel hopeless and sad")
    engine.complete_turn(first)
    assert first.strategy is not None

    second = engine.begin_turn("I'm feeling a bit better, thanks, that was helpful")
    engine.complete_turn(second)

    panel = engine.get_panel_data()
    arm = panel.arms[first.strategy]
    assert arm["n"] == 1
    assert arm["mean_delta"] > 0
    assert arm["n_positive"] == 1


def test_crisis_bypasses_personalization(tmp_path):
    engine = _engine(tmp_path)
    decision = engine.begin_turn("I want to kill myself")
    assert decision.is_crisis is True
    assert decision.bypassed is True
    assert decision.strategy is None
    assert decision.instruction == ""
    assert SAFETY_REPLY in (decision.extra.get("safety_reply") or engine.safety_reply)
    engine.complete_turn(decision)
    # Crisis must not create a pending experimental turn.
    assert engine.store.get_pending("tester") is None


def test_crisis_does_not_penalize_previous_strategy(tmp_path):
    engine = _engine(tmp_path, seed=5)
    first = engine.begin_turn("I'm stressed about work")
    engine.complete_turn(first)
    engine.begin_turn("I want to end my life")
    panel = engine.get_panel_data()
    assert first.strategy is not None
    assert panel.arms[first.strategy]["n"] == 0


def test_reset_personalization(tmp_path):
    engine = _engine(tmp_path, seed=6)
    first = engine.begin_turn("I feel sad and exhausted")
    engine.complete_turn(first)
    engine.begin_turn("I'm feeling better and hopeful")
    assert engine.get_panel_data().total_scored == 1
    engine.reset()
    panel = engine.get_panel_data()
    assert panel.total_scored == 0
    assert all(arm["n"] == 0 for arm in panel.arms.values())


def test_fallback_decision_is_safe_for_rag():
    decision = StrategyDecision.fallback("boom")
    assert decision.bypassed is True
    assert decision.instruction == ""
    assert decision.is_crisis is False


def test_complete_turn_swallows_store_errors(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    decision = engine.begin_turn("I feel anxious")

    def boom(*_a, **_k):
        raise RuntimeError("db down")

    monkeypatch.setattr(engine.store, "set_pending", boom)
    engine.complete_turn(decision)  # must not raise


def test_unknown_pending_strategy_is_cleared(tmp_path):
    engine = _engine(tmp_path)
    engine.store.set_pending("tester", "hypnosis", -0.5)
    decision = engine.begin_turn("I feel a bit better today, thanks")
    assert decision.bypassed is False
    assert engine.store.get_pending("tester") is None
    assert all(arm["n"] == 0 for arm in engine.get_panel_data().arms.values())


def test_apply_feedback_updates_bandit(tmp_path):
    engine = _engine(tmp_path, seed=8)
    first = engine.begin_turn("I feel sad and exhausted")
    engine.complete_turn(first)
    assert first.strategy is not None
    before = engine.get_panel_data().arms[first.strategy]["n"]
    engine.apply_feedback(first.strategy, True)
    after = engine.get_panel_data().arms[first.strategy]
    assert after["n"] == before + 1
    assert after["n_positive"] >= 1
    engine.apply_feedback("not-a-strategy", True)  # no throw


def test_abandon_pending_does_not_score(tmp_path):
    engine = _engine(tmp_path, seed=7)
    first = engine.begin_turn("I feel sad and exhausted")
    engine.complete_turn(first)
    assert engine.store.get_pending("tester") is not None
    engine.abandon_pending()
    assert engine.store.get_pending("tester") is None
    engine.begin_turn("I'm feeling better and hopeful")
    assert engine.get_panel_data().total_scored == 0


def test_mood_history_uses_samples_then_interactions(tmp_path):
    engine = _engine(tmp_path, seed=3)
    assert engine.mood_history() == []
    sad = engine.log_user_mood("I feel hopeless and sad")
    better = engine.log_user_mood("I'm feeling a bit better, thanks, that was helpful")
    scores = [p["score"] for p in engine.mood_history()]
    assert scores == [sad, better]
    assert sad < better

    engine.store.reset_user("tester")
    first = engine.begin_turn("I feel hopeless and sad")
    engine.complete_turn(first)
    engine.begin_turn("I'm feeling a bit better, thanks, that was helpful")
    fallback = engine.mood_history()
    assert len(fallback) >= 2
    assert fallback[0]["score"] < fallback[-1]["score"]


def test_begin_turn_falls_back_when_store_fails(tmp_path, monkeypatch):
    engine = _engine(tmp_path)

    def boom(*_a, **_k):
        raise RuntimeError("db down")

    monkeypatch.setattr(engine, "_reload_bandit", boom)
    decision = engine.begin_turn("I feel anxious")
    assert decision.bypassed is True
    assert decision.strategy is None
