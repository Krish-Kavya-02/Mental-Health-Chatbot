from ai_engine.personalization.store import PersonalizationStore
from ai_engine.personalization.strategies import STRATEGY_IDS
from ai_engine.personalization.thompson import PRIOR_ALPHA


def test_stats_are_isolated_per_user(tmp_path):
    store = PersonalizationStore(str(tmp_path / "p.db"))
    store.ensure_user("a")
    store.ensure_user("b")
    store.save_arm("a", "validation", 5, 2, 5, 4, 1.2)

    stats_a = {row["strategy"]: row for row in store.load_stats("a")}
    stats_b = {row["strategy"]: row for row in store.load_stats("b")}
    assert stats_a["validation"]["n"] == 5
    assert stats_b["validation"]["n"] == 0
    assert stats_b["validation"]["alpha"] == PRIOR_ALPHA
    assert set(stats_a) >= set(STRATEGY_IDS)


def test_pending_roundtrip_and_clear(tmp_path):
    store = PersonalizationStore(str(tmp_path / "p.db"))
    store.set_pending("local", "grounding", -0.4)
    pending = store.get_pending("local")
    assert pending is not None
    assert pending["strategy"] == "grounding"
    assert pending["mood_before"] == -0.4
    store.clear_pending("local")
    assert store.get_pending("local") is None


def test_reset_clears_history_but_keeps_priors(tmp_path):
    store = PersonalizationStore(str(tmp_path / "p.db"))
    store.ensure_user("local")
    store.save_arm("local", "reframing", 9, 1, 8, 8, 2.0)
    store.set_pending("local", "reframing", 0.1)
    store.record_interaction("local", "reframing", 0.1, 0.4, 0.3, 1, False)
    store.reset_user("local")
    stats = {row["strategy"]: row for row in store.load_stats("local")}
    assert stats["reframing"]["n"] == 0
    assert stats["reframing"]["alpha"] == PRIOR_ALPHA
    assert store.get_pending("local") is None
    assert store.interaction_count("local") == 0


def test_save_arm_upserts_without_ensure_user(tmp_path):
    store = PersonalizationStore(str(tmp_path / "p.db"))
    store.save_arm("fresh", "grounding", 3, 1, 2, 2, 0.4)
    stats = {row["strategy"]: row for row in store.load_stats("fresh")}
    assert stats["grounding"]["n"] == 2
    assert stats["grounding"]["alpha"] == 3
    assert stats["validation"]["n"] == 0


def test_crisis_interactions_excluded_from_scored_count(tmp_path):
    store = PersonalizationStore(str(tmp_path / "p.db"))
    store.record_interaction("local", "safety", -0.8, None, None, None, True)
    store.record_interaction("local", "validation", -0.2, 0.1, 0.3, 1, False)
    assert store.interaction_count("local") == 1
    assert store.interaction_count("local", include_crisis=True) == 2


def test_mood_samples_roundtrip_and_reset(tmp_path):
    store = PersonalizationStore(str(tmp_path / "p.db"))
    store.record_mood_sample("local", -0.4, "I feel sad today", "validation")
    store.record_mood_sample("local", 0.2, "a bit better", "validation")
    rows = store.load_mood_samples("local")
    assert [round(r["score"], 2) for r in rows] == [-0.4, 0.2]
    assert rows[0]["snippet"].startswith("I feel sad")
    store.reset_user("local")
    assert store.load_mood_samples("local") == []
    assert store.load_interactions("local") == []
