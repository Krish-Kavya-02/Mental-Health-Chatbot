from ai_engine.personalization.twin_ui import (
    _mood_y,
    _sparkline,
    collect_mood_scores,
    explainer_card_html,
    journey_card_html,
    latest_mood,
    mood_card_html,
    mood_headline,
    mood_label,
    mood_name,
    mood_trend,
    quote_card_html,
    _reset_personalization_view_state,
    twin_inspector_html,
    working_card_html,
)


def test_mood_label_buckets():
    assert mood_label(None) == "No signal yet"
    assert mood_label(-0.5) == "Heavy"
    assert mood_label(-0.95) == "Very heavy"
    assert mood_label(0.0) == "Steady"
    assert mood_label(0.4) == "Lighter"


def test_latest_mood_includes_crisis():
    explanations = [
        {"mood_before": -0.2, "is_crisis": False},
        {"mood_before": -0.9, "is_crisis": True},
    ]
    assert latest_mood(explanations) == -0.9


def test_latest_mood_prefers_mood_log():
    assert latest_mood([], mood_log=[0.1, 0.4]) == 0.4
    assert latest_mood(
        [{"mood_before": -0.5}],
        mood_log=[{"score": 0.2}],
    ) == 0.2


def test_mood_trend_needs_two_points():
    assert "couple" in mood_trend([{"mood_before": 0.1}])
    text = mood_trend([
        {"mood_before": -0.4, "is_crisis": False},
        {"mood_before": 0.1, "is_crisis": False},
    ])
    assert "ticked up" in text


def test_mood_headline_calmer():
    assert mood_name(0.4) == "Calmer"
    assert "Calmer" in mood_headline(0.4)
    assert mood_name(-0.95) == "Very heavy"
    assert mood_name(0.0) == "Steady"


def test_mood_card_suicide_is_not_steady():
    markup = mood_card_html([-0.1, -0.95])
    assert "Very heavy" in markup
    assert "not a steady mood" in markup
    assert "mm-mood-face heavy" in markup
    svg = _sparkline([-0.1, -0.95])
    assert "#f87171" in svg


def test_working_card_html_lists_strategies():
    markup = working_card_html(
        {
            "grounding": {"n": 4, "p_positive_mean": 0.75},
            "validation": {"n": 3, "p_positive_mean": 0.67},
        },
        scored=7,
    )
    assert "Grounding" in markup
    assert "Validation" in markup
    assert "75%" in markup
    assert "What's Working For You?" in markup
    assert "View Details" in markup


def test_mood_card_html_shows_delta():
    markup = mood_card_html([0.1, 0.4])
    assert "Calmer" in markup
    assert "+0.30" in markup
    assert "Today" in markup
    assert "score +0.40" in markup


def test_mood_card_html_has_no_fake_sparkline():
    markup = mood_card_html([])
    assert "Still settling in" in markup
    assert "0.05,0.18" not in markup
    assert "No mood points yet" in markup
    assert _sparkline([]) != ""
    assert "0.18,0.02" not in _sparkline([-0.4, 0.2])


def test_mood_chart_uses_fixed_scale():
    assert abs(_mood_y(-1.0, 72, 10, 10) - 62.0) < 0.01
    assert abs(_mood_y(1.0, 72, 10, 10) - 10.0) < 0.01
    assert abs(_mood_y(0.0, 72, 10, 10) - 36.0) < 0.01
    svg = _sparkline([-1.0, 1.0], chart_id="t")
    assert "aria-label" in svg
    assert "-1.00 to +1.00" in svg


def test_working_card_detailed_explains_backend():
    markup = working_card_html(
        {"validation": {"n": 1, "p_positive_mean": 1 / 3, "mean_delta": -0.1}},
        scored=1,
        detailed=True,
        show_link=False,
    )
    assert "View Details" not in markup
    assert "No data yet" in markup
    assert "1 scored follow-up" in markup
    assert "mean mood change" in markup
    assert explainer_card_html().find("How this is measured") > 0


def test_twin_inspector_shows_uncertainty_forecast_and_fidelity():
    markup = twin_inspector_html(
        {
            "state_names": ["valence", "stress"],
            "state_mean": [0.1, 0.4],
            "uncertainty": [0.2, 0.1],
            "last_context": {
                "preferred_strategy": "grounding",
                "explanation": "Grounding had the best forecast.",
                "plan": {
                    "selected_strategy": "grounding",
                    "candidates": [
                        {"strategy_id": "grounding", "score": 0.2, "risk": 0.3}
                    ],
                },
            },
            "last_validation": {"fidelity_label": "high"},
        }
    )
    assert "Twin Inspector" in markup
    assert "uncertainty" in markup
    assert "grounding" in markup
    assert "high" in markup


def test_journey_card_empty_state():
    markup = journey_card_html(None, [])
    assert "Your journey" in markup
    assert "Chat a little" in markup


def test_collect_mood_scores_prefers_session_when_no_store():
    assert collect_mood_scores(None, [], [0.1, -0.4]) == [0.1, -0.4]


def test_collect_mood_scores_falls_back_when_store_has_no_points():
    class EmptyEngine:
        def mood_history(self):
            return []

    assert collect_mood_scores(EmptyEngine(), [], [0.1, -0.4]) == [0.1, -0.4]


def test_reset_personalization_preserves_reply_metadata_slots():
    class FakeStreamlit:
        session_state = {
            "response_explanations": [{"strategy": "grounding"}, {"strategy": "validation"}],
            "mood_log": [0.3],
            "feedback": {0: "up"},
        }

    _reset_personalization_view_state(FakeStreamlit())
    assert len(FakeStreamlit.session_state["response_explanations"]) == 2
    assert all(item.get("_personalization_reset") for item in FakeStreamlit.session_state["response_explanations"])
    assert FakeStreamlit.session_state["mood_log"] == []
    assert FakeStreamlit.session_state["feedback"] == {}


def test_journey_ignores_reset_metadata_slots():
    markup = journey_card_html(None, [{"_personalization_reset": True}])
    assert "Chat a little" in markup


def test_quote_card_html_matches_mock():
    markup = quote_card_html()
    assert "A calmer you" in markup
    assert "brighter tomorrow" in markup
    assert "mm-rotator" in markup
    assert "Progress, not perfection" in markup
    assert "mm-rotator-title" in markup
    assert "mm-rotator-hint" in markup
    assert "“" in markup
    assert "<h3" not in markup
    assert "</p>" not in markup
