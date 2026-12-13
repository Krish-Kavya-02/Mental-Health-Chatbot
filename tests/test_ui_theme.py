from ai_engine.ui_theme import (
    AFFIRMATIONS,
    GREETING_SYNC_JS,
    THEME_CSS,
    affirmation_rotator_html,
    format_affirmation_title,
    format_response_time,
    greeting_title,
    grounding_card_html,
    message_html,
    metric_counts,
    navbar_html,
    quote_rotation_start,
    rotator_motion_css,
)


def test_metric_counts_zero_when_empty():
    counts = metric_counts({"ok": False, "n": 0, "sources": {}, "doc_types": {}})
    assert counts == {"n": 0, "sources": 0, "qa": 0, "emotion": 0}


def test_metric_counts_from_preview():
    counts = metric_counts({
        "n": 30035,
        "sources": {"mentalchat16k": 1, "go_emotions": 2, "mental_health_conversations": 3},
        "doc_types": {"qa": 16687, "emotion_insight": 13348},
    })
    assert counts["n"] == 30035
    assert counts["sources"] == 3
    assert counts["qa"] == 16687
    assert counts["emotion"] == 13348


def test_message_html_escapes_user_text():
    markup = message_html("user", "<script>alert(1)</script>", "10:25 PM")
    assert "<script>" not in markup
    assert "&lt;script&gt;" in markup
    assert "mm-msg-user" in markup
    assert "10:25 PM" in markup


def test_message_html_assistant_uses_bot_bubble():
    markup = message_html("assistant", "Hi there! **MindMate**", "10:24 PM")
    assert "mm-bubble-bot" in markup
    assert "MindMate" in markup
    assert "<strong>MindMate</strong>" in markup


def test_format_response_time_buckets():
    assert format_response_time(None) == ""
    assert format_response_time("nope") == ""
    assert format_response_time(-1) == ""
    assert format_response_time(2.3) == "2.30s"
    assert format_response_time(12.44) == "12.4s"
    assert format_response_time(75) == "1m 15s"


def test_message_html_shows_llm_latency():
    markup = message_html("assistant", "Hi", "10:24 PM", latency=2.3)
    assert "mm-latency" in markup
    assert "2.30s" in markup
    user = message_html("user", "Hi", "10:24 PM", latency=2.3)
    assert "mm-latency" not in user


def test_grounding_card_html_has_title():
    markup = grounding_card_html()
    assert "Grounding Exercise" in markup
    assert "2-minute" in markup


def test_greeting_title_follows_hour():
    assert greeting_title(8) == "Good morning!"
    assert greeting_title(11) == "Good morning!"
    assert greeting_title(12) == "Good afternoon!"
    assert greeting_title(16) == "Good afternoon!"
    assert greeting_title(17) == "Good evening!"
    assert greeting_title(23) == "Good evening!"


def test_greeting_sync_script_tracks_local_clock():
    assert "setInterval" in GREETING_SYNC_JS
    assert "Good morning!" in GREETING_SYNC_JS
    assert "Good afternoon!" in GREETING_SYNC_JS
    assert "Good evening!" in GREETING_SYNC_JS
    assert "mm-hello" in GREETING_SYNC_JS
    assert "mm-live-clock" in GREETING_SYNC_JS


def test_affirmations_pool_has_unique_lines():
    assert 10 <= len(AFFIRMATIONS) <= 15
    titles = [title for title, _ in AFFIRMATIONS]
    assert len(set(titles)) == len(titles)
    assert AFFIRMATIONS[0][0] == "Progress, not perfection."


def test_format_affirmation_title_break():
    assert format_affirmation_title("A calmer you|brighter tomorrow.") == (
        "A calmer you brighter tomorrow."
    )
    assert format_affirmation_title(
        "A calmer you|brighter tomorrow.", allow_break=True
    ) == "A calmer you<br>brighter tomorrow."


def test_affirmation_rotator_html_cycles_pool():
    title_block, hint_block = affirmation_rotator_html(start=0)
    assert "Progress, not perfection" in title_block
    assert "You’re doing great." in hint_block
    assert title_block.count("mm-q") == len(AFFIRMATIONS)
    assert 0 <= quote_rotation_start(0) < len(AFFIRMATIONS)


def test_affirmation_rotator_rejects_heading_tags():
    title_block, hint_block = affirmation_rotator_html(
        start=0, title_tag="h3", hint_tag="p"
    )
    assert "<h3" not in title_block
    assert "<p" not in hint_block
    assert "<b" in title_block
    assert "<span" in hint_block


def test_rotator_motion_css_scales_with_pool():
    css = rotator_motion_css()
    n = len(AFFIRMATIONS)
    assert "@keyframes mmQFade" in css
    assert f":nth-child({n})" in css
    assert f"animation-duration: {n * 5.5:.1f}s" in css


def test_navbar_html_marks_active_page():
    markup = navbar_html(
        ["Chat", "Resources", "Settings"],
        "Resources",
        {"Chat": "chat", "Resources": "resources", "Settings": "settings"},
    )
    assert '<nav class="mm-nav" aria-label="Primary">' in markup
    assert 'href="?nav=resources"' in markup
    assert 'data-nav="resources"' in markup
    assert markup.count("is-active") == 1
    assert markup.count('aria-current="page"') == 1
    assert "Resources" in markup
    assert "💬" not in markup


def test_navbar_html_escapes_labels():
    markup = navbar_html(["<script>alert(1)</script>"], "other")
    assert "<script>" not in markup
    assert "&lt;script&gt;" in markup


def test_collapsed_sidebar_control_stays_visible():
    assert "stSidebarCollapsedControl" in THEME_CSS
    assert "collapsedControl" in THEME_CSS


def test_mobile_layout_overlays_sidebar_and_keeps_content_full_width():
    assert "@media (max-width: 760px)" in THEME_CSS
    assert "position: fixed !important" in THEME_CSS
    assert "stAppViewContainer" in THEME_CSS


def test_tabs_use_mindmate_accent_instead_of_default_red():
    assert '[data-testid="stTabs"]' in THEME_CSS
    assert "#3ee0c8" in THEME_CSS
