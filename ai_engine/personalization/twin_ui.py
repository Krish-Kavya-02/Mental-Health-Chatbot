"""Streamlit widgets for the Adaptive Intervention Engine / Twin panel."""

from __future__ import annotations

import html
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ai_engine.icons import icon

from .engine import DISCLAIMER, AdaptiveInterventionEngine, PanelData
from .mood import HEAVY_THRESHOLD
from .strategies import STRATEGY_IDS, STRATEGIES, label_for

DISPLAY_ORDER = ["grounding", "validation", "reframing", "psychoeducation"]
STRATEGY_COLORS = {
    "grounding": "#34d399",
    "validation": "#a78bfa",
    "reframing": "#fb923c",
    "psychoeducation": "#60a5fa",
}
STRATEGY_ICONS = {
    "grounding": "sprout",
    "validation": "sparkles",
    "reframing": "refresh-cw",
    "psychoeducation": "book-open",
}

def _confidence_label(n: int) -> str:
    if n <= 0:
        return "None yet"
    if n < 3:
        return "Low (still learning)"
    if n < 8:
        return "Building"
    return "Moderate (more observations)"


def mood_label(score: Optional[float]) -> str:
    if score is None:
        return "No signal yet"
    if score <= HEAVY_THRESHOLD:
        return "Very heavy"
    if score < -0.25:
        return "Heavy"
    if score > 0.25:
        return "Lighter"
    return "Steady"


def _scores_from(
    explanations: Sequence[Mapping[str, Any]],
    mood_log: Optional[Sequence[Any]] = None,
) -> List[float]:
    scores: List[float] = []
    for item in mood_log or []:
        if isinstance(item, (int, float)):
            scores.append(float(item))
        elif isinstance(item, Mapping) and item.get("score") is not None:
            try:
                scores.append(float(item["score"]))
            except (TypeError, ValueError):
                continue
    if scores:
        return scores
    for meta in explanations or []:
        val = meta.get("mood_before")
        if val is None:
            continue
        try:
            scores.append(float(val))
        except (TypeError, ValueError):
            continue
    return scores


def collect_mood_scores(
    engine: Optional[AdaptiveInterventionEngine] = None,
    explanations: Optional[Sequence[Mapping[str, Any]]] = None,
    mood_log: Optional[Sequence[Any]] = None,
) -> List[float]:
    """Prefer persisted per-message scores so the graph matches the conversation."""
    if engine is not None:
        try:
            history = engine.mood_history()
            stored = []
            for item in history:
                if item.get("score") is None:
                    continue
                stored.append(float(item["score"]))
            if stored:
                return stored
        except Exception:
            pass
    return _scores_from(explanations or [], mood_log)


def _reset_personalization_view_state(st: Any) -> None:
    """Clear derived UI state without breaking chat/explanation alignment."""
    explanations = st.session_state.get("response_explanations")
    if isinstance(explanations, list):
        st.session_state["response_explanations"] = [
            {"_personalization_reset": True} if isinstance(item, Mapping) else item
            for item in explanations
        ]
    st.session_state["mood_log"] = []
    st.session_state["feedback"] = {}


def latest_mood(
    explanations: Sequence[Mapping[str, Any]],
    mood_log: Optional[Sequence[Any]] = None,
) -> Optional[float]:
    scores = _scores_from(explanations, mood_log)
    return scores[-1] if scores else None


def mood_trend(
    explanations: Sequence[Mapping[str, Any]],
    mood_log: Optional[Sequence[Any]] = None,
) -> str:
    scores = _scores_from(explanations, mood_log)
    if len(scores) < 2:
        return "Trend appears after a couple of messages."
    delta = scores[-1] - scores[-2]
    if delta > 0.05:
        return "Follow-up estimate ticked up vs the previous message."
    if delta < -0.05:
        return "Follow-up estimate eased down vs the previous message."
    return "Follow-up estimate is roughly unchanged."


def render_why_this_response(meta: Optional[Dict[str, Any]]) -> None:
    """Kept for compatibility; the chat thread now draws its own strategy chip."""
    del meta
    return


def render_personalization_panel(engine: AdaptiveInterventionEngine) -> None:
    """Back-compat: render Twin stats into the current Streamlit container."""
    render_twin_panel(engine, [])


def _html(markup: str) -> None:
    try:
        from ai_engine.ui_theme import emit_html

        emit_html(markup)
    except Exception:
        import streamlit as st

        st.markdown(markup, unsafe_allow_html=True)


def _dot_fill(value: float) -> str:
    if value <= HEAVY_THRESHOLD:
        return "#f87171"
    if value < -0.15:
        return "#fb923c"
    if value > 0.15:
        return "#7dffd2"
    return "#9aa6d0"


def _mood_y(value: float, height: float, pad_t: float, pad_b: float) -> float:
    clamped = max(-1.0, min(1.0, float(value)))
    return pad_t + (height - pad_t - pad_b) * (1.0 - (clamped + 1.0) / 2.0)


def _sparkline(scores: Sequence[float], *, chart_id: str = "mmg", height: int = 72) -> str:
    vals = [max(-1.0, min(1.0, float(v))) for v in list(scores)[-24:]]
    if not vals:
        return (
            '<div class="mm-spark-empty">No mood points yet. '
            "Chat a little and this line will follow your words.</div>"
        )
    w, h = 560, int(height)
    pad_l, pad_r, pad_t, pad_b = 10, 10, 10, 10
    if len(vals) == 1:
        xs = [w * 0.5]
    else:
        span_x = max(w - pad_l - pad_r, 1)
        xs = [pad_l + span_x * i / (len(vals) - 1) for i in range(len(vals))]
    pts = [(x, _mood_y(v, h, pad_t, pad_b)) for x, v in zip(xs, vals)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    mid_y = _mood_y(0.0, h, pad_t, pad_b)
    area = f"{pts[0][0]:.1f},{h - 2:.1f} " + line + f" {pts[-1][0]:.1f},{h - 2:.1f}"
    gid, fid = f"{chart_id}stroke", f"{chart_id}fill"
    dots = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="{_dot_fill(v)}" '
        f'stroke="#102038" stroke-width="2"/>'
        for (x, y), v in zip(pts, vals)
    )
    return (
        f'<svg class="mm-spark" viewBox="0 0 {w} {h}" width="100%" height="{h}" '
        f'preserveAspectRatio="none" role="img" '
        f'aria-label="Mood trajectory from {vals[0]:+.2f} to {vals[-1]:+.2f}">'
        f'<defs><linearGradient id="{gid}" x1="0" x2="1">'
        f'<stop offset="0%" stop-color="#8b6cff"/>'
        f'<stop offset="55%" stop-color="#3ee0c8"/>'
        f'<stop offset="100%" stop-color="#7dffd2"/></linearGradient>'
        f'<linearGradient id="{fid}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="#3ee0c8" stop-opacity="0.22"/>'
        f'<stop offset="100%" stop-color="#3ee0c8" stop-opacity="0"/></linearGradient></defs>'
        f'<line x1="{pad_l}" x2="{w - pad_r}" y1="{mid_y:.1f}" y2="{mid_y:.1f}" '
        f'stroke="rgba(255,255,255,0.08)" stroke-width="1" stroke-dasharray="4 6"/>'
        f'<polygon fill="url(#{fid})" points="{area}"/>'
        f'<polyline fill="none" stroke="url(#{gid})" stroke-width="3" '
        f'stroke-linecap="round" stroke-linejoin="round" points="{line}"/>'
        f"{dots}</svg>"
    )


def mood_face(score: Optional[float]) -> str:
    if score is None:
        return icon("meh", size=22)
    if score > 0.15:
        return icon("smile", size=22)
    if score < -0.15:
        return icon("frown", size=22)
    return icon("meh", size=22)


def mood_name(score: Optional[float]) -> str:
    if score is None:
        return "Still settling in"
    if score <= HEAVY_THRESHOLD:
        return "Very heavy"
    if score > 0.15:
        return "Calmer"
    if score < -0.15:
        return "Heavier"
    return "Steady"


def mood_headline(score: Optional[float]) -> str:
    return mood_name(score)


def _arm_rows_html(arms: Mapping[str, Any], *, detailed: bool = False) -> str:
    chunks: List[str] = []
    for sid in DISPLAY_ORDER:
        payload = arms.get(sid) or {}
        n = int(payload.get("n") or 0)
        p_hat = float(payload.get("p_positive_mean") or 0.5)
        mean_delta = float(payload.get("mean_delta") or 0.0)
        conf = _confidence_label(n)
        pct = 0 if n <= 0 else int(round(max(0.0, min(1.0, p_hat)) * 100))
        color = STRATEGY_COLORS.get(sid, "#7dffd2")
        ico = icon(STRATEGY_ICONS.get(sid, "sparkles"), size=14)
        name = html.escape(label_for(sid))
        short = html.escape(str(STRATEGIES.get(sid, {}).get("short") or ""))
        if n <= 0:
            pct_label = "No data yet"
            note = "Waiting for a follow-up message to score this style."
        else:
            pct_label = f"{pct}%"
            note = (
                f"{n} scored follow-up{'s' if n != 1 else ''} · {conf} · "
                f"mean mood change {mean_delta:+.2f}"
            )
        extra = ""
        if detailed:
            extra = (
                f'<p class="mm-arm-short">{short}</p>'
                f'<p class="mm-arm-note">{html.escape(note)}</p>'
            )
        chunks.append(
            '<div class="mm-arm">'
            '<div class="row">'
            f'<span class="lab"><span class="mm-dotico" style="background:{color}22;color:{color}">'
            f"{ico}</span>{name}</span>"
            f'<span class="mm-pct">{html.escape(pct_label)}</span></div>'
            f'<div class="mm-bar"><i style="width:{pct}%;background:{color}"></i></div>'
            f"{extra}"
            "</div>"
        )
    return "".join(chunks)


def working_card_html(
    arms: Optional[Mapping[str, Any]] = None,
    scored: int = 0,
    *,
    detailed: bool = False,
    show_link: bool = True,
) -> str:
    rows = _arm_rows_html(arms or {}, detailed=detailed)
    scored_n = int(scored or 0)
    extra = f" · {scored_n} scored follow-ups" if scored_n else ""
    link = '<span class="mm-link">View Details →</span>' if show_link else ""
    hint = (
        "Each bar is the estimated chance that your *next* message felt lighter "
        "after this style. It is a local association from your words, not a diagnosis."
        if detailed
        else "Based on your recent conversations. These are patterns, not clinical conclusions."
    )
    return (
        '<div class="mm-card">'
        '<div class="mm-card-top">'
        f'<h3 class="mm-kicker">{icon("brain", size=16)} What\'s Working For You?</h3>'
        f"{link}"
        "</div>"
        f"{rows}"
        f'<p class="hint">{html.escape(hint)}{html.escape(extra)}</p>'
        "</div>"
    )


def twin_inspector_html(twin: Optional[Mapping[str, Any]] = None) -> str:
    """Render transparent Twin state, uncertainty, forecast, and fidelity."""

    payload = twin or {}
    names = list(payload.get("state_names") or [])
    means = list(payload.get("state_mean") or [])
    uncertainty = list(payload.get("uncertainty") or [])
    rows: List[str] = []
    for index, name in enumerate(names):
        if index >= len(means):
            continue
        value = float(means[index])
        spread = float(uncertainty[index]) if index < len(uncertainty) else 0.0
        low = max(-1.0, value - 1.96 * spread)
        high = min(1.0, value + 1.96 * spread)
        rows.append(
            '<div class="mm-journey-row">'
            f'<span class="mm-journey-style">{html.escape(str(name).title())}</span>'
            f'<span class="mm-journey-detail">{value:+.2f} · uncertainty ±{spread:.2f}</span>'
            f'<span class="mm-journey-when">[{low:+.2f}, {high:+.2f}]</span>'
            '</div>'
        )
    context = payload.get("last_context") or {}
    plan = context.get("plan") or {}
    selected = context.get("preferred_strategy") or plan.get("selected_strategy")
    explanation = str(context.get("explanation") or "The Twin is waiting for a non-crisis turn.")
    candidates = plan.get("candidates") or []
    ranked = sorted(candidates, key=lambda item: float(item.get("score", -999)), reverse=True)
    forecast_rows = "".join(
        '<li>'
        f'{html.escape(str(item.get("strategy_id", "")))}: '
        f'score {float(item.get("score", 0.0)):+.2f}, '
        f'risk {float(item.get("risk", 0.0)):.2f}'
        '</li>'
        for item in ranked[:3]
    )
    validation = payload.get("last_validation") or {}
    fidelity = (
        f"Last response fidelity: {html.escape(str(validation.get('fidelity_label', 'not measured')))}"
        if validation
        else "Response fidelity is measured after a reply."
    )
    state_markup = "".join(rows) or '<p class="hint">No Twin state estimate yet.</p>'
    effectiveness_rows = []
    for sid, values in (payload.get("strategy_effectiveness") or {}).items():
        effectiveness_rows.append(
            '<li>'
            f'{html.escape(str(sid))}: mean reward {float(values.get("mean", 0.0)):+.2f}, '
            f'uncertainty {float(values.get("variance", 0.0)) ** 0.5:.2f}, '
            f'n={int(values.get("observations", 0))}'
            '</li>'
        )
    forecast_markup = (
        f"<ul>{forecast_rows}</ul>" if forecast_rows else '<p class="hint">No forecast yet.</p>'
    )
    return (
        '<div class="mm-card mm-twin-inspector">'
        '<div class="mm-card-top">'
        f'<h3 class="mm-kicker">{icon("brain", size=16)} Twin Inspector</h3>'
        '<span class="mm-link">Local estimate</span>'
        '</div>'
        '<p class="hint" style="margin-top:0">State estimates and three-turn forecasts are '
        'uncertain associations, not clinical measurements.</p>'
        f'<div class="mm-journey-row"><span class="mm-journey-style">Chosen style</span>'
        f'<span class="mm-journey-detail">{html.escape(str(selected or "Default"))}</span>'
        '<span class="mm-journey-when">3-turn plan</span></div>'
        f'{state_markup}'
        f'<p class="hint">{html.escape(explanation)}</p>'
        f'<div class="mm-twin-forecast"><b>Counterfactual forecast</b>{forecast_markup}</div>'
        f'<div class="mm-twin-forecast"><b>Intervention effectiveness</b>'
        f'<ul>{"".join(effectiveness_rows) or "<li>Not measured yet.</li>"}</ul></div>'
        f'<p class="hint">{fidelity}</p>'
        '</div>'
    )


def mood_card_html(
    scores: Optional[Sequence[float]] = None,
    *,
    detailed: bool = False,
    title: str = "Today's Mood",
) -> str:
    vals = [max(-1.0, min(1.0, float(v))) for v in (scores or [])]
    mood = vals[-1] if vals else None
    prev = vals[-2] if len(vals) >= 2 else None
    delta_html = ""
    if mood is None:
        sub = "Trend appears after a couple of messages"
    elif mood <= HEAVY_THRESHOLD:
        sub = (
            "Last message sounded like deep distress "
            f"({mood:+.2f} on a −1 to +1 scale) — not a steady mood"
        )
        if prev is not None:
            delta = mood - prev
            cls = "mm-delta" if delta >= 0 else "mm-delta down"
            arrow = icon("trending-up" if delta >= 0 else "trending-down", size=14)
            delta_html = f'<span class="{cls}">{delta:+.2f} {arrow}</span>'
    elif prev is None:
        sub = f"Estimated from your last message ({mood:+.2f} on a −1 to +1 scale)"
    else:
        delta = mood - prev
        cls = "mm-delta" if delta >= 0 else "mm-delta down"
        arrow = icon("trending-up" if delta >= 0 else "trending-down", size=14)
        delta_html = f'<span class="{cls}">{delta:+.2f} {arrow}</span>'
        direction = "up" if delta > 0.05 else "down" if delta < -0.05 else "steady"
        sub = (
            f"{len(vals)} messages · last change {delta:+.2f} ({direction}) · "
            f"score {mood:+.2f}"
        )
    face = mood_face(mood)
    name = html.escape(mood_name(mood))
    face_cls = "mm-mood-face heavy" if (mood is not None and mood <= HEAVY_THRESHOLD) else "mm-mood-face"
    chart_h = 160 if detailed else 72
    chart_id = "mmgfull" if detailed else "mmg"
    axis = ""
    if detailed:
        axis = (
            '<div class="mm-chart-axis">'
            "<span>Lighter</span><span>Steady</span><span>Heavier</span>"
            "</div>"
        )
    return (
        '<div class="mm-card">'
        f'<div class="mm-card-top"><h3 class="mm-kicker">{icon("trending-up", size=16)} '
        f"{html.escape(title)}</h3></div>"
        '<div class="mm-mood-row">'
        f'<span class="{face_cls}">{face}</span>'
        "<div>"
        f'<p class="mm-mood-big">{name}</p>'
        f'<p class="mm-mood-sub">{html.escape(sub)}</p>'
        "</div>"
        f"{delta_html}"
        "</div>"
        '<div class="mm-chart-wrap">'
        f"{axis}"
        f"{_sparkline(vals, chart_id=chart_id, height=chart_h)}"
        "</div>"
        "</div>"
    )


def quote_card_html() -> str:
    from ai_engine.ui_theme import AFFIRMATIONS, affirmation_rotator_html, quote_rotation_start

    leaf = (
        '<svg class="mm-note-leaf" viewBox="0 0 160 160" aria-hidden="true">'
        '<path d="M118 148 C70 120 48 70 92 18 C132 58 148 108 118 148 Z" '
        'fill="none" stroke="#3ee0c8" stroke-width="2.2" opacity="0.7"/>'
        '<path d="M96 142 C64 112 52 72 86 28 C118 62 128 108 96 142 Z" '
        'fill="none" stroke="#7dffd2" stroke-width="1.8" opacity="0.45"/>'
        '<path d="M108 30 C100 70 92 102 88 138" stroke="#3ee0c8" '
        'stroke-width="1.6" fill="none" opacity="0.65"/>'
        "</svg>"
    )
    title_block, hint_block = affirmation_rotator_html(
        quote_rotation_start(offset=max(len(AFFIRMATIONS) // 2, 1)),
        title_tag="b",
        hint_tag="span",
        hint_class="hint",
        allow_break=True,
    )
    return (
        '<div class="mm-card mm-note">'
        f'<div class="leaf">{icon("leaf", size=18)}</div>'
        f"{title_block}"
        '<div class="mm-rule"></div>'
        f"{hint_block}"
        f"{leaf}"
        "</div>"
    )


def explainer_card_html() -> str:
    return (
        '<div class="mm-card mm-explain">'
        f'<div class="mm-card-top"><h3 class="mm-kicker">{icon("book-open", size=16)} '
        "How this is measured</h3></div>"
        '<p class="hint" style="margin-top:0">MindMate estimates a mood score from '
        "the words in each of your messages (−1 heavier, +1 lighter). After a reply, "
        "your next message scores that style. Bars are the chance a follow-up felt "
        "lighter — local associations on this device, not clinical conclusions.</p>"
        "</div>"
    )


def journey_card_html(
    engine: Optional[AdaptiveInterventionEngine] = None,
    explanations: Optional[Sequence[Mapping[str, Any]]] = None,
) -> str:
    events: List[Mapping[str, Any]] = []
    if engine is not None:
        try:
            events = list(engine.journey_events(limit=12))
        except Exception:
            events = []
    if not events:
        for meta in explanations or []:
            if meta.get("_personalization_reset"):
                continue
            if meta.get("is_crisis"):
                continue
            events.append(
                {
                    "strategy": meta.get("strategy") or "default",
                    "mood_before": meta.get("mood_before"),
                    "mood_after": None,
                    "mood_delta": None,
                    "was_crisis": 0,
                }
            )
    if not events:
        return (
            '<div class="mm-card">'
            f'<div class="mm-card-top"><h3 class="mm-kicker">{icon("route", size=16)} '
            "Your journey</h3></div>"
            '<p class="hint" style="margin-top:0">Chat a little and this path will '
            "record each style and mood estimate locally.</p></div>"
        )
    rows: List[str] = []
    for event in events[-12:]:
        sid = str(event.get("strategy") or "")
        label = html.escape(label_for(sid) if sid in STRATEGY_IDS else (sid or "Default").title())
        before = event.get("mood_before")
        after = event.get("mood_after")
        delta = event.get("mood_delta")
        crisis = bool(event.get("was_crisis"))
        when = html.escape(str(event.get("created_at") or "")[:16].replace("T", " "))
        if crisis:
            detail = "Safety override — this turn was not scored."
        elif after is None or before is None:
            try:
                detail = f"Mood in that message: {float(before):+.2f}" if before is not None else "Style noted."
            except (TypeError, ValueError):
                detail = "Style noted."
        else:
            try:
                detail = (
                    f"{float(before):+.2f} → {float(after):+.2f}"
                    + (f" (Δ {float(delta):+.2f})" if delta is not None else "")
                )
            except (TypeError, ValueError):
                detail = "Scored follow-up."
        rows.append(
            '<div class="mm-journey-row">'
            f'<span class="mm-journey-style">{label}</span>'
            f'<span class="mm-journey-detail">{html.escape(detail)}</span>'
            f'<span class="mm-journey-when">{when}</span>'
            "</div>"
        )
    return (
        '<div class="mm-card">'
        f'<div class="mm-card-top"><h3 class="mm-kicker">{icon("route", size=16)} '
        "Your journey</h3></div>"
        f'{ "".join(rows) }'
        '<p class="hint">Stored only on this device. Reset personalization to clear it.</p>'
        "</div>"
    )


def render_twin_panel(
    engine: Optional[AdaptiveInterventionEngine],
    explanations: Optional[Sequence[Mapping[str, Any]]] = None,
    mood_log: Optional[Sequence[Any]] = None,
    show_reset: bool = True,
) -> None:
    import streamlit as st

    explanations = explanations or []
    mood_log = mood_log or []
    data: Optional[PanelData] = None
    if engine is not None:
        try:
            data = engine.get_panel_data()
        except Exception:
            data = None

    arms = (data.arms if data else {}) or {}
    scored = int(data.total_scored) if data else 0
    scores = collect_mood_scores(engine, explanations, mood_log)

    _html(working_card_html(arms, scored))
    _html(twin_inspector_html(data.twin if data else {}))
    _html(mood_card_html(scores))
    _html(quote_card_html())

    if not show_reset:
        return

    d1, d2 = st.columns(2)
    with d1:
        if st.button("View Details →", key="view_twin_details", use_container_width=True):
            st.session_state.nav_next = "What's Working For You?"
            st.rerun()
    with d2:
        if engine is not None:
            if st.button("Reset personalization", key="reset_twin_panel", use_container_width=True):
                try:
                    engine.reset()
                    _reset_personalization_view_state(st)
                    st.success("Personalization stats cleared on this device.")
                except Exception as exc:
                    st.error(f"Could not reset: {exc}")
                st.rerun()


def render_working_page(
    engine: Optional[AdaptiveInterventionEngine],
    explanations: Optional[Sequence[Mapping[str, Any]]] = None,
    mood_log: Optional[Sequence[Any]] = None,
) -> None:
    import streamlit as st

    explanations = explanations or []
    data: Optional[PanelData] = None
    if engine is not None:
        try:
            data = engine.get_panel_data()
        except Exception:
            data = None
    arms = (data.arms if data else {}) or {}
    scored = int(data.total_scored) if data else 0
    scores = collect_mood_scores(engine, explanations, mood_log)

    _html(explainer_card_html())
    _html(working_card_html(arms, scored, detailed=True, show_link=False))
    _html(twin_inspector_html(data.twin if data else {}))
    _html(mood_card_html(scores, detailed=True, title="Mood trajectory"))
    _html(journey_card_html(engine, explanations))

    if engine is not None:
        if st.button("Reset personalization", key="reset_working_page", use_container_width=True):
            try:
                engine.reset()
                _reset_personalization_view_state(st)
                st.success("Personalization stats and mood history cleared on this device.")
            except Exception as exc:
                st.error(f"Could not reset: {exc}")
            st.rerun()


def render_journey_page(
    engine: Optional[AdaptiveInterventionEngine],
    explanations: Sequence[Mapping[str, Any]],
    mood_log: Optional[Sequence[Any]] = None,
) -> None:
    scores = collect_mood_scores(engine, explanations, mood_log)
    _html(mood_card_html(scores, detailed=True, title="Mood trajectory"))
    _html(journey_card_html(engine, explanations))


def render_resources_page() -> None:
    import streamlit as st

    st.markdown(
        '<div class="mm-card mm-page-intro">'
        '<div class="mm-card-top"><h3 class="mm-kicker">'
        f'{icon("book-open", size=16)} A small, reliable place to look</h3>'
        '<span class="mm-link">Always available</span></div>'
        '<p class="hint" style="margin-top:0">MindMate is a supportive companion, '
        'not a crisis service or a substitute for professional care. If something '
        'feels urgent, use a human support line or local emergency service first.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown(
            '<div class="mm-card"><div class="mm-card-top">'
            '<h3 class="mm-kicker">Immediate support</h3>'
            '<span class="mm-link">If you may be in danger</span></div>'
            '<p class="hint" style="margin-top:0">You deserve a real person with you right now.</p>'
            '<p><strong><a href="tel:988">Call or text 988</a></strong> in the United States.</p>'
            '<p class="hint">If you cannot stay safe, contact local emergency services or go to the nearest emergency department.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            '<div class="mm-card"><div class="mm-card-top">'
            '<h3 class="mm-kicker">Find your local line</h3>'
            '<span class="mm-link">International</span></div>'
            '<p class="hint" style="margin-top:0">The International Association for Suicide Prevention maintains a directory of crisis services by country.</p>'
            '<p><a href="https://www.iasp.info/suicidalthoughts/">Open the international directory →</a></p>'
            '<p class="hint">If a link is not available where you are, search for your country’s emergency or crisis service.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
    st.info("You can return to Chat at any time. You do not need to explain everything before asking for help.")


def render_settings_page(engine: Optional[AdaptiveInterventionEngine], on_new_chat) -> None:
    import streamlit as st

    st.markdown(
        '<div class="mm-card mm-page-intro">'
        '<div class="mm-card-top"><h3 class="mm-kicker">'
        f'{icon("settings", size=16)} Your space, your controls</h3>'
        '<span class="mm-link">Local only</span></div>'
        '<p class="hint" style="margin-top:0">Everything below stays on this device. '
        'Choose a fresh conversation without deleting your saved Life Map memories.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    actions_left, actions_right = st.columns(2, gap="medium")
    with actions_left:
        st.markdown(
            '<div class="mm-card"><div class="mm-card-top">'
            '<h3 class="mm-kicker">New conversation</h3>'
            '<span class="mm-link">Safe reset</span></div>'
            '<p class="hint" style="margin-top:0">Clear the current chat and video transcript while keeping local personalization and Life Map memories.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        if st.button("Start a new conversation", type="primary", use_container_width=True, key="settings_new_conversation"):
            on_new_chat()
            st.rerun()
    with actions_right:
        st.markdown(
            '<div class="mm-card"><div class="mm-card-top">'
            '<h3 class="mm-kicker">Personalization</h3>'
            '<span class="mm-link">Twin learning</span></div>'
            '<p class="hint" style="margin-top:0">Reset the local response-style associations and mood history. Your chat text and Life Map memories are not deleted.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        if engine is not None and st.button("Reset personalization", use_container_width=True, key="settings_reset_personalization"):
            try:
                engine.reset()
                _reset_personalization_view_state(st)
                st.success("Twin stats cleared. MindMate will start learning styles again.")
            except Exception as exc:
                st.error(f"Could not reset: {exc}")

    st.markdown(
        '<div class="mm-card"><div class="mm-card-top">'
        '<h3 class="mm-kicker">Privacy at a glance</h3>'
        '<span class="mm-link">No cloud sync</span></div>'
        '<p class="hint" style="margin-top:0">Personalization uses local SQLite. The vector store, chat model, '
        'and optional Life Map consent are separate controls. Turning off Life Map prevents future memory use; '
        'use the Life Map memory controls when you want to delete saved facts.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
