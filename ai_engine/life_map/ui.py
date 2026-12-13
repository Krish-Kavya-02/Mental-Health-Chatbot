"""Calm, consent-gated Streamlit presentation for the Life Map."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any, Mapping, Optional, Sequence, Tuple


_STATUS_META = {
    "discovered": ("Signal detected", "positive"),
    "candidate": ("Early signal", "neutral"),
    "no_clear_pattern": ("No clear pattern", "neutral"),
    "insufficient_data": ("Needs more data", "attention"),
}


def _text(value: Any, fallback: str = "") -> str:
    """Return trimmed display text without turning None into an awkward label."""
    value = str(value or "").strip()
    return value or fallback


def _event_type(value: Any) -> str:
    return _text(value, "Life event").replace("_", " ").title()


def _feature_label(value: Any) -> str:
    raw = _text(value, "Context signal")
    if ":" in raw:
        kind, detail = raw.split(":", 1)
        return f"{kind.replace('_', ' ').title()} · {detail.replace('_', ' ')}"
    return raw.replace("_", " ").title()


def _date_label(value: Any, fallback: str = "Not specified") -> str:
    raw = _text(value)
    if not raw:
        return fallback
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        # Avoid %-d because it is not portable across Streamlit hosts.
        return parsed.strftime("%b %d, %Y").replace(" 0", " ")
    except (TypeError, ValueError):
        return raw


def _confidence(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value or 0)))
    except (TypeError, ValueError):
        return 0.0


def _confidence_label(value: Any) -> str:
    score = _confidence(value)
    if score >= 0.8:
        return "High confidence"
    if score >= 0.6:
        return "Moderate confidence"
    return "Lower confidence"


def _status_meta(value: Any) -> Tuple[str, str]:
    raw = _text(value, "unknown").lower()
    return _STATUS_META.get(raw, (raw.replace("_", " ").title(), "neutral"))


def _status_chip(value: Any) -> str:
    label, tone = _status_meta(value)
    return (
        f'<span class="life-map-chip life-map-chip-{tone}" '
        f'aria-label="Pattern status: {html.escape(label)}">'
        f"{html.escape(label)}</span>"
    )


def _render_styles(st: Any) -> None:
    """Keep Life Map styling local so the shared app theme remains untouched."""
    st.markdown(
        """
        <style>
        .life-map-hero { padding: .25rem 0 .8rem; }
        .life-map-hero h1 { margin: 0; letter-spacing: -.035em; }
        .life-map-hero p { color: rgba(210,220,255,.72); margin: .35rem 0 0; max-width: 48rem; line-height: 1.55; }
        .life-map-state { border: 1px solid rgba(62,224,200,.24); background: rgba(16,52,55,.34); border-radius: 18px; padding: .8rem 1rem; }
        .life-map-state-off { border-color: rgba(150,170,220,.18); background: rgba(20,25,52,.45); }
        .life-map-state strong { color: #f3f6ff; display: block; font-size: .9rem; }
        .life-map-state span { color: rgba(210,220,255,.7); font-size: .76rem; line-height: 1.45; }
        .life-map-kicker { color: #7dffd2; font-size: .7rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; margin-bottom: .25rem; }
        .life-map-event-head { display: flex; align-items: center; gap: .55rem; flex-wrap: wrap; }
        .life-map-event-type { color: #7dffd2; font-size: .72rem; font-weight: 700; letter-spacing: .07em; text-transform: uppercase; }
        .life-map-event-description { color: #fff; font-size: 1rem; font-weight: 600; }
        .life-map-chip { border-radius: 999px; display: inline-flex; padding: .25rem .58rem; font-size: .7rem; font-weight: 700; line-height: 1; white-space: nowrap; }
        .life-map-chip-positive { background: rgba(62,224,200,.14); border: 1px solid rgba(62,224,200,.3); color: #9dffec; }
        .life-map-chip-neutral { background: rgba(180,190,230,.1); border: 1px solid rgba(180,190,230,.2); color: #d8def5; }
        .life-map-chip-attention { background: rgba(248,190,100,.14); border: 1px solid rgba(248,190,100,.32); color: #ffdca0; }
        .life-map-evidence { border-left: 3px solid rgba(125,255,210,.55); background: rgba(255,255,255,.035); border-radius: 0 12px 12px 0; color: rgba(230,237,255,.78); font-size: .86rem; line-height: 1.5; padding: .65rem .8rem; }
        .life-map-label { color: rgba(180,193,230,.7); font-size: .7rem; letter-spacing: .04em; text-transform: uppercase; }
        .life-map-value { color: #f2f5ff; font-size: .86rem; line-height: 1.4; margin-top: .12rem; }
        .life-map-section-title { margin: .1rem 0 .2rem; }
        .life-map-section-copy { color: rgba(210,220,255,.68); font-size: .84rem; line-height: 1.5; margin: 0 0 .8rem; }
        .life-map-followup { border-left: 3px solid #7dffd2; padding: .2rem 0 .2rem .85rem; }
        .life-map-followup-question { color: #fff; font-size: .97rem; line-height: 1.45; }
        .life-map-followup-meta { color: rgba(210,220,255,.64); font-size: .76rem; margin-top: .28rem; }
        .life-map-muted { color: rgba(210,220,255,.62); font-size: .8rem; line-height: 1.5; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _empty_state(st: Any, title: str, body: str, *, icon: str = "✦") -> None:
    st.markdown(
        f"""
        <div class="life-map-state life-map-state-off" role="status">
          <div class="life-map-kicker">{html.escape(icon)} &nbsp; A quiet start</div>
          <strong>{html.escape(title)}</strong>
          <span>{html.escape(body)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_header(st: Any, event_count: int, due_count: int, pattern_count: int) -> None:
    st.markdown(
        """
        <div class="life-map-hero">
          <div class="life-map-kicker">MindMate · personal context</div>
          <h1>Life Map</h1>
          <p>A gentle, local view of the dates, relationships, and concerns you choose to remember. It is evidence-backed context — never a clinical record.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    metrics = st.columns(3)
    with metrics[0]:
        st.metric("Remembered", event_count, help="Active life facts saved with your consent.")
    with metrics[1]:
        st.metric("Patterns", pattern_count, help="Saved pattern results; they are descriptive, not causal.")
    with metrics[2]:
        st.metric("Gentle check-ins", due_count, help="Follow-ups currently waiting for you.")


def _render_consent(st: Any, service: Any) -> bool:
    granted = st.checkbox(
        "Allow MindMate to remember life context from my messages",
        value=bool(service.consented),
        key="life_map_consent",
        help="When on, MindMate can save supported, quoted facts locally. You can correct or delete them at any time.",
    )
    if granted != service.consented:
        service.set_consent(granted)
        st.rerun()
    if granted:
        st.markdown(
            '<div class="life-map-state" role="status"><strong>Life Map is on · local and optional</strong><span>Only supported facts are remembered. You stay in control through correction and deletion.</span></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="life-map-state life-map-state-off" role="status"><strong>Life Map is off</strong><span>Your existing memories are not used until you opt in. Turning this on lets MindMate remember selected context from future messages.</span></div>',
            unsafe_allow_html=True,
        )
    return bool(granted)


def _render_event(st: Any, event: Mapping[str, Any], on_memory_change: Optional[Any]) -> None:
    event_id = int(event["id"])
    description = _text(event.get("description"), "Remembered life context")
    title = f"{_event_type(event.get('event_type'))} · {description}"
    with st.expander(title, expanded=False):
        head_left, head_right = st.columns([3, 1])
        with head_left:
            st.markdown(
                f'<div class="life-map-event-head"><span class="life-map-event-type">{html.escape(_event_type(event.get("event_type")))}</span><span class="life-map-event-description">{html.escape(description)}</span></div>',
                unsafe_allow_html=True,
            )
        with head_right:
            st.markdown(_status_chip(event.get("status", "active")), unsafe_allow_html=True)

        confidence = _confidence(event.get("confidence"))
        st.caption(f"{_confidence_label(confidence)} · {confidence:.0%}")
        st.progress(confidence, text=f"{confidence:.0%} confidence")

        fields = (
            ("Event date", _date_label(event.get("event_date"))),
            ("Deadline", _date_label(event.get("deadline"))),
            ("Relationship", _text(event.get("relationship"), "Not specified")),
            ("Concern", _text(event.get("concern"), "Not specified")),
        )
        columns = st.columns(2)
        for index, (label, value) in enumerate(fields):
            with columns[index % 2]:
                st.markdown(
                    f'<div><div class="life-map-label">{html.escape(label)}</div><div class="life-map-value">{html.escape(value)}</div></div>',
                    unsafe_allow_html=True,
                )

        evidence = _text(event.get("evidence"), "No quoted evidence was recorded.")
        st.markdown(
            f'<div class="life-map-label" style="margin-top:.85rem">Quoted evidence</div><div class="life-map-evidence">“{html.escape(evidence)}”</div>',
            unsafe_allow_html=True,
        )
        st.markdown("#### Correct this memory", help="Corrections invalidate dependent patterns and follow-ups so derived context does not become stale.")
        with st.form(f"life_correct_{event_id}"):
            corrected_description = st.text_input("Correct description", value=description)
            date_left, date_right = st.columns(2)
            with date_left:
                corrected_date = st.text_input("Correct date (YYYY-MM-DD)", value=_text(event.get("event_date")))
            with date_right:
                corrected_deadline = st.text_input("Correct deadline (YYYY-MM-DD)", value=_text(event.get("deadline")))
            relationship_left, relationship_right = st.columns(2)
            with relationship_left:
                corrected_relationship = st.text_input("Correct relationship", value=_text(event.get("relationship")))
            with relationship_right:
                corrected_concern = st.text_input("Correct concern", value=_text(event.get("concern")))
            if st.form_submit_button("Save correction", type="primary"):
                service.correct_event(
                    event_id,
                    description=corrected_description.strip(),
                    event_date=corrected_date.strip() or None,
                    deadline=corrected_deadline.strip() or None,
                    relationship=corrected_relationship.strip() or None,
                    concern=corrected_concern.strip() or None,
                )
                if on_memory_change is not None:
                    on_memory_change()
                st.rerun()


def _render_timeline(st: Any, events: Sequence[Mapping[str, Any]], on_memory_change: Optional[Any]) -> None:
    st.markdown("### Your timeline")
    st.markdown('<p class="life-map-section-copy">A factual view of what MindMate has saved, with the source evidence and confidence shown openly.</p>', unsafe_allow_html=True)
    if not events:
        _empty_state(st, "Nothing has been saved yet", "Chat normally and MindMate will ask the connected provider to extract only supported, quoted facts.")
        return
    for event in events:
        _render_event(st, event, on_memory_change)


def _pattern_detail(row: Mapping[str, Any]) -> str:
    correlation = row.get("correlation")
    if correlation is None:
        return f"{int(row.get('n_samples') or 0)} valid mood samples · no stable estimate yet"
    low, high = row.get("ci_low"), row.get("ci_high")
    details = [f"r={float(correlation):+.2f}"]
    if low is not None and high is not None:
        details.append(f"95% range {float(low):+.2f} to {float(high):+.2f}")
    if row.get("q_value") is not None:
        details.append(f"corrected q={float(row['q_value']):.3f}")
    details.append(f"n={int(row.get('n_samples') or 0)}")
    return " · ".join(details)


def _render_pattern(st: Any, row: Mapping[str, Any]) -> None:
    with st.container(border=True):
        top_left, top_right = st.columns([3, 1])
        with top_left:
            st.markdown(f"**{html.escape(_feature_label(row.get('feature')))}**", unsafe_allow_html=True)
        with top_right:
            st.markdown(_status_chip(row.get("status")), unsafe_allow_html=True)
        st.caption(_pattern_detail(row))
        st.markdown(html.escape(_text(row.get("explanation"), "No explanation is available.")), unsafe_allow_html=True)


def _render_followups(st: Any, service: Any, due: Sequence[Mapping[str, Any]]) -> None:
    st.markdown("### Follow-ups")
    st.markdown('<p class="life-map-section-copy">A small check-in can appear after a dated memory. There is at most one gentle follow-up per event.</p>', unsafe_allow_html=True)
    if not due:
        _empty_state(st, "No check-ins are due", "When a remembered dated event passes, MindMate may offer one gentle question here.", icon="♡")
        return
    for item in due:
        with st.container(border=True):
            left, right = st.columns([4, 1])
            with left:
                st.markdown(
                    f'<div class="life-map-followup"><div class="life-map-followup-question">{html.escape(_text(item.get("question"), "How did it go?"))}</div><div class="life-map-followup-meta">Due {_date_label(item.get("due_at"), "recently")} · {_event_type(item.get("event_type"))}</div></div>',
                    unsafe_allow_html=True,
                )
            with right:
                if st.button("Mark seen", key=f"life_followup_{int(item['id'])}", help="Dismiss this follow-up without changing the memory."):
                    service.mark_followup_notified(int(item["id"]))
                    st.rerun()


def _render_controls(st: Any, service: Any, events: Sequence[Mapping[str, Any]], on_memory_change: Optional[Any]) -> None:
    st.markdown("### Memory controls")
    st.markdown('<p class="life-map-section-copy">Review, correct, or remove individual memories. Deleting a memory also invalidates its dependent patterns, follow-ups, cached summaries, and context personalization.</p>', unsafe_allow_html=True)
    st.warning("Deleting a memory is permanent for this local Life Map and invalidates its dependent derived context.")
    if not events:
        _empty_state(st, "There are no memories to manage", "Your controls will appear here after you choose to save a supported fact.", icon="⌘")
        return
    for event in events:
        with st.container(border=True):
            left, right = st.columns([4, 1])
            with left:
                st.markdown(f"**{html.escape(_event_type(event.get('event_type')))}** · {html.escape(_text(event.get('description'), 'Untitled memory'))}")
                st.caption(f"Memory #{int(event['id'])} · {_confidence_label(event.get('confidence'))}")
            with right:
                if st.button("Delete", key=f"life_delete_{int(event['id'])}", help="Delete this memory and invalidate dependent context."):
                    service.delete_event(int(event["id"]))
                    if on_memory_change is not None:
                        on_memory_change()
                    st.rerun()


def render_life_map_page(service: Any, on_memory_change: Optional[Any] = None) -> None:
    """Render the Life Map without changing its consent or service semantics."""
    import streamlit as st

    _render_styles(st)
    if service is None:
        st.error("The local Life Map store is unavailable.")
        return

    if not _render_consent(st, service):
        _render_header(st, 0, 0, 0)
        return

    # These are the same service boundaries used by the previous screen. The
    # UI only arranges their results; storage and derivative rules stay local
    # to LifeMapService.
    events = service.memories()
    rows = service.patterns()
    due = service.due_followups()
    _render_header(st, len(events), len(due), len(rows))

    timeline, patterns, followups, controls = st.tabs(["Timeline", "Patterns", "Follow-ups", "Memory controls"])
    with timeline:
        _render_timeline(st, events, on_memory_change)
    with patterns:
        heading, action = st.columns([3, 1])
        with heading:
            st.markdown("### Patterns")
            st.markdown('<p class="life-map-section-copy">Patterns describe associations in your saved context and mood samples. They do not explain cause, and uncertainty is shown rather than hidden.</p>', unsafe_allow_html=True)
        with action:
            if st.button("Recompute patterns", key="life_map_recompute", help="Run the conservative local analysis again."):
                service.discover_patterns()
                st.rerun()
        if not rows:
            _empty_state(st, "No patterns yet", "Patterns need at least 12 valid, non-crisis mood samples and saved Life Map context.", icon="⌁")
        else:
            for row in rows:
                _render_pattern(st, row)
    with followups:
        _render_followups(st, service, due)
    with controls:
        # Read this independently, as the original controls surface did, so
        # the destructive-action list is always sourced from the service.
        _render_controls(st, service, service.memories(), on_memory_change)


__all__ = ["render_life_map_page"]
