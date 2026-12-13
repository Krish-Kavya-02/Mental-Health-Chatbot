"""Lightweight Home landing page; no model calls or personal-data writes."""
from __future__ import annotations

from html import escape
import streamlit as st
from ai_engine.icons import icon
from ai_engine.navigation import PRIMARY_NAVIGATION
from ai_engine.ui_theme import emit_html, greeting_title, _sync_greeting_to_device


def home_markup() -> str:
    cards = (
        ("journal", "book-open", "A moment to reflect", "Make room for your thoughts, one page at a time.", "Open Journal", "mint"),
        ("insights", "chart-column", "Notice the little things", "Explore the patterns in what you choose to share.", "Explore Insights", "blue"),
        ("twin", "brain", "Get to know your patterns", "Visit My Twin and review your journey at your own pace.", "Visit My Twin", "lilac"),
    )
    choices = "".join(
        f'<a class="mm-home-choice {color}" href="?nav={slug}" target="_self">'
        f'<span class="mm-home-choice-icon">{icon(ico, size=25)}</span>'
        f'<h3>{escape(title)}</h3><p>{escape(copy)}</p>'
        f'<span class="mm-home-card-link">{escape(action)}<span aria-hidden="true">↗</span></span></a>'
        for slug, ico, title, copy, action, color in cards
    )
    return (
        '<div class="mm-home-content">'
        '<header class="mm-home-header"><div><span class="mm-home-mobile-brand">MindMate</span>'
        '<p class="mm-home-eyebrow">A LITTLE SPACE FOR YOU</p>'
        f'<h1 class="mm-hello"><span class="mm-hello-text">{escape(greeting_title())}</span></h1>'
        '<p>It’s good to have you here. Let’s take today one small step at a time.</p></div>'
        f'<span class="mm-home-gentle-tag">{icon("leaf", size=18)} Your pace. Your choice.</span></header>'
        '<section class="mm-home-hero" aria-labelledby="home-hero-title"><div class="mm-home-hero-copy">'
        '<span class="mm-home-eyebrow">PAUSE. BREATHE. BEGIN AGAIN.</span>'
        '<h2 id="home-hero-title">A lighter mind<br>starts with a little space.</h2>'
        '<p>You don’t need the perfect words or a plan. Talk things through, reflect quietly, or simply take a breath.</p>'
        '<div class="mm-home-actions">'
        f'<a class="mm-home-primary" href="?nav=chat" target="_self">{icon("message-circle", size=20)}Let’s talk<span aria-hidden="true">→</span></a>'
        f'<a class="mm-home-secondary" href="?nav=video-chat" target="_self">{icon("video", size=20)}Start a video check-in</a>'
        '</div><span class="mm-home-no-pressure">No rush. Start wherever feels comfortable.</span></div>'
        '<img class="mm-home-garden" src="/app/static/home-garden.svg" alt="A peaceful illustrated corner with plants, a sunny window and a cup of tea"></section>'
        '<section class="mm-home-explore" aria-labelledby="home-explore-title">'
        '<div class="mm-home-section-heading"><h2 id="home-explore-title">What feels right today?</h2><p>There’s more than one way to check in with yourself.</p></div>'
        f'<div class="mm-home-choices">{choices}</div></section>'
        '<section class="mm-home-pause" aria-label="A gentle breathing pause">'
        f'<span class="mm-home-pause-icon">{icon("wind", size=27)}</span><div><h2>A little pause can be enough.</h2>'
        '<details><summary>Try a gentle breathing pause</summary><p>Let your shoulders soften. Breathe in comfortably, then let your breath out slowly. Repeat a few times, without forcing it. If focusing on breathing feels uncomfortable, notice your feet on the floor instead.</p></details></div>'
        '<span class="mm-home-pause-note">Nothing to achieve. Just a moment for you.</span></section>'
        f'<footer class="mm-home-footer">{icon("lock", size=15)}<span>You choose what to share and save. <a href="?nav=settings" target="_self">Manage your privacy</a>.</span>'
        '<span>Support, not a substitute for professional care.</span></footer></div>'
    )


def render_home_page() -> None:
    st.markdown('<div class="mm-home-top-spacer" aria-hidden="true"></div>', unsafe_allow_html=True)
    with st.container(key="mm_home_shell"):
        # Native HTML avoids Markdown adding nested heading links inside cards.
        st.html(home_markup())
    with st.container(key="mm_mobile_nav"):
        links = "".join(
            f'<a href="?nav={slug}" target="_self"' + (' aria-current="page"' if slug == 'home' else '')
            + f'>{icon(ico, size=20)}<span>{escape(label)}</span></a>'
            for label, slug, ico in PRIMARY_NAVIGATION
        )
        emit_html(f'<nav class="mm-mobile-nav" aria-label="Mobile navigation">{links}</nav>')
    _sync_greeting_to_device()
