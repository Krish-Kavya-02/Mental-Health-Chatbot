from pathlib import Path
from html.parser import HTMLParser

from ai_engine.home_page import home_markup
from ai_engine.navigation import PRIMARY_NAVIGATION
from scripts.sync_sidebar_icons import sidebar_sprite

ROOT = Path(__file__).resolve().parents[1]


def test_home_has_real_routes_and_no_fake_personal_metrics():
    markup = home_markup()
    for slug in ('chat', 'video-chat', 'journal', 'insights', 'twin', 'settings'):
        assert f'href="?nav={slug}" target="_self"' in markup
    assert '<details><summary>Try a gentle breathing pause</summary>' in markup
    assert 'Manage your privacy' in markup
    assert 'https://' not in markup
    assert 'streak' not in markup
    assert '/app/static/home-garden.svg' in markup


def test_video_sidebar_export_matches_chat_source_exactly():
    assert (ROOT / 'ai_engine/video_chat/web/sidebar-icons.svg').read_text(encoding='utf-8') == sidebar_sprite()
    page = (ROOT / 'ai_engine/video_chat/web/index.html').read_text(encoding='utf-8')

    class Sidebar(HTMLParser):
        def __init__(self):
            super().__init__()
            self.active = False
            self.links = []
            self.symbols = []
        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == 'nav':
                self.active = True
            if self.active and tag == 'a':
                self.links.append(attrs['data-nav'])
            if self.active and tag == 'use':
                self.symbols.append(attrs['href'])
        def handle_endtag(self, tag):
            if tag == 'nav':
                self.active = False

    sidebar = Sidebar()
    sidebar.feed(page)
    assert sidebar.links == [slug for _, slug, _ in PRIMARY_NAVIGATION]
    assert sidebar.symbols == ['/assets/sidebar-icons.svg#'+name for _, _, name in PRIMARY_NAVIGATION]
    assert '/assets/sidebar-icons.svg#brand' in page
    assert '/assets/sidebar-icons.svg#leaf' in page


def test_home_renders_shared_light_shell_without_models():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_string('''
import streamlit as st
from ai_engine.ui_theme import inject_css, render_sidebar_brand, render_navbar, render_privacy_badge
from ai_engine.home_page import render_home_page
from ai_engine.navigation import PRIMARY_NAVIGATION
st.set_page_config(layout="wide")
st.query_params["nav"] = "home"
inject_css()
with st.sidebar:
    render_sidebar_brand()
    render_navbar([label for label, _, _ in PRIMARY_NAVIGATION], "Home", {label:slug for label, slug, _ in PRIMARY_NAVIGATION})
    render_privacy_badge()
render_home_page()
''')
    app.run()
    assert not app.exception
    markup = '\n'.join([item.value for item in app.markdown] + [item.proto.body for item in app.get('html')])
    assert 'A lighter mind' in markup
    assert 'mm-home-choice' in markup
    assert '--mm-sidebar-width:218px' in markup
    assert 'mm-home-content' in markup
    assert 'linear-gradient(115deg,#eef2f9,#e4eaf5)' in markup
    assert 'MM_SCENE' not in markup
    assert '<nav class="mm-nav"' in markup
    assert len(app.chat_input) == 0
