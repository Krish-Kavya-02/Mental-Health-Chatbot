"""MindMate Streamlit theme — visual match to the moonlit glass mock."""

from __future__ import annotations

import html
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import quote

from ai_engine.dataset_preview import source_label
from ai_engine.icons import SIDEBAR_BRAND_MARKUP, icon, widget_icon_css

__all__ = [
    "inject_css",
    "emit_html",
    "render_topbar",
    "render_hero",
    "render_empty_chat",
    "render_sidebar_brand",
    "render_navbar",
    "navbar_html",
    "render_privacy_badge",
    "render_center_header",
    "render_thread",
    "lite_markdown",
    "greeting_title",
    "clock_label",
    "format_response_time",
    "message_html",
    "GREETING_SYNC_JS",
    "sync_chat_interactions",
    "grounding_card_html",
    "metric_counts",
    "render_metrics",
    "render_corpus_panel",
    "render_sample_card",
    "AFFIRMATIONS",
    "format_affirmation_title",
    "quote_rotation_start",
    "affirmation_rotator_html",
    "rotator_motion_css",
]

# Moon + hills + leaves, used as the left-rail night landscape.
_SIDEBAR_SCENE = """
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 260 920' preserveAspectRatio='xMidYMax slice'>
  <defs>
    <linearGradient id='sky' x1='0' y1='0' x2='0' y2='1'>
      <stop offset='0%' stop-color='#1b184a'/>
      <stop offset='42%' stop-color='#14173d'/>
      <stop offset='72%' stop-color='#0e1a30'/>
      <stop offset='100%' stop-color='#0a1c22'/>
    </linearGradient>
    <linearGradient id='leafA' x1='0' y1='0' x2='1' y2='1'>
      <stop offset='0%' stop-color='#2f6b4e'/>
      <stop offset='100%' stop-color='#163a2c'/>
    </linearGradient>
    <linearGradient id='leafB' x1='1' y1='0' x2='0' y2='1'>
      <stop offset='0%' stop-color='#3d8a62'/>
      <stop offset='100%' stop-color='#1b4a34'/>
    </linearGradient>
  </defs>
  <rect width='260' height='920' fill='url(#sky)'/>
  <g fill='#ffffff'>
    <circle cx='36' cy='70' r='1.1' opacity='0.45'/>
    <circle cx='88' cy='42' r='0.9' opacity='0.35'/>
    <circle cx='140' cy='96' r='1.2' opacity='0.4'/>
    <circle cx='210' cy='58' r='0.8' opacity='0.3'/>
    <circle cx='52' cy='150' r='0.7' opacity='0.28'/>
    <circle cx='176' cy='170' r='1' opacity='0.32'/>
    <circle cx='24' cy='230' r='0.8' opacity='0.25'/>
    <circle cx='230' cy='210' r='0.9' opacity='0.3'/>
  </g>
  <circle cx='188' cy='412' r='24' fill='#f6e7a6' opacity='0.95'/>
  <circle cx='200' cy='404' r='20' fill='#14173d'/>
  <path d='M0 548 C48 508 96 536 128 498 C168 452 198 478 260 448 L260 920 L0 920 Z' fill='#12183a' opacity='0.96'/>
  <path d='M0 628 C54 588 112 622 154 582 C196 546 228 574 260 552 L260 920 L0 920 Z' fill='#0d1730'/>
  <path d='M0 720 C70 660 120 680 160 640 C200 604 230 628 260 610 L260 920 L0 920 Z' fill='#0a1428' opacity='0.9'/>
  <path d='M-30 910 C10 740 78 700 48 910 Z' fill='url(#leafA)'/>
  <path d='M8 920 C70 700 150 690 92 920 Z' fill='url(#leafB)'/>
  <path d='M70 920 C140 730 210 750 150 920 Z' fill='#134030'/>
  <path d='M-10 920 C40 780 110 800 50 920 Z' fill='#0f2c22'/>
  <path d='M18 820 C40 760 72 758 58 838 C48 800 32 798 18 820 Z' fill='#1f5a3c' opacity='0.85'/>
  <path d='M86 860 C118 760 168 770 140 880 C126 820 102 818 86 860 Z' fill='#246848' opacity='0.8'/>
</svg>
""".replace("\n", " ").strip()

_AVATAR_BOT = (
    '<span class="mm-ava mm-ava-bot" aria-hidden="true">'
    '<svg viewBox="0 0 48 48">'
    '<path fill="#0f3d34" d="M28 8c9 10 11 22 1 34-12-8-14-22-1-34z"/>'
    '<path fill="#16624c" d="M20 10c11 7 15 20 6 32-13-6-15-21-6-32z"/>'
    '<path fill="#2f9d78" d="M24 12c8 8 9 18 1 28-10-6-11-18-1-28z"/>'
    "</svg></span>"
)

_AVATAR_USER = (
    '<span class="mm-ava mm-ava-user" aria-hidden="true">'
    '<svg viewBox="0 0 48 48" fill="none">'
    '<circle cx="24" cy="18" r="8" stroke="#c9d4f0" stroke-width="2.4"/>'
    '<path d="M10 40c2.4-8 8-12 14-12s11.6 4 14 12" stroke="#c9d4f0" '
    'stroke-width="2.4" stroke-linecap="round"/>'
    "</svg></span>"
)

THEME_CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Sora:wght@500;600;700&display=swap');

:root {
  --navy: #0b1024;
  --teal: #3ee0c8;
  --violet: #8b7cf6;
  --mint: #7dffd2;
  --text: #eef3ff;
  --muted: rgba(210, 220, 255, 0.64);
  --stroke: rgba(150, 170, 255, 0.18);
  --bot-bubble: #4a427c;
  --user-bubble: #1a6b66;
  --panel: rgba(10, 16, 36, 0.72);
  --focus: rgba(125, 255, 210, 0.82);
  --danger: #ffb4b4;
}

*, *::before, *::after { box-sizing: border-box; }

html, body, .stApp, [data-testid="stAppViewContainer"] {
  background:
    radial-gradient(920px 520px at 88% -8%, rgba(46, 214, 196, 0.28), transparent 46%),
    radial-gradient(760px 480px at 18% -6%, rgba(92, 74, 196, 0.32), transparent 50%),
    radial-gradient(640px 380px at 70% 8%, rgba(32, 120, 140, 0.16), transparent 55%),
    linear-gradient(180deg, #0e1430 0%, #0a1028 42%, #0b1520 100%) !important;
  color: var(--text);
  font-family: "Plus Jakarta Sans", "Segoe UI", sans-serif;
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
}

::selection { background: rgba(125, 255, 210, 0.28); color: #fff; }
:focus-visible {
  outline: 2px solid var(--focus) !important;
  outline-offset: 3px !important;
  box-shadow: 0 0 0 4px rgba(125, 255, 210, 0.14) !important;
}

[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, .stDeployButton { visibility: hidden; height: 0; }
.stAppDeployButton, [data-testid="stDecoration"] {
  display: none !important;
}
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {
  visibility: visible !important;
  opacity: 1 !important;
  z-index: 100000 !important;
}
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="collapsedControl"] button {
  width: 42px !important;
  height: 42px !important;
  min-width: 42px !important;
  border-radius: 14px !important;
  background: rgba(16, 22, 48, 0.92) !important;
  border: 1px solid rgba(125, 255, 210, 0.32) !important;
  color: #7dffd2 !important;
  box-shadow: 0 10px 24px rgba(0, 0, 0, 0.32) !important;
}
[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="collapsedControl"] svg {
  fill: #7dffd2 !important;
  stroke: #7dffd2 !important;
}

.block-container {
  padding-top: clamp(0.65rem, 1.8vw, 1.2rem) !important;
  padding-bottom: clamp(1rem, 2.5vw, 2rem) !important;
  padding-left: clamp(0.8rem, 2.2vw, 1.8rem) !important;
  padding-right: clamp(0.8rem, 2.2vw, 1.8rem) !important;
  max-width: 1560px;
}

section[data-testid="stSidebar"] {
  min-width: 252px !important;
  max-width: 272px !important;
  background-color: #12163a !important;
  background-image: url('MM_SCENE') !important;
  background-repeat: no-repeat !important;
  background-size: cover !important;
  background-position: bottom center !important;
  border-right: 1px solid rgba(255,255,255,0.06);
}
section[data-testid="stSidebar"] > div:first-child {
  background: linear-gradient(180deg, rgba(14,16,48,0.62) 0%, rgba(10,16,40,0.18) 38%, rgba(8,20,28,0.12) 100%);
  padding: 1.05rem 0.9rem 1.5rem !important;
}
section[data-testid="stSidebar"] .stRadio > label { display: none; }
section[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
section[data-testid="stSidebar"] input[type="radio"],
section[data-testid="stSidebar"] [data-baseweb="radio"] {
  display: none !important;
}
section[data-testid="stSidebar"] [role="radiogroup"] {
  display: flex; flex-direction: column; gap: 0.38rem;
  margin: 0.15rem 0 0.4rem;
}
section[data-testid="stSidebar"] [role="radiogroup"] label {
  display: flex !important;
  align-items: center !important;
  gap: 0.65rem !important;
  border-radius: 16px !important;
  padding: 0.72rem 0.9rem !important;
  color: rgba(230,236,255,0.78) !important;
  background: transparent !important;
  border: 0 !important;
  font-weight: 500 !important;
  font-size: 0.84rem !important;
  line-height: 1.25 !important;
  transition: 0.18s ease;
}
section[data-testid="stSidebar"] [role="radiogroup"] label::before {
  content: "";
  width: 16px; height: 16px; flex-shrink: 0;
  background: currentColor;
  -webkit-mask-position: center; -webkit-mask-repeat: no-repeat; -webkit-mask-size: contain;
  mask-position: center; mask-repeat: no-repeat; mask-size: contain;
}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
  background: rgba(255,255,255,0.06) !important;
  color: #fff !important;
}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: #5b52c4 !important;
  color: #fff !important;
  box-shadow: 0 10px 24px rgba(91, 82, 196, 0.32);
}

.mm-nav {
  display: flex;
  flex-direction: column;
  gap: 0.38rem;
  margin: 0.15rem 0 0.4rem;
}
.mm-nav a,
.mm-nav a:link,
.mm-nav a:visited {
  display: flex !important;
  align-items: center !important;
  gap: 0.65rem !important;
  border-radius: 16px !important;
  padding: 0.72rem 0.9rem !important;
  color: rgba(230,236,255,0.78) !important;
  background: transparent !important;
  border: 0 !important;
  font-weight: 500 !important;
  font-size: 0.84rem !important;
  line-height: 1.25 !important;
  text-decoration: none !important;
  transition: 0.18s ease;
  width: 100%;
  box-sizing: border-box;
  cursor: pointer;
}
.mm-nav a::before {
  content: "";
  width: 16px; height: 16px; flex-shrink: 0;
  background: currentColor;
  -webkit-mask-position: center; -webkit-mask-repeat: no-repeat; -webkit-mask-size: contain;
  mask-position: center; mask-repeat: no-repeat; mask-size: contain;
}
.mm-nav a:hover {
  background: rgba(255,255,255,0.06) !important;
  color: #fff !important;
}
.mm-nav a.is-active,
.mm-nav a[aria-current="page"] {
  background: #5b52c4 !important;
  color: #fff !important;
  box-shadow: 0 10px 24px rgba(91, 82, 196, 0.32);
}

.mm-brand { display:flex; gap:0.7rem; align-items:center; margin: 0.15rem 0 1.15rem; }
.mm-logo { width:42px; height:42px; flex-shrink:0; filter: drop-shadow(0 6px 14px rgba(62,224,200,0.35)); }
.mm-brand h1 { font-family:"Sora",sans-serif !important; font-size:1.28rem !important; margin:0 !important; color:#fff !important; font-weight:700 !important; }
.mm-brand p { margin:0.12rem 0 0; color:#9aa6d8; font-size:0.74rem; }

.mm-side-card {
  margin-top: clamp(3rem, 17vh, 7.5rem);
  padding: 1.15rem 1.05rem 1.2rem;
  border-radius: 22px;
  background: rgba(16, 24, 46, 0.48);
  border: 1px solid rgba(180, 210, 255, 0.16);
  backdrop-filter: blur(16px);
  position: relative;
  overflow: hidden;
}
.mm-side-card .leaf { color:#7dffd2; margin-bottom:0.45rem; display:inline-flex; }
.mm-side-card .leaf .mm-ico { width:18px; height:18px; }
.mm-ico { display:inline-block; vertical-align:-0.15em; flex-shrink:0; }
.mm-side-card b {
  display:block; color:#fff; font-family:"Sora",sans-serif;
  font-size:1.05rem; font-weight:500; line-height:1.35; margin-bottom:0.35rem;
}
.mm-side-card span { color: rgba(210,230,255,0.72); font-size:0.86rem; }
.mm-rotator {
  position: relative;
  overflow: hidden;
  perspective: 640px;
}
.mm-rotator-title { min-height: 2.7em; }
.mm-rotator-hint { min-height: 1.35em; }
.mm-side-card .mm-rotator-title { min-height: 2.85em; margin-bottom: 0.2rem; }
.mm-note .mm-rotator-title { min-height: 3.55em; margin: 0.35rem 0 0.55rem; }
.mm-note .mm-rotator-title .mm-q {
  margin: 0;
  max-width: 14rem;
  font-family: "Sora", sans-serif;
  font-size: 1.32rem;
  line-height: 1.32;
  font-weight: 500;
  color: #fff;
}
.mm-q {
  position: absolute;
  left: 0;
  right: 0;
  top: 0;
  opacity: 0;
  animation-name: mmQFade;
  animation-timing-function: ease;
  animation-iteration-count: infinite;
  animation-fill-mode: both;
  backface-visibility: hidden;
}
.mm-side-card:hover .mm-q,
.mm-note:hover .mm-q {
  animation-play-state: paused;
}
@media (prefers-reduced-motion: reduce) {
  .mm-q {
    animation: none !important;
    opacity: 0;
  }
  .mm-rotator > .mm-q:first-child {
    position: relative;
    opacity: 1;
    transform: none;
  }
}

.mm-head { display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; margin: 0.1rem 0 0.95rem; }
.mm-hello { font-family:"Sora",sans-serif; font-size:1.85rem; margin:0; color:#fff; letter-spacing:-0.03em; font-weight:700; display:flex; align-items:center; gap:0.55rem; }
.mm-hello-ico { display:none; color:#7dffd2; line-height:0; }
.mm-hello.is-morning .mm-g-sun,
.mm-hello.is-afternoon .mm-g-cloud-sun,
.mm-hello.is-evening .mm-g-moon { display:inline-flex; }
.mm-hello-ico .mm-ico { width:1.15em; height:1.15em; }
.mm-sub { margin:0.38rem 0 0; color:#b7c0ea; font-size:0.98rem; }
.mm-head-right { display:flex; align-items:center; gap:0.7rem; }
.mm-badge {
  display:inline-flex; align-items:center; gap:0.45rem;
  padding:0.48rem 0.95rem; border-radius:999px;
  background: rgba(14, 36, 42, 0.62); border: 1px solid rgba(62,224,200,0.3);
  color: #c8fff4; font-size:0.8rem; font-weight:600;
}
.mm-badge i {
  width:8px; height:8px; border-radius:50%; background:#3ee0c8;
  box-shadow: 0 0 10px rgba(62,224,200,0.8); display:inline-block;
}
.mm-profile {
  width:40px; height:40px; border-radius:50%;
  background: linear-gradient(180deg, #3a4668, #2a334c);
  border: 1px solid rgba(255,255,255,0.12);
  display:inline-flex; align-items:center; justify-content:center;
}
.mm-profile svg { width:18px; height:18px; }

.mm-head-right { flex-wrap: wrap; justify-content: flex-end; }
.mm-live-clock { white-space: nowrap; }

div[data-testid="stHorizontalBlock"]:has(.mm-panel-anchor) > div[data-testid="stColumn"]:first-child,
div[data-testid="stHorizontalBlock"]:has(.mm-panel-anchor) > div[data-testid="column"]:first-child {
  background: var(--panel);
  border: 1px solid rgba(120,140,220,0.15);
  border-radius: 28px;
  padding: 1.05rem 1.15rem 0.65rem !important;
  box-shadow: 0 24px 60px rgba(0,0,0,0.28);
  backdrop-filter: blur(18px);
  min-height: min(68vh, 860px);
}
div[data-testid="stHorizontalBlock"]:has(.mm-panel-anchor) > div[data-testid="stColumn"]:first-child > div,
div[data-testid="stHorizontalBlock"]:has(.mm-panel-anchor) > div[data-testid="column"]:first-child > div {
  gap: 0.35rem !important;
}

/* Pin the right twin rail; it keeps its own scroll while chat grows. */
div[data-testid="stHorizontalBlock"]:has(.mm-rail-anchor) {
  align-items: flex-start !important;
}
div[data-testid="stColumn"]:has(.mm-rail-anchor),
div[data-testid="column"]:has(.mm-rail-anchor) {
  position: sticky !important;
  top: 0.7rem;
  align-self: flex-start !important;
  max-height: calc(100vh - 1.4rem);
  overflow-x: hidden;
  overflow-y: auto !important;
  overscroll-behavior: contain;
  padding-right: 0.2rem !important;
  padding-bottom: 0.35rem !important;
  z-index: 3;
  scrollbar-width: thin;
  scrollbar-color: rgba(125, 255, 210, 0.38) transparent;
}
div[data-testid="stColumn"]:has(.mm-rail-anchor) > div,
div[data-testid="column"]:has(.mm-rail-anchor) > div {
  min-height: 0;
}
div[data-testid="stColumn"]:has(.mm-rail-anchor)::-webkit-scrollbar,
div[data-testid="column"]:has(.mm-rail-anchor)::-webkit-scrollbar {
  width: 6px;
}
div[data-testid="stColumn"]:has(.mm-rail-anchor)::-webkit-scrollbar-track,
div[data-testid="column"]:has(.mm-rail-anchor)::-webkit-scrollbar-track {
  background: transparent;
}
div[data-testid="stColumn"]:has(.mm-rail-anchor)::-webkit-scrollbar-thumb,
div[data-testid="column"]:has(.mm-rail-anchor)::-webkit-scrollbar-thumb {
  background: rgba(125, 255, 210, 0.35);
  border-radius: 99px;
}
div[data-testid="stColumn"]:has(.mm-rail-anchor)::-webkit-scrollbar-thumb:hover,
div[data-testid="column"]:has(.mm-rail-anchor)::-webkit-scrollbar-thumb:hover {
  background: rgba(125, 255, 210, 0.55);
}

.mm-welcome { padding: 1.6rem 0.5rem 1.3rem; animation: rise .45s ease; }
.mm-welcome h2 { font-family:"Sora",sans-serif; font-size:1.4rem; margin:0 0 0.4rem; color:#fff; }
.mm-welcome p { margin:0; color:var(--muted); line-height:1.55; max-width:32rem; }
.mm-empty-state {
  padding: clamp(0.2rem, 1.5vw, 1rem) 0 clamp(0.5rem, 2vw, 1.4rem);
}
.mm-empty-state .mm-welcome {
  padding: 0.9rem 0.5rem 0.45rem;
}
.mm-empty-state .mm-welcome h2 { font-size: clamp(1.2rem, 2vw, 1.45rem); }
.mm-empty-state .mm-welcome p { font-size: 0.9rem; }

@keyframes rise { from { opacity:0; transform: translateY(10px);} to { opacity:1; transform:none;} }

.mm-msg {
  display: flex;
  gap: 0.7rem;
  align-items: flex-start;
  margin: 0.85rem 0 0.7rem;
  animation: rise .35s ease;
}
.mm-msg[role="article"] { contain: content; }
.mm-msg-user { justify-content: flex-end; }
.mm-msg-col { display: flex; flex-direction: column; max-width: min(78%, 36rem); }
.mm-msg-user .mm-msg-col { align-items: flex-end; }
.mm-msg-meta {
  display: flex; gap: 0.45rem; align-items: baseline;
  margin: 0 0.15rem 0.32rem;
  font-size: 0.78rem;
}
.mm-msg-user .mm-msg-meta { justify-content: flex-end; }
.mm-msg-meta .who { color: #f2f4ff; font-weight: 600; }
.mm-msg-meta .when { color: #8b95c2; font-size: 0.72rem; }
.mm-msg-meta .mm-latency {
  color: #7dffd2;
  font-size: 0.7rem;
  font-weight: 600;
}
.mm-msg-meta .mm-latency::before {
  content: "·";
  color: #8b95c2;
  margin-right: 0.35rem;
  font-weight: 500;
}
.mm-live-clock {
  color: #9aa6d8;
  font-size: 0.82rem;
  font-weight: 600;
  letter-spacing: 0.01em;
  min-width: 4.6rem;
  text-align: right;
}
.mm-bubble {
  padding: 0.88rem 1.08rem;
  border-radius: 18px;
  line-height: 1.55;
  font-size: 0.95rem;
  box-shadow: 0 10px 24px rgba(12, 10, 40, 0.22);
  overflow-wrap: anywhere;
  word-break: break-word;
}
.mm-bubble-bot { background: var(--bot-bubble); color: #f2f0ff; border-bottom-left-radius: 8px; }
.mm-bubble-user { background: var(--user-bubble); color: #e9fffb; border-bottom-right-radius: 8px; }
.mm-ava {
  width: 40px; height: 40px; border-radius: 50%;
  display: inline-flex; align-items: center; justify-content: center;
  flex-shrink: 0; overflow: hidden;
}
.mm-ava svg { width: 22px; height: 22px; }
.mm-ava-bot {
  background: radial-gradient(circle at 35% 30%, #d8fff4, #7ee8d4 42%, #5eead4);
}
.mm-ava-user {
  background: linear-gradient(180deg, #4a5678, #323a55);
  border: 1px solid rgba(255,255,255,0.12);
}

.mm-ground {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.85rem;
  margin: 0;
  padding: 0.2rem 0.15rem;
  border-radius: 18px;
  background: transparent;
  border: 0;
}
.mm-ground-left { display: flex; align-items: center; gap: 0.8rem; min-width: 0; }
.mm-ground .ico {
  width: 42px; height: 42px; border-radius: 50%; flex-shrink: 0;
  background: radial-gradient(circle at 35% 30%, #c8fff0, #2dd4bf);
  display: flex; align-items: center; justify-content: center;
}
.mm-ground .ico svg { width: 22px; height: 22px; }
.mm-ground b { color: #fff; display: block; font-size: 0.95rem; font-weight: 600; }
.mm-ground span { color: #b7b4d8; font-size: 0.78rem; }
.mm-breathe {
  margin: 0.35rem 0 0.55rem 3.05rem;
  padding: 0.75rem 0.95rem;
  border-radius: 14px;
  background: rgba(62, 224, 200, 0.08);
  border: 1px solid rgba(62, 224, 200, 0.18);
  color: #d7fff4;
  font-size: 0.88rem;
  line-height: 1.5;
}

div[data-testid="stHorizontalBlock"]:has(.mm-try-anchor):not(:has(div[data-testid="stHorizontalBlock"])) {
  background: #2a2756;
  border: 1px solid rgba(140, 130, 220, 0.22);
  border-radius: 18px;
  margin: 0.15rem 0 0.35rem 3.05rem !important;
  padding: 0.55rem 0.7rem 0.55rem 0.45rem;
  align-items: center;
}
div[data-testid="stHorizontalBlock"]:has(.mm-try-anchor):not(:has(div[data-testid="stHorizontalBlock"])) [data-testid="stButton"] button {
  background: #3d396e !important;
  color: #f2f0ff !important;
  border: 0 !important;
  border-radius: 999px !important;
  font-weight: 600 !important;
  min-height: 40px !important;
  box-shadow: none !important;
}
div[data-testid="stHorizontalBlock"]:has(.mm-try-anchor):not(:has(div[data-testid="stHorizontalBlock"])) [data-testid="stButton"] button:hover {
  background: #4b4690 !important;
  color: #fff !important;
}

div[data-testid="stHorizontalBlock"]:has(.mm-actions-anchor):not(:has(div[data-testid="stHorizontalBlock"])) [data-testid="stButton"] button {
  background: transparent !important;
  border: 0 !important;
  color: #8b93c4 !important;
  min-height: 34px !important;
  box-shadow: none !important;
  font-size: 1.05rem !important;
  padding: 0.1rem 0.4rem !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
}
div[data-testid="stHorizontalBlock"]:has(.mm-actions-anchor):not(:has(div[data-testid="stHorizontalBlock"])) [data-testid="stButton"] button > * {
  display: none !important;
}
div[data-testid="stHorizontalBlock"]:has(.mm-actions-anchor):not(:has(div[data-testid="stHorizontalBlock"])) [data-testid="stButton"] button::before {
  content: ""; width: 16px; height: 16px; min-width: 16px; min-height: 16px;
  display: block; flex-shrink: 0;
  background-color: currentColor; background: currentColor;
  -webkit-mask-position: center; -webkit-mask-repeat: no-repeat; -webkit-mask-size: contain;
  mask-position: center; mask-repeat: no-repeat; mask-size: contain;
}
div[data-testid="stHorizontalBlock"]:has(.mm-actions-anchor):not(:has(div[data-testid="stHorizontalBlock"])) [data-testid="stButton"] button:hover {
  color: #7dffd2 !important;
  background: rgba(255,255,255,0.04) !important;
}
div[data-testid="stHorizontalBlock"]:has(.mm-actions-anchor):not(:has(div[data-testid="stHorizontalBlock"])) {
  margin-left: 2.4rem !important;
  margin-bottom: 0.35rem !important;
}

.mm-card {
  background: rgba(16, 22, 48, 0.72);
  border: 1px solid rgba(130,150,230,0.16);
  border-radius: 22px;
  padding: 1.05rem 1.1rem 1.1rem;
  backdrop-filter: blur(16px);
  margin-bottom: 0.85rem;
  animation: rise .45s ease;
}
.mm-card[aria-busy="true"] { opacity: 0.78; }
.mm-card h3 { font-family:"Sora",sans-serif; font-size:0.95rem; margin:0; color:#fff; font-weight: 600; }
.mm-card .hint { color:#9aa6d0; font-size:0.74rem; line-height:1.45; margin: 0.55rem 0 0; }
.mm-card a { color:#7dffd2; font-weight:600; text-decoration:none; }
.mm-card a:hover { color:#c8fff4; text-decoration:underline; text-underline-offset:3px; }
.mm-card-top { display:flex; justify-content:space-between; align-items:center; gap: 0.6rem; margin-bottom: 0.85rem; }
.mm-card-top .mm-link { color: #9aa6d8; font-size: 0.78rem; font-weight: 600; white-space: nowrap; }
.mm-card-link { color: #9aa6d8; font-size: 0.74rem; font-weight: 600; white-space: nowrap; }
.mm-kicker { display: inline-flex; align-items: center; gap: 0.4rem; }
.mm-kicker .mm-ico { width: 16px; height: 16px; color: #7dffd2; }

.mm-arm { margin: 0.78rem 0; }
.mm-arm .row { display:flex; justify-content:space-between; align-items:center; font-size:0.86rem; margin-bottom:0.28rem; color:#eef3ff; }
.mm-arm .lab { display: inline-flex; align-items: center; gap: 0.5rem; }
.mm-pct { color: #c5cbe8; font-size: 0.8rem; font-weight: 600; }
.mm-arm-short { color:#c5cbe8; font-size:0.78rem; margin:0.28rem 0 0; }
.mm-arm-note { color:#8b95c2; font-size:0.72rem; margin:0.12rem 0 0; }
.mm-spark-empty {
  color:#8b95c2; font-size:0.8rem; padding:1.1rem 0.2rem 0.4rem; line-height:1.45;
}
.mm-chart-wrap { display:flex; gap:0.55rem; align-items:stretch; margin-top:0.2rem; }
.mm-chart-axis {
  display:flex; flex-direction:column; justify-content:space-between;
  color:#7b86b4; font-size:0.62rem; padding:0.35rem 0; min-width:3.1rem; text-align:right;
}
.mm-journey-row {
  display:grid; grid-template-columns: 7.5rem 1fr auto;
  gap:0.55rem; align-items:baseline;
  padding:0.45rem 0; border-bottom:1px solid rgba(255,255,255,0.06);
  font-size:0.82rem;
}
.mm-journey-style { color:#fff; font-weight:600; }
.mm-journey-detail { color:#c5cbe8; }
.mm-journey-when { color:#7b86b4; font-size:0.72rem; white-space:nowrap; }
.mm-dotico {
  width: 26px; height: 26px; border-radius: 50%;
  display: inline-flex; align-items: center; justify-content: center;
  flex-shrink: 0;
}
.mm-dotico .mm-ico { width: 14px; height: 14px; }
.mm-bar { height: 7px; border-radius: 99px; background: rgba(255,255,255,0.08); overflow: hidden; }
.mm-bar i { display: block; height: 100%; border-radius: 99px; }

.mm-mood-row { display: flex; align-items: center; gap: 0.75rem; margin: 0.15rem 0 0.35rem; }
.mm-mood-face {
  width: 42px; height: 42px; border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  background: rgba(255,255,255,0.04);
  flex-shrink: 0; color: #7dffd2;
}
.mm-mood-face.heavy {
  color: #f87171;
  background: rgba(248, 113, 113, 0.12);
}
.mm-mood-face .mm-ico { width: 22px; height: 22px; }
.mm-mood-big { font-family:"Sora",sans-serif; font-size:1.18rem; color:#fff; margin:0; font-weight: 600; }
.mm-mood-sub { color: #9aa6d0; font-size: 0.74rem; margin-top: 0.12rem; }
.mm-delta { color: #7dffd2; font-weight: 700; margin-left: auto; font-size: 0.92rem; display: inline-flex; align-items: center; gap: 0.25rem; }
.mm-delta.down { color: #f0a3a3; }
.mm-delta .mm-ico { width: 14px; height: 14px; }
.mm-spark { margin-top: 0.15rem; }

.mm-note {
  background: linear-gradient(160deg, rgba(20, 90, 88, 0.42), rgba(12, 28, 48, 0.72));
  border: 1px solid rgba(62,224,200,0.18);
  min-height: 176px;
  position: relative;
  overflow: hidden;
}
.mm-note .mm-rule {
  width: 28px; height: 2px; border-radius: 99px; background: #3ee0c8; margin: 0 0 0.7rem;
}
.mm-note .hint { margin: 0; color: rgba(210,230,255,0.72); }
.mm-note-leaf {
  position: absolute; right: -8px; bottom: -18px; width: 150px; height: 150px; opacity: 0.72;
  pointer-events: none;
}

.mm-lock { color:#8b95c2; font-size:0.74rem; margin:0.55rem 0 0.15rem; text-align:center; display:flex; align-items:center; justify-content:center; gap:0.4rem; }
.mm-lock .mm-ico { width:13px; height:13px; }

div[data-testid="stForm"] {
  background: #141830 !important;
  border: 1px solid rgba(140,160,230,0.22) !important;
  border-radius: 24px !important;
  padding: 0.55rem 0.8rem 0.5rem !important;
  margin-top: 0.55rem !important;
  transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
div[data-testid="stForm"]:focus-within {
  border-color: rgba(125, 255, 210, 0.42) !important;
  box-shadow: 0 0 0 3px rgba(125, 255, 210, 0.08), 0 18px 40px rgba(0, 0, 0, 0.2) !important;
}
div[data-testid="stForm"] [data-testid="stTextArea"] textarea {
  background: transparent !important;
  color: #e8eeff !important;
  caret-color: #7dffd2;
  font-size: 1.02rem !important;
  line-height: 1.5 !important;
  border: 0 !important;
  box-shadow: none !important;
}
div[data-testid="stForm"] [data-testid="stTextArea"] > div,
div[data-testid="stForm"] [data-testid="stTextArea"] [data-baseweb="textarea"] {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}
div[data-testid="stForm"] [data-testid="stFormSubmitButton"] {
  display: flex !important;
  justify-content: center !important;
}
div[data-testid="stForm"] [data-testid="stFormSubmitButton"] button {
  width: 44px !important;
  min-width: 44px !important;
  max-width: 44px !important;
  height: 44px !important;
  min-height: 44px !important;
  padding: 0 !important;
  border-radius: 50% !important;
  background: transparent !important;
  border: 1px solid rgba(255,255,255,0.08) !important;
  color: #c9d0ee !important;
  font-size: 0 !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  position: relative !important;
  overflow: hidden !important;
}
div[data-testid="stForm"] [data-testid="stFormSubmitButton"] button p,
div[data-testid="stForm"] [data-testid="stFormSubmitButton"] button [data-testid="stMarkdownContainer"] {
  position: absolute !important;
  width: 0 !important;
  height: 0 !important;
  overflow: hidden !important;
  font-size: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
  opacity: 0 !important;
}
div[data-testid="stForm"] [data-testid="stFormSubmitButton"] button [data-testid="stIconMaterial"] {
  font-size: 20px !important;
  width: 20px !important;
  height: 20px !important;
  line-height: 1 !important;
  color: inherit !important;
  flex-shrink: 0 !important;
  display: inline-flex !important;
  visibility: visible !important;
  opacity: 1 !important;
}
div[data-testid="stForm"] [data-testid="stFormSubmitButton"] button:hover {
  border-color: rgba(125,255,210,0.35) !important;
  color: #7dffd2 !important;
  box-shadow: none;
}
.st-key-mm_composer_send button,
div[data-testid="stForm"] [data-testid="stColumn"]:last-child [data-testid="stFormSubmitButton"] button,
div[data-testid="stForm"] [data-testid="column"]:last-child [data-testid="stFormSubmitButton"] button {
  width: 44px !important;
  min-width: 44px !important;
  height: 44px !important;
  border-radius: 50% !important;
  background: #3ee0c8 !important;
  color: #06241e !important;
  border: 0 !important;
  font-weight: 700 !important;
  box-shadow: 0 8px 20px rgba(62,224,200,0.32) !important;
  padding: 0 !important;
}
.st-key-mm_composer_send button:hover {
  background: #7dffd2 !important;
  color: #06241e !important;
  border: 0 !important;
}

div[data-testid="stButton"] button {
  border-radius: 16px;
  border: 1px solid var(--stroke);
  background: rgba(255,255,255,0.04);
  color: var(--text);
  min-height: 40px;
  font-weight: 600;
  transition: background 0.2s ease, border-color 0.2s ease, color 0.2s ease, box-shadow 0.2s ease, transform 0.2s ease;
}
div[data-testid="stButton"] button:hover {
  border-color: var(--teal);
  color: var(--teal);
  box-shadow: 0 0 16px rgba(62,224,200,0.18);
  transform: translateY(-1px);
}
div[data-testid="stButton"] button:active { transform: translateY(0); }
div[data-testid="stButton"] button:disabled {
  opacity: 0.48;
  cursor: not-allowed;
  transform: none;
  box-shadow: none;
}
div[data-testid="stButton"] button[kind="primary"],
div[data-testid="stFormSubmitButton"] button[kind="primary"],
.st-key-video_start button,
.st-key-video_turn_form button {
  background: var(--teal) !important;
  border-color: transparent !important;
  color: #06241e !important;
  box-shadow: 0 10px 24px rgba(62,224,200,0.2) !important;
}
div[data-testid="stButton"] button[kind="primary"]:hover,
div[data-testid="stFormSubmitButton"] button[kind="primary"]:hover,
.st-key-video_start button:hover,
.st-key-video_turn_form button:hover {
  background: var(--mint) !important;
  color: #06241e !important;
}

/* Streamlit alerts remain native components, but read as calm status cards. */
[data-testid="stAlert"] {
  border-radius: 16px !important;
  border: 1px solid rgba(150, 170, 255, 0.18) !important;
  background: rgba(16, 22, 48, 0.66) !important;
  color: var(--text) !important;
  padding: 0.85rem 1rem !important;
}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p { line-height: 1.5; }
[data-testid="stAlert"] svg { flex-shrink: 0; }
[data-testid="stAlert"] [data-testid="stAlertContentError"] { color: var(--danger); }

.stSpinner > div { color: var(--teal) !important; }

[data-testid="stChatMessage"] { background: transparent !important; animation: rise .35s ease; }
[data-testid="stChatMessage"] [data-testid="stChatMessageContent"] {
  background: var(--bot-bubble);
  border: 0;
  border-radius: 18px;
  padding: 0.9rem 1.05rem;
  color: #f2f0ff;
  box-shadow: 0 10px 24px rgba(20, 12, 50, 0.25);
  max-width: min(78%, 34rem);
  width: fit-content !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  flex-direction: row-reverse !important;
  justify-content: flex-start !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
  background: var(--user-bubble);
  color: #e9fffb;
  margin-left: auto;
}

/* Streamlit tabs should feel like part of the same calm glass surface rather
   than inheriting the browser's default red accent. */
[data-testid="stTabs"] [role="tablist"] {
  gap: 0.35rem;
  border-bottom: 1px solid rgba(150,170,255,0.16);
}
[data-testid="stTabs"] [role="tab"] {
  color: #9da8d2 !important;
  border-radius: 12px 12px 0 0 !important;
  padding: 0.65rem 0.85rem !important;
  font-weight: 600 !important;
  transition: color .18s ease, background .18s ease;
}
[data-testid="stTabs"] [role="tab"]:hover {
  color: #eef3ff !important;
  background: rgba(255,255,255,0.04) !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
  color: #7dffd2 !important;
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
  background: #3ee0c8 !important;
  height: 2px !important;
  border-radius: 999px;
}
[data-testid="stTabs"] [data-baseweb="tab-border"] {
  background: rgba(150,170,255,0.16) !important;
}

div[data-testid="stMarkdownContainer"] p,
div[data-testid="stMarkdownContainer"] h1,
div[data-testid="stMarkdownContainer"] h2,
div[data-testid="stMarkdownContainer"] h3,
div[data-testid="stMarkdownContainer"] h4 {
  color: inherit;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { margin-bottom: 0; }
iframe[height="0"], iframe[height="1"] {
  position: absolute !important;
  width: 0 !important;
  min-height: 0 !important;
  height: 0 !important;
  border: 0 !important;
  overflow: hidden !important;
  pointer-events: none !important;
  opacity: 0 !important;
}

@media (max-width: 1100px) {
  .mm-hello { font-size: 1.35rem; }
  .mm-ground, .mm-breathe { margin-left: 0; }
  div[data-testid="stColumn"]:has(.mm-rail-anchor),
  div[data-testid="column"]:has(.mm-rail-anchor) {
    position: static !important;
    max-height: none;
    overflow: visible !important;
  }
}

@media (max-width: 760px) {
  .block-container { padding-top: 0.5rem !important; }
  /* Keep the navigation usable without stealing the entire phone viewport.
     Streamlit normally reserves sidebar width even when the screen is narrow;
     overlaying it lets the content stay full-width and the native collapse
     control remains the single source of truth for opening/closing it. */
  section[data-testid="stSidebar"] {
    position: fixed !important;
    inset: 0 auto 0 0 !important;
    z-index: 1000 !important;
    width: min(280px, 86vw) !important;
    min-width: min(280px, 86vw) !important;
    max-width: min(280px, 86vw) !important;
    box-shadow: 18px 0 48px rgba(0,0,0,0.34);
  }
  [data-testid="stAppViewContainer"] > .main { margin-left: 0 !important; }
  section[data-testid="stSidebar"] > div:first-child { padding: 0.85rem 0.75rem 1.2rem !important; }
  .mm-side-card { margin-top: 2.4rem; }
  .mm-head { align-items: stretch; flex-direction: column; gap: 0.65rem; margin-bottom: 0.75rem; }
  .mm-hello { font-size: 1.45rem; }
  .mm-sub { font-size: 0.88rem; max-width: 34rem; }
  .mm-head-right { justify-content: flex-start; gap: 0.5rem; }
  .mm-live-clock { margin-right: auto; }
  div[data-testid="stHorizontalBlock"]:has(.mm-panel-anchor) > div[data-testid="stColumn"]:first-child,
  div[data-testid="stHorizontalBlock"]:has(.mm-panel-anchor) > div[data-testid="column"]:first-child {
    border-radius: 20px;
    padding: 0.8rem 0.75rem 0.55rem !important;
    min-height: 0;
  }
  .mm-msg-col { max-width: calc(100% - 2.8rem); }
  .mm-bubble { padding: 0.78rem 0.9rem; font-size: 0.9rem; }
  .mm-ava { width: 34px; height: 34px; }
  .mm-ava svg { width: 19px; height: 19px; }
  .mm-ground { align-items: flex-start; }
  .mm-ground .ico { width: 36px; height: 36px; }
  .mm-ground b { font-size: 0.88rem; }
  .mm-ground span { font-size: 0.73rem; }
  .mm-breathe { margin-left: 0; font-size: 0.82rem; }
  div[data-testid="stForm"] { border-radius: 19px !important; padding: 0.45rem 0.65rem !important; }
  div[data-testid="stForm"] [data-testid="stTextArea"] textarea { font-size: 0.95rem !important; }
  .mm-lock { font-size: 0.68rem; }
  .mm-journey-row { grid-template-columns: 1fr auto; }
  .mm-journey-detail { grid-column: 1 / -1; }
  [data-testid="stTabs"] [role="tab"] { padding-left: 0.55rem !important; padding-right: 0.55rem !important; }
}

@media (max-width: 480px) {
  .mm-badge { padding: 0.4rem 0.7rem; font-size: 0.72rem; }
  .mm-profile { width: 36px; height: 36px; }
  .mm-msg { gap: 0.45rem; }
  .mm-msg-meta { font-size: 0.7rem; }
  .mm-msg-meta .when, .mm-msg-meta .mm-latency { font-size: 0.64rem; }
  .mm-actions-anchor { display: none; }
  .mm-empty-state .mm-welcome { padding-left: 0.15rem; padding-right: 0.15rem; }
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.001ms !important;
    animation-iteration-count: 1 !important;
    scroll-behavior: auto !important;
    transition-duration: 0.001ms !important;
  }
}
"""

# The chat page follows the light reference surface while legacy pages keep
# their existing selectors.  These rules are appended after THEME_CSS so the
# shared shell can be reused without maintaining a second stylesheet.
CHAT_THEME_CSS = r"""
:root {
  --chat-navy: #1b2748;
  --chat-secondary: #5f6b85;
  --chat-muted: #76829b;
  --chat-indigo: #5f76b6;
  --chat-pill: #dce4f3;
  --chat-green: #3fcb86;
  --chat-bg: #e9eef7;
  --chat-border: rgba(156, 171, 201, .38);
  --chat-shadow: 0 24px 60px rgba(75, 97, 142, .15);
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
  background: linear-gradient(135deg, #eef2f9 0%, #e4eaf5 100%) !important;
  color: var(--chat-navy) !important;
  font-family: Inter, "Segoe UI", sans-serif !important;
}
[data-testid="stHeader"] { background: transparent !important; }
.block-container {
  max-width: 1680px !important;
  padding: 1rem clamp(.8rem, 2vw, 2.1rem) 1.5rem !important;
}
section[data-testid="stSidebar"] {
  min-width: 242px !important; max-width: 242px !important;
  background: rgba(241, 245, 252, .86) !important;
  border-right: 1px solid rgba(180, 193, 216, .35) !important;
  box-shadow: 10px 0 36px rgba(108, 130, 169, .06) !important;
  color: var(--chat-navy) !important;
}
section[data-testid="stSidebar"] > div:first-child {
  background: transparent !important;
  padding: 1.15rem .95rem 1rem !important;
}
.mm-brand { margin: .1rem .35rem 2rem !important; gap: .72rem !important; }
.mm-logo { width: 42px !important; height: 42px !important; filter: none !important; }
.mm-brand h1 { color: var(--chat-navy) !important; font: 700 1.25rem/1 Inter, sans-serif !important; letter-spacing: -.04em !important; }
.mm-brand p { display: none !important; }
.mm-nav { gap: .34rem !important; margin: 0 !important; }
.mm-nav a, .mm-nav a:link, .mm-nav a:visited {
  min-height: 47px !important; padding: .78rem .85rem !important; border-radius: 13px !important;
  color: var(--chat-navy) !important; font-size: .92rem !important; font-weight: 500 !important;
}
.mm-nav a::before { width: 20px !important; height: 20px !important; opacity: .84; }
.mm-nav a:hover { background: rgba(220, 228, 243, .72) !important; color: var(--chat-navy) !important; }
.mm-nav a.is-active, .mm-nav a[aria-current="page"] {
  background: var(--chat-pill) !important; color: var(--chat-navy) !important;
  box-shadow: none !important; font-weight: 600 !important;
}
.mm-side-card {
  margin: auto .15rem 0 !important; padding: 1.25rem 1.1rem !important; min-height: 150px;
  border: 1px solid rgba(194, 205, 224, .62) !important; border-radius: 20px !important;
  background: rgba(255,255,255,.58) !important; box-shadow: 0 13px 28px rgba(93, 113, 151, .08) !important;
}
.mm-side-card .leaf { color: #48b984 !important; }
.mm-side-card b { color: var(--chat-navy) !important; font-size: 1rem !important; }
.mm-side-card span { color: var(--chat-secondary) !important; font-size: .82rem !important; }

.mm-chat-topbar { display: flex; justify-content: flex-end; align-items: center; gap: .7rem; height: 48px; margin: -.25rem 0 .15rem; }
.mm-chat-topbar .top-icon { width: 40px; height: 40px; border-radius: 50%; display: inline-flex; align-items: center; justify-content: center; color: var(--chat-navy); background: rgba(255,255,255,.38); border: 1px solid rgba(187,198,220,.52); }
.mm-chat-topbar .top-avatar { width: 48px; height: 48px; border-radius: 50%; display: inline-flex; align-items: center; justify-content: center; background: rgba(214,223,239,.82); color: #7b89a5; }
.mm-chat-topbar svg { width: 21px; height: 21px; }
.mm-chat-topbar .top-avatar svg { width: 25px; height: 25px; }

div[data-testid="stHorizontalBlock"]:has(.mm-chat-anchor) { align-items: stretch !important; gap: 1rem !important; }
div[data-testid="stColumn"]:has(.mm-chat-anchor), div[data-testid="column"]:has(.mm-chat-anchor) {
  background: rgba(255,255,255,.64) !important; border: 1px solid var(--chat-border) !important;
  border-radius: 28px !important; box-shadow: var(--chat-shadow) !important; backdrop-filter: blur(18px) !important;
  padding: 1.45rem 1.55rem 1.1rem !important; min-height: 740px;
}
.mm-chat-anchor { height: 0; overflow: hidden; }
.mm-chat-header { display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; }
.mm-chat-header h1 { margin: 0; color: var(--chat-navy); font-size: clamp(1.8rem, 2.3vw, 2.25rem); line-height: 1.1; letter-spacing: -.045em; font-weight: 750; }
.mm-chat-header p { margin: .42rem 0 0; color: var(--chat-secondary); font-size: 1.03rem; line-height: 1.45; }
.mm-chat-header-actions { display: flex; align-items: center; gap: .45rem; flex-wrap: wrap; justify-content: flex-end; }
.mm-privacy-badge { display: inline-flex; align-items: center; gap: .52rem; min-height: 42px; padding: .55rem .78rem; border-radius: 999px; background: #e9eef7; color: var(--chat-navy); font-size: .83rem; white-space: nowrap; }
.mm-privacy-badge .status-dot { width: 10px; height: 10px; border-radius: 50%; background: var(--chat-green); }
.mm-privacy-badge[data-state="disconnected"] .status-dot { background: #e4a83a; }
.mm-privacy-badge[data-state="offline"] .status-dot { background: #909bb0; }
.mm-info-pill { color: var(--chat-secondary); font-weight: 700; font-size: .9rem; }
.mm-chat-divider { height: 1px; background: rgba(180, 191, 213, .48); margin: 1.12rem 0 .9rem; }
.mm-overflow { color: var(--chat-secondary); font-size: 1.35rem; line-height: 1; padding: .25rem .35rem; }
.mm-chat-messages { min-height: 400px; max-height: 485px; overflow-y: auto; padding: .15rem .1rem .5rem; scroll-behavior: smooth; }
.mm-message { display: flex; align-items: flex-start; gap: .72rem; margin: .9rem 0 1.12rem; }
.mm-message.user { justify-content: flex-end; }
.mm-message.user .mm-message-content { order: 1; align-items: flex-end; }
.mm-message.user .mm-message-avatar { order: 2; }
.mm-message-content { display: flex; flex-direction: column; align-items: flex-start; max-width: 72%; }
.mm-message-bubble { padding: .86rem 1.06rem; border-radius: 19px; color: var(--chat-navy); font-size: 1.02rem; line-height: 1.47; box-shadow: 0 5px 16px rgba(94, 111, 145, .05); }
.mm-message.assistant .mm-message-bubble { background: #e6ecfb; }
.mm-message.user .mm-message-bubble { background: #eceef3; }
.mm-message-time { margin: .38rem .12rem 0; color: #78849c; font-size: .73rem; line-height: 1; }
.mm-message-avatar { width: 42px; height: 42px; flex: 0 0 42px; display: inline-flex; align-items: center; justify-content: center; border-radius: 50%; }
.mm-message-avatar.bot { background: #607ab9; color: white; }
.mm-message-avatar.user { background: #e4e7ed; color: #8691a7; }
.mm-message-avatar svg { width: 20px; height: 20px; }
.mm-message-actions { display: flex; gap: .25rem; margin: .25rem 0 0 .12rem; opacity: 0; transition: opacity .18s ease; }
.mm-message:hover .mm-message-actions, .mm-message:focus-within .mm-message-actions { opacity: 1; }
.mm-typing { display: inline-flex; gap: .28rem; align-items: center; min-height: 30px; }
.mm-typing span { display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: #93a1bd; animation: mmTyping 1.1s infinite ease-in-out; }
.mm-typing span:nth-child(2) { animation-delay: .12s; }.mm-typing span:nth-child(3) { animation-delay: .24s; }
@keyframes mmTyping { 0%, 60%, 100% { transform: translateY(0); opacity: .45; } 30% { transform: translateY(-3px); opacity: 1; } }
.mm-suggestions { display: flex; justify-content: center; gap: .7rem; flex-wrap: wrap; margin: .55rem 0 .72rem; }
.mm-suggestion { display: inline-flex; align-items: center; gap: .42rem; min-height: 40px; padding: .5rem .83rem; border: 1px solid rgba(194, 204, 224, .72); border-radius: 999px; background: rgba(255,255,255,.82); color: var(--chat-navy); font-size: .86rem; white-space: nowrap; }
.mm-suggestion svg { color: #7187bd; }
.mm-composer-shell { padding: .44rem .55rem .38rem; border: 1px solid rgba(194, 204, 224, .72); border-radius: 28px; background: rgba(255,255,255,.92); box-shadow: 0 9px 24px rgba(91, 111, 153, .08); }
.mm-composer-shell textarea { border: 0 !important; background: transparent !important; color: var(--chat-navy) !important; font-size: 1rem !important; padding: .55rem .7rem !important; box-shadow: none !important; resize: none !important; }
.mm-composer-shell textarea::placeholder { color: #8b96aa !important; }
.mm-composer-controls { display: flex; align-items: center; justify-content: flex-end; gap: .45rem; padding: 0 .2rem .08rem; }
.mm-composer-chip { color: var(--chat-secondary); font-size: .76rem; margin-right: auto; }
.mm-round-control { width: 42px; height: 42px; border-radius: 50%; display: inline-flex; align-items: center; justify-content: center; border: 0; }
.mm-round-control.mic { background: #f0f2f6; color: var(--chat-navy); }.mm-round-control.send { background: #6680bd; color: white; }
.mm-chat-inline { display: flex; align-items: center; justify-content: space-between; gap: .7rem; padding: .75rem .95rem; margin: .5rem 0 .6rem; border: 1px solid rgba(194,204,224,.7); border-radius: 16px; background: rgba(246,248,252,.84); color: var(--chat-secondary); font-size: .83rem; }
.mm-chat-inline.crisis { border-color: rgba(213, 162, 93, .5); background: #fff8e9; color: #634c27; display: block; }
.mm-chat-inline.error { border-color: rgba(196, 126, 126, .46); background: #fff4f4; }
.mm-crisis-resources { display: flex; flex-wrap: wrap; gap: .32rem .7rem; margin-top: .45rem; font-size: .78rem; }
.mm-side-rail-card { padding: 1.35rem 1.25rem; border: 1px solid var(--chat-border); border-radius: 24px; background: rgba(255,255,255,.7); box-shadow: 0 16px 38px rgba(75,97,142,.11); color: var(--chat-navy); }
.mm-side-rail-card + .mm-side-rail-card { margin-top: 1rem; }
.mm-space-icon { width: 106px; height: 106px; margin: .15rem auto 1rem; display: flex; align-items: center; justify-content: center; border-radius: 50%; background: #e2f6ee; color: #3fcb86; }
.mm-space-icon svg { width: 55px; height: 55px; }
.mm-side-rail-card h2 { margin: 0; font-size: 1.25rem; letter-spacing: -.03em; }.mm-side-rail-card p { color: var(--chat-secondary); font-size: .92rem; line-height: 1.5; }
.mm-side-rail-card hr { border: 0; border-top: 1px solid rgba(183, 195, 219, .45); margin: 1.15rem 0; }
.mm-notes-title { display: flex; align-items: center; gap: .6rem; font-size: 1rem; font-weight: 700; }.mm-notes-title svg { color: #7187bd; }
.mm-notes-empty { min-height: 210px; display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center; color: #7a869d; }
.mm-notes-empty svg { width: 46px; height: 46px; margin-bottom: .7rem; color: #aeb8c9; }.mm-notes-empty strong { font-size: .98rem; color: #748099; }.mm-notes-empty span { max-width: 210px; margin-top: .35rem; font-size: .8rem; line-height: 1.45; }
.mm-note-row { padding: .7rem 0; border-bottom: 1px solid rgba(183,195,219,.35); }.mm-note-row strong { display: block; font-size: .83rem; }.mm-note-row span { display: block; margin-top: .2rem; color: var(--chat-secondary); font-size: .75rem; }
.mm-privacy-footer { display: flex; align-items: flex-start; gap: .55rem; margin-top: .9rem; color: var(--chat-secondary); font-size: .72rem; line-height: 1.4; }.mm-privacy-footer svg { flex: 0 0 auto; margin-top: .1rem; }
.mm-file-chip { display: inline-flex; align-items: center; gap: .38rem; padding: .35rem .6rem; margin: .35rem 0 .2rem; border-radius: 999px; background: #e6ecfb; color: var(--chat-navy); font-size: .76rem; }
.mm-debug { position: fixed; right: 1rem; bottom: 1rem; z-index: 999; max-width: 320px; padding: .8rem; border-radius: 14px; background: rgba(27,39,72,.94); color: white; font: .72rem/1.45 ui-monospace, monospace; }
[data-testid="stFileUploader"] { margin: .2rem 0 !important; }.mm-chat-page [data-testid="stFileUploaderDropzone"] { min-height: 34px !important; padding: .2rem .55rem !important; border-radius: 14px !important; background: rgba(255,255,255,.46) !important; }
div[data-testid="stButton"] button, div[data-testid="stFormSubmitButton"] button, div[data-testid="stDownloadButton"] button { border-color: rgba(168,181,209,.55) !important; color: var(--chat-navy) !important; border-radius: 12px !important; background: rgba(255,255,255,.68) !important; }
div[data-testid="stButton"] button[kind="primary"], div[data-testid="stFormSubmitButton"] button[kind="primary"] { background: #6680bd !important; color: white !important; border-color: #6680bd !important; }
[data-testid="stPopover"] button { color: var(--chat-navy) !important; }

@media (max-width: 1100px) {
  section[data-testid="stSidebar"] { min-width: 76px !important; max-width: 76px !important; }
  .mm-brand h1, .mm-nav a { font-size: 0 !important; }.mm-brand { justify-content: center !important; }.mm-nav a { justify-content: center !important; padding: .75rem !important; }.mm-nav a::before { width: 22px !important; height: 22px !important; }.mm-side-card { display: none !important; }
  .mm-chat-messages { max-height: 430px; }
}
@media (max-width: 760px) {
  .block-container { padding: .45rem .55rem 5rem !important; }.mm-chat-topbar { height: 38px; }.mm-chat-header { display: block; }.mm-chat-header-actions { justify-content: flex-start; margin-top: .75rem; }.mm-chat-header h1 { font-size: 1.55rem; }.mm-chat-header p { font-size: .86rem; }.mm-chat-messages { min-height: 360px; max-height: 53vh; }.mm-message-content { max-width: 78%; }.mm-message-bubble { font-size: .92rem; padding: .72rem .82rem; }.mm-message-avatar { width: 36px; height: 36px; flex-basis: 36px; }.mm-suggestions { justify-content: flex-start; flex-wrap: nowrap; overflow-x: auto; padding-bottom: .25rem; }.mm-suggestion { font-size: .78rem; }.mm-privacy-badge { font-size: .72rem; }.mm-side-rail-card { margin-top: 1rem; }.mm-chat-page [data-testid="stFileUploader"] { display: none; }
  div[data-testid="stHorizontalBlock"]:has(.mm-chat-anchor) { display: block !important; }.mm-chat-column { width: 100% !important; }.mm-chat-page .mm-round-control { width: 38px; height: 38px; }
}
@media (prefers-reduced-motion: reduce) { .mm-chat-messages { scroll-behavior: auto; }.mm-typing span { animation: none; }.mm-message-actions { transition: none; } }
"""

# (title, supporting line). Use | in the title for a line break on the note card.
AFFIRMATIONS: Tuple[Tuple[str, str], ...] = (
    ("Progress, not perfection.", "You’re doing great."),
    ("A calmer you|brighter tomorrow.", "Take it one step at a time."),
    ("Small steps still count.", "You don’t have to rush the healing."),
    ("Be gentle with yourself.", "This moment is allowed to be enough."),
    ("You are not behind.", "You’re moving at your own pace."),
    ("Rest is part of the work.", "Pausing can be a kind of progress."),
    ("One breath at a time.", "You can return to this moment."),
    ("Showing up is enough.", "You made it here, and that matters."),
    ("Softness is strength.", "You can meet yourself with care."),
    ("You can begin again.", "Today can be a gentle reset."),
    ("Healing isn’t linear.", "Detours still belong on the path."),
    ("You don’t have to be ready.", "Starting messy still counts."),
    ("This is a place to land.", "Not a place to perform."),
    ("Feelings can come and go.", "You don’t have to hold them alone."),
    ("Kindness is a practice.", "You’re allowed to try again tomorrow."),
)

_QUOTE_SLOT_SEC = 5.5
_ROTATOR_TAGS = frozenset({"b", "span", "strong", "em", "i"})


def _rotator_tag(tag: str, fallback: str) -> str:
    """Inline tags only — Streamlit markdown restyles headings/paragraphs."""
    name = str(tag or fallback).lower().strip()
    return name if name in _ROTATOR_TAGS else fallback


def rotator_motion_css(
    n: Optional[int] = None,
    slot: float = _QUOTE_SLOT_SEC,
) -> str:
    """Keyframe window is 1/n of the cycle so every line actually appears."""
    count = max(int(n if n is not None else len(AFFIRMATIONS)), 1)
    total = count * float(slot)
    slot_pct = 100.0 / count
    fade_in = slot_pct * (1.10 / 6.67)
    hold = slot_pct * (5.40 / 6.67)
    delays = "\n".join(
        f".mm-rotator > .mm-q:nth-child({i + 1}) {{ "
        f"animation-delay: {i * slot:.1f}s; }}"
        for i in range(count)
    )
    return (
        f".mm-q {{ animation-duration: {total:.1f}s; }}\n"
        f"{delays}\n"
        "@keyframes mmQFade {\n"
        "  0% { opacity: 0; transform: translateY(10px) rotateX(28deg); }\n"
        f"  {fade_in:.2f}% {{ opacity: 1; transform: none; }}\n"
        f"  {hold:.2f}% {{ opacity: 1; transform: none; }}\n"
        f"  {slot_pct:.2f}% {{ opacity: 0; transform: translateY(-8px) rotateX(-18deg); }}\n"
        "  100% { opacity: 0; }\n"
        "}\n"
    )


def format_affirmation_title(title: str, *, allow_break: bool = False) -> str:
    parts = [html.escape(p.strip()) for p in str(title or "").split("|") if p.strip()]
    if not parts:
        return ""
    if allow_break and len(parts) > 1:
        return "<br>".join(parts)
    return " ".join(parts)


def quote_rotation_start(offset: int = 0) -> int:
    """Stable during a chat; a new index after a full page refresh."""
    n = max(len(AFFIRMATIONS), 1)
    start = 0
    try:
        import random
        import streamlit as st
        from streamlit.runtime.scriptrunner_utils.script_run_context import (
            get_script_run_ctx,
        )

        if get_script_run_ctx() is None:
            return int(offset) % n
        if "mm_quote_start" not in st.session_state:
            st.session_state.mm_quote_start = random.randrange(n)
        start = int(st.session_state.mm_quote_start)
    except Exception:
        start = 0
    return (start + int(offset)) % n


def affirmation_rotator_html(
    start: int = 0,
    *,
    title_tag: str = "b",
    hint_tag: str = "span",
    hint_class: str = "",
    allow_break: bool = False,
) -> Tuple[str, str]:
    n = len(AFFIRMATIONS)
    total = max(n, 1) * _QUOTE_SLOT_SEC
    titles: List[str] = []
    hints: List[str] = []
    title_tag = _rotator_tag(title_tag, "b")
    hint_tag = _rotator_tag(hint_tag, "span")
    hint_cls = "mm-q" + (f" {hint_class}" if hint_class else "")
    for i in range(n):
        title, hint = AFFIRMATIONS[(int(start) + i) % n]
        style = (
            f"animation-duration:{total:.1f}s;animation-delay:{i * _QUOTE_SLOT_SEC:.1f}s"
        )
        title_html = format_affirmation_title(title, allow_break=allow_break)
        titles.append(
            f'<{title_tag} class="mm-q" style="{style}">“{title_html}”</{title_tag}>'
        )
        hints.append(
            f'<{hint_tag} class="{hint_cls}" style="{style}">{html.escape(hint)}</{hint_tag}>'
        )
    return (
        f'<div class="mm-rotator mm-rotator-title" aria-hidden="true">{"".join(titles)}</div>',
        f'<div class="mm-rotator mm-rotator-hint" aria-hidden="true">{"".join(hints)}</div>',
    )


def inject_css() -> None:
    import streamlit as st

    encoded = quote(_SIDEBAR_SCENE, safe="")
    css = THEME_CSS.replace("url('MM_SCENE')", f"url('data:image/svg+xml,{encoded}')")
    route = str(st.query_params.get("nav") or st.session_state.get("nav") or "chat").lower()
    page = {"my twin": "twin", "your journey": "twin", "journey": "twin", "working": "insights", "what's working for you?": "insights", "life-map": "journal", "life map": "journal"}.get(route, route)
    if page in {"chat", "home", "settings", "twin", "insights", "journal"}:
        # These pages share Chat's exact fixed sidebar and canonical icon masks.
        css = (Path(__file__).resolve().parent / "assets" / "chat.css").read_text(encoding="utf-8")
        if page != "chat":
            css += "\n" + (Path(__file__).resolve().parent / "assets" / f"{page}.css").read_text(encoding="utf-8")
    elif route in {"video-chat", "video chat"}:
        css = (Path(__file__).resolve().parent / "assets" / "video.css").read_text(encoding="utf-8")
    else:
        css += "\n" + rotator_motion_css()
    st.markdown(f"<style>{css}\n{widget_icon_css()}</style>", unsafe_allow_html=True)


def emit_html(markup: str) -> None:
    """Inject HTML without Markdown treating indented tags as a code fence."""
    import inspect
    import streamlit as st

    markup = inspect.cleandoc(markup or "")
    cleaned = "\n".join(
        line.lstrip() if line.startswith(("    ", "\t")) else line
        for line in markup.splitlines()
    )
    st.markdown(cleaned, unsafe_allow_html=True)


def lite_markdown(text: str) -> str:
    escaped = html.escape(str(text or ""))
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    return escaped.replace("\n", "<br>")


def _device_hour() -> int:
    """Hour on the visitor's device, not the server clock."""
    try:
        import streamlit as st

        ctx = getattr(st, "context", None)
        offset = getattr(ctx, "timezone_offset", None)
        if offset is not None:
            from datetime import timedelta, timezone

            tz = timezone(timedelta(minutes=-int(offset)))
            return datetime.now(tz).hour
        tz_name = getattr(ctx, "timezone", None)
        if tz_name:
            from zoneinfo import ZoneInfo

            return datetime.now(ZoneInfo(str(tz_name))).hour
    except Exception:
        pass
    return datetime.now().hour


def greeting_period(hour: Optional[int] = None) -> str:
    if hour is None:
        hour = _device_hour()
    hour = int(hour) % 24
    if hour < 12:
        return "morning"
    if hour < 17:
        return "afternoon"
    return "evening"


def greeting_title(hour: Optional[int] = None) -> str:
    return {
        "morning": "Good morning!",
        "afternoon": "Good afternoon!",
        "evening": "Good evening!",
    }[greeting_period(hour)]


GREETING_SYNC_JS = """
(function () {
  function period(hour) {
    if (hour < 12) return ["morning", "Good morning!"];
    if (hour < 17) return ["afternoon", "Good afternoon!"];
    return ["evening", "Good evening!"];
  }
  function clockLabel(d) {
    var h = d.getHours();
    var m = d.getMinutes();
    var ampm = h >= 12 ? "PM" : "AM";
    var h12 = h % 12;
    if (!h12) h12 = 12;
    var mm = (m < 10 ? "0" : "") + m;
    return h12 + ":" + mm + " " + ampm;
  }
  function paint(doc, kind, text, clock) {
    if (!doc) return;
    doc.querySelectorAll(".mm-hello").forEach(function (el) {
      el.classList.remove("is-morning", "is-afternoon", "is-evening");
      el.classList.add("is-" + kind);
      var t = el.querySelector(".mm-hello-text");
      if (t) t.textContent = text;
    });
    doc.querySelectorAll(".mm-live-clock").forEach(function (el) {
      el.textContent = clock;
    });
  }
  function apply() {
    var now = new Date();
    var p = period(now.getHours());
    var clock = clockLabel(now);
    try { paint(window.parent.document, p[0], p[1], clock); } catch (err) {}
    paint(document, p[0], p[1], clock);
  }
  apply();
  var host = window.parent || window;
  try {
    if (host.__mmGreetingTimer) clearInterval(host.__mmGreetingTimer);
    host.__mmGreetingTimer = setInterval(apply, 15000);
  } catch (err) {
    setInterval(apply, 15000);
  }
})();
"""


COMPOSER_ENTER_JS = """
(function () {
  function sendButton(form, doc) {
    var root = form || doc;
    if (!root || !root.querySelector) return null;
    var send = root.querySelector(".st-key-mm_composer_send button");
    if (send) return send;
    send = root.querySelector('[class*="st-key-mm_composer_send"] button');
    if (send) return send;
    var buttons = root.querySelectorAll('[data-testid="stFormSubmitButton"] button');
    if (buttons.length) return buttons[buttons.length - 1];
    return null;
  }
  function bind(doc) {
    if (!doc || !doc.querySelectorAll) return;
    var areas = doc.querySelectorAll('[data-testid="stForm"] textarea');
    for (var i = 0; i < areas.length; i++) {
      var ta = areas[i];
      if (ta.dataset.mmEnterSend === "1") continue;
      ta.dataset.mmEnterSend = "1";
      try { ta.setAttribute("enterkeyhint", "send"); } catch (err) {}
      ta.addEventListener("keydown", function (e) {
        if (e.key !== "Enter" && e.keyCode !== 13) return;
        if (e.shiftKey || e.altKey || e.ctrlKey || e.metaKey) return;
        if (e.isComposing || e.keyCode === 229) return;
        e.preventDefault();
        e.stopPropagation();
        var form = this.closest('[data-testid="stForm"]');
        var send = sendButton(form, doc);
        if (send && !send.disabled) send.click();
      }, true);
    }
  }
  function apply() {
    try { bind(window.parent.document); } catch (err) {}
    bind(document);
  }
  apply();
  var host = window.parent || window;
  try {
    if (host.__mmEnterSendObs) host.__mmEnterSendObs.disconnect();
    var timer = null;
    var obs = new MutationObserver(function () {
      if (timer) clearTimeout(timer);
      timer = setTimeout(apply, 40);
    });
    host.__mmEnterSendObs = obs;
    try {
      obs.observe(window.parent.document.body, { childList: true, subtree: true });
    } catch (err) {
      obs.observe(document.body, { childList: true, subtree: true });
    }
  } catch (err) {}
})();
"""


def _sync_greeting_to_device() -> None:
    """Keep the header greeting aligned with the visitor's local clock."""
    try:
        import streamlit.components.v1 as components

        components.html(
            f"<script>{GREETING_SYNC_JS}\n{COMPOSER_ENTER_JS}</script>",
            height=1,
            width=0,
        )
    except Exception:
        return


def sync_chat_interactions() -> None:
    """Install browser-side composer affordances used by the Chat route."""
    try:
        import streamlit.components.v1 as components

        components.html(
            """<script>
            (() => {
              const doc = window.parent.document;
              const host = window.parent;
              if (host.__mmChatObserver) host.__mmChatObserver.disconnect();
              let last = '';
              function update() {
                const thread = doc.querySelector('.st-key-mm_thread');
                const messages = doc.querySelector('.mm-chat-messages');
                if (thread && messages) {
                  const text = messages.textContent;
                  if (text !== last) {
                    thread.scrollTop = thread.scrollHeight;
                    last = text;
                  }
                }
                [['.st-key-mm_stop_stream button','Stop generating'], ['.st-key-mm_badge button','Privacy information'], ['.st-key-mm_menu button','Conversation options']].forEach(([selector,label]) => {
                  const button = doc.querySelector(selector);
                  if (button) button.setAttribute('aria-label',label);
                });
                doc.querySelectorAll('[data-testid="stIconMaterial"]').forEach(el => {
                  el.setAttribute('aria-hidden','true');
                  if (el.textContent.trim() === 'expand_more' && el.closest('.st-key-mm_badge, .st-key-mm_menu')) el.style.display = 'none';
                });
                const composer = doc.querySelector('[data-testid="stChatInput"]');
                if (composer && !composer.dataset.mmEscape) {
                  composer.dataset.mmEscape = '1';
                  composer.addEventListener('keydown', event => {
                    if (event.key === 'Escape') {
                      const cancel = composer.querySelector('[data-testid="stChatInputCancelButton"]');
                      if (cancel) { event.preventDefault(); cancel.click(); }
                    }
                  });
                }
                const send = doc.querySelector('[data-testid="stChatInputSubmitButton"]');
                if (send) send.setAttribute('aria-label', doc.querySelector('.mm-typing') ? 'Stop generating' : 'Send message');
              }
              host.__mmChatObserver = new MutationObserver(update);
              host.__mmChatObserver.observe(doc.body, { childList:true, subtree:true, characterData:true });
              update();
            })();
            </script>""",
            height=1,
            width=0,
        )
    except Exception:
        return


def clock_label(when: Optional[datetime] = None) -> str:
    stamp = when or datetime.now()
    return stamp.strftime("%I:%M %p").lstrip("0")


def format_response_time(seconds: Any) -> str:
    try:
        val = float(seconds)
    except (TypeError, ValueError):
        return ""
    if val < 0 or val != val:
        return ""
    if val < 10:
        return f"{val:.2f}s"
    if val < 60:
        return f"{val:.1f}s"
    minutes = int(val // 60)
    rem = int(round(val - minutes * 60))
    if rem == 60:
        minutes += 1
        rem = 0
    if rem:
        return f"{minutes}m {rem}s"
    return f"{minutes}m"


def message_html(
    role: str,
    text: str,
    time_str: str = "",
    latency: Optional[float] = None,
) -> str:
    body = lite_markdown(text)
    when = html.escape(time_str or "")
    latency_html = ""
    label = format_response_time(latency)
    if role != "user" and label:
        latency_html = (
            f'<span class="mm-latency" title="Time to generate this reply">'
            f"{html.escape(label)}</span>"
        )
    if role == "user":
        return (
            '<div class="mm-msg mm-msg-user" role="article" aria-label="Message from you">'
            '<div class="mm-msg-col">'
            f'<div class="mm-msg-meta"><span class="who">You</span> '
            f'<span class="when">{when}</span></div>'
            f'<div class="mm-bubble mm-bubble-user">{body}</div>'
            "</div>"
            f"{_AVATAR_USER}"
            "</div>"
        )
    return (
        '<div class="mm-msg mm-msg-bot" role="article" aria-label="Message from MindMate">'
        f"{_AVATAR_BOT}"
        '<div class="mm-msg-col">'
        f'<div class="mm-msg-meta"><span class="who">MindMate</span> '
        f'<span class="when">{when}</span>{latency_html}</div>'
        f'<div class="mm-bubble mm-bubble-bot">{body}</div>'
        "</div>"
        "</div>"
    )


def grounding_card_html() -> str:
    ico = '<span class="ico" aria-hidden="true">' + icon("wind", size=22, stroke="#08352c") + '</span>'
    return (
        '<div class="mm-ground" role="group" aria-label="Grounding exercise">'
        '<div class="mm-ground-left">'
        f"{ico}"
        "<div><b>Grounding Exercise</b>"
        "<span>A simple 2-minute breathing exercise</span></div>"
        "</div></div>"
    )


def navbar_html(
    options: Sequence[str],
    current: str,
    slugs: Optional[Mapping[str, str]] = None,
) -> str:
    """Semantic primary nav. Icons come from CSS masks, not emoji labels."""
    parts = ['<nav class="mm-nav" aria-label="Primary">']
    mapping = slugs or {}
    for label in options:
        raw = mapping.get(label) or re.sub(r"[^a-z0-9]+", "-", str(label).lower()).strip("-")
        slug = str(raw or "page")
        active = label == current
        cls = "mm-nav-link is-active" if active else "mm-nav-link"
        aria = ' aria-current="page"' if active else ""
        safe_slug = html.escape(slug, quote=True)
        parts.append(
            f'<a class="{cls}" data-nav="{safe_slug}" href="?nav={safe_slug}"{aria}>'
            f"{html.escape(str(label))}</a>"
        )
    parts.append("</nav>")
    return "".join(parts)


def render_navbar(
    options: Sequence[str],
    current: str,
    slugs: Optional[Mapping[str, str]] = None,
) -> None:
    emit_html(navbar_html(options, current, slugs))


def render_sidebar_brand() -> None:
    import streamlit as st

    st.markdown(
        f"""
        <div class="mm-brand">
          <svg class="mm-logo" viewBox="0 0 48 48" aria-hidden="true">
            {SIDEBAR_BRAND_MARKUP}
          </svg>
          <div>
            <h1>MindMate</h1>
            <p>A kinder mind, every day</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_privacy_badge() -> None:
    import streamlit as st
    if st.session_state.get("mm_crisis_latch"):
        return
    st.markdown(
        f"""
        <div class="mm-side-card">
          <div class="leaf">{icon("leaf", size=18)}</div>
          <b>You’re doing great</b>
          <span>Small steps create big change.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_center_header() -> None:
    import streamlit as st

    st.markdown(
        f"""
        <div class="mm-head">
          <div>
            <p class="mm-hello is-{greeting_period()}">
              <span class="mm-hello-ico mm-g-sun">{icon("sun", size=28)}</span>
              <span class="mm-hello-ico mm-g-cloud-sun">{icon("cloud-sun", size=28)}</span>
              <span class="mm-hello-ico mm-g-moon">{icon("moon", size=28)}</span>
              <span class="mm-hello-text">{html.escape(greeting_title())}</span>
            </p>
            <p class="mm-sub">I’m MindMate — talk to me like a person. I’ll meet you there.</p>
          </div>
           <div class="mm-head-right" aria-label="Session status">
             <span class="mm-live-clock" aria-live="polite">{html.escape(clock_label())}</span>
             <span class="mm-badge" title="Your conversation stays on this device"><i></i> Local &amp; Private</span>
             <span class="mm-profile" title="You" aria-label="Your profile">
              <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <circle cx="12" cy="8" r="3.4" stroke="#d5def6" stroke-width="1.7"/>
                <path d="M5 19c1.4-3.6 4.2-5.2 7-5.2S17.6 15.4 19 19" stroke="#d5def6"
                      stroke-width="1.7" stroke-linecap="round"/>
              </svg>
            </span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _sync_greeting_to_device()


def render_topbar() -> None:
    render_center_header()


def render_hero() -> None:
    render_center_header()


def render_empty_chat() -> None:
    greeting = (
        "Hey — I’m MindMate.\n\n"
        "You don’t need the perfect words. Tell me what’s going on, even if "
        "it’s messy, and we’ll take it from there."
    )
    emit_html(
        '<section class="mm-empty-state" aria-label="Start a conversation">'
        '<div class="mm-welcome">'
        '<h2>A quiet place to start</h2>'
        '<p>Share what is on your mind in your own words. There is no perfect way to begin.</p>'
        '</div>'
        + message_html("assistant", greeting, clock_label())
        + "</section>"
    )


def render_thread(
    turns: Sequence[Any],
    explanations: Sequence[Mapping[str, Any]],
) -> None:
    del turns, explanations
    return


def metric_counts(preview: Mapping[str, Any]) -> Dict[str, int]:
    sources = preview.get("sources") or {}
    types = preview.get("doc_types") or {}
    return {
        "n": int(preview.get("n") or 0),
        "sources": len(sources),
        "qa": int(types.get("qa") or 0),
        "emotion": int(types.get("emotion_insight") or 0),
    }


def render_metrics(preview: Mapping[str, Any]) -> None:
    import streamlit as st

    counts = metric_counts(preview)
    st.caption(
        f"{counts['n']:,} fused records · {counts['sources']} sources"
        if counts["n"]
        else "Corpus not loaded"
    )


def render_corpus_panel(preview: Mapping[str, Any]) -> None:
    del preview
    return


def render_sample_card(rec: Mapping[str, Any]) -> None:
    del rec
    return
