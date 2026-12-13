"""Settings layout; existing protected provider/consent/data handlers stay in use."""
from collections.abc import Callable
import streamlit as st
from ai_engine.icons import mask_uri
from ai_engine.navigation import PRIMARY_NAVIGATION
from ai_engine.ui_theme import emit_html


def _mark(name: str, size: int = 24) -> str:
    uri = mask_uri(name)
    return (
        f'<span class="mm-mark" style="width:{size}px;height:{size}px;' 
        f'-webkit-mask-image:url(\'{uri}\');mask-image:url(\'{uri}\');"></span>'
    )


def render_settings_workspace(*, provider: Callable, privacy: Callable, voice: Callable, data: Callable) -> None:
    st.markdown('<div class="mm-settings-top-spacer" aria-hidden="true"></div>', unsafe_allow_html=True)
    with st.container(key='mm_settings_shell'):
        emit_html(
            '<header class="mm-settings-header"><div><span class="mm-settings-mobile-brand">MindMate</span>'
            '<p class="mm-settings-eyebrow">YOUR SPACE, YOUR CHOICES</p><h1>Settings</h1>'
            '<p>Make MindMate feel right for you. You can change your choices any time.</p></div>'
            f'<span class="mm-settings-tag">{_mark("lock", 18)}You’re in control</span></header>'
        )
        connection_tab, privacy_tab, voice_tab, data_tab = st.tabs(['AI & connections', 'Privacy & consent', 'Voice & video', 'Data & personalization'])
        with connection_tab:
            with st.container(key='mm_settings_provider'):
                _intro('message-circle', 'A connection that works for you', 'Use your saved ChatGPT account, or configure an optional API provider. Signing in and permission to send messages are separate choices.')
                provider()
        with privacy_tab:
            with st.container(key='mm_settings_privacy'):
                _intro('lock', 'Share only what you choose', 'Chat’s cloud-reply permission is in AI & connections. These controls manage Chat voice, optional local history, and personalization.')
                privacy()
        with voice_tab:
            with st.container(key='mm_settings_voice'):
                _intro('mic', 'A voice, at your pace', 'Choose the optional speech-to-text connection. Opening Settings never starts your microphone or camera.')
                voice()
                emit_html(
                    '<section class="mm-settings-note"><h3>Video Chat has its own consent</h3>'
                    '<p>Chat’s voice permission is not inherited by Video Chat. Choose microphone, camera and estimated facial cues when starting a call. Online speech recognition and AI replies are included when you press Start session.</p>'
                    '<p>Camera/cue processing and speech playback stay local. After Start session, Groq transcribes audio when Microphone is on; GPT-6 Luna receives recognized text and a short recent conversation. Luna uses your saved ChatGPT account with reasoning effort none.</p>'
                    '<a href="?nav=video-chat" target="_self">Open Video Chat →</a>'
                    '<p class="mm-settings-small">During a call: More → Devices, voice & speed, or Privacy & consent. Nothing is recorded or saved by default.</p></section>'
                )
        with data_tab:
            with st.container(key='mm_settings_data'):
                _intro('book-open', 'A fresh start, when you need it', 'Start a fresh text conversation or manage local personalization. Saved notes and Journal memories are separate from your current chat.')
                data()
        emit_html('<div class="mm-settings-footer">Your provider keys stay on the backend. Saved keys are never prefilled into these fields.</div>')
    with st.container(key='mm_mobile_nav'):
        emit_html('<nav class="mm-mobile-nav" aria-label="Mobile navigation">'+''.join(
            f'<a href="?nav={slug}" target="_self"'+(' aria-current="page"' if slug=='settings' else '')+f'>{_mark(name,20)}<span>{label}</span></a>'
            for label,slug,name in PRIMARY_NAVIGATION
        )+'</nav>')


def _intro(name: str, title: str, text: str) -> None:
    emit_html(f'<div class="mm-settings-intro"><span>{_mark(name,24)}</span><div><h2>{title}</h2><p>{text}</p></div></div>')
