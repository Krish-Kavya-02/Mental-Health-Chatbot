"""Test-only shell using the real Chat page, with isolated storage and fakes.

Started by scripts/verify_chat_ui.py, never by the production entry point.
No account, token, microphone hardware, or outbound HTTP is used.
"""
from pathlib import Path
import os
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import streamlit as st
import ai_engine.chat_page as chat
from ai_engine.chat import ConsentStore, FakeProvider
from ai_engine.ui_theme import inject_css, render_sidebar_brand, render_navbar, render_privacy_badge

DATA = Path(os.environ['MINDMATE_UI_TEST_DIR'])
chat.CONSENT_PATH = DATA / 'consent.json'
chat.NOTES_PATH = DATA / 'notes.sqlite3'
chat.HISTORY_PATH = DATA / 'history.json'
chat.DATA_DIR = DATA
if not chat.CONSENT_PATH.exists():
    ConsentStore(chat.CONSENT_PATH).update('local', cloud_ai=True, voice_groq=True)


def trace(event):
    # Non-content operational events only.
    with (DATA / 'events.txt').open('a', encoding='utf-8') as f:
        f.write(event + '\n')


class Provider(FakeProvider):
    def stream(self, messages, **kwargs):
        trace('provider.start')
        text = messages[-1]['content'].lower()
        if 'error' in text:
            raise RuntimeError('fake_unavailable')
        if 'slow' in text:
            self.response = 'We can take this one moment at a time. ' + 'Let your shoulders soften. ' * 20
            self.delay = .12
            self.chunk_size = 10
        else:
            self.response = 'That sounds like a lot to carry. We can take one small step together. What feels most important right now?'
            self.delay = .07
            self.chunk_size = 12
        yield from super().stream(messages, **kwargs)
        trace('provider.done')

    def cancel(self, request_id=None):
        trace('provider.cancel')
        super().cancel(request_id)


def status():
    if st.query_params.get('test') == 'disconnected':
        return dict(state='disconnected', label='AI not connected', connected=False, cloud_consent=False, client=None)
    return dict(state='cloud', label='Private · Cloud AI', connected=True, cloud_consent=True, client=None)


class OAuth:
    def begin_authorization(self, **kwargs):
        trace('oauth.begin')
        return SimpleNamespace(authorization_url='https://auth.openai.com/test-only-no-network')
    def start_callback_listener(self, attempt):
        trace('oauth.listener')


class STT:
    def __init__(self, **kwargs):
        pass
    def transcribe(self, *args, **kwargs):
        time.sleep(1.5)  # Prove UI stays usable/cancellable during speech HTTP work.
        trace('stt.transcribe')
        return SimpleNamespace(text='I would like a quiet moment.', error='')


chat.provider_status = status
chat._provider_for = lambda state: Provider() if state['state'] == 'cloud' else None
chat._oauth_client = lambda **kwargs: OAuth()
chat.SharedSTTAdapter = STT
chat._chat_stt_adapter = lambda **kwargs: STT()
st.set_page_config(layout='wide', page_title='MindMate UI tests', initial_sidebar_state='expanded')
inject_css()
with st.sidebar:
    render_sidebar_brand()
    render_navbar(['Home', 'Chat', 'Video Chat', 'Journal', 'Insights', 'My Twin', 'Settings'], 'Chat', {'Video Chat':'video-chat', 'My Twin':'twin'})
    render_privacy_badge()
chat.render_chat_page()
