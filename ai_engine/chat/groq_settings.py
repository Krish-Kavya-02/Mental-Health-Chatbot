"""One protected Groq key shared by Chat dictation and Video Chat STT."""
from __future__ import annotations
import os
import streamlit as st
from .stt import GroqWhisperAdapter, groq_configured
from ai_engine.llm.storage import CredentialStore


def render_groq_settings(*, as_expander: bool = True):
    from contextlib import nullcontext
    frame = st.expander('Groq speech-to-text', expanded=not groq_configured()) if as_expander else nullcontext()
    with frame:
        st.caption('Preferred model: whisper-large-v3 (multilingual, including Hindi/Hinglish). Audio is sent to Groq only with separate voice consent. Accuracy varies; always review important words.')
        st.write('Status: **API key configured** — use Test Groq connection to verify it.' if groq_configured() else 'Status: **API key needed** — Video Chat voice uses Groq only. Text mode is available without a key.')
        st.caption('Get an API key from console.groq.com/keys. Your ChatGPT account connection is separate.')
        with st.form('mm_groq_key_form', clear_on_submit=True):
            value = st.text_input('Groq API key', type='password', placeholder='gsk_…', help='Stored in the existing OS keyring/encrypted credential store, never shown again or committed.', key='mm_groq_key_entry')
            submitted = st.form_submit_button('Save Groq key')
        if submitted:
            secret = str(value or '').strip()
            if not secret.startswith('gsk_') or len(secret) < 16 or '\n' in secret or '\r' in secret:
                st.warning('Enter a valid Groq API key here, not in chat. The value was not saved.')
            else:
                try:
                    CredentialStore().set_provider_secret('groq', secret)
                    st.success('Groq key saved securely. Test the connection below, then start a new Video Chat with Microphone enabled. Speech recognition and AI replies are included when you start the session.')
                    if os.getenv('GROQ_API_KEY'):
                        st.warning('GROQ_API_KEY in your local environment takes precedence over this saved key. Update or remove that environment value if the connection still uses an old key.')
                except Exception:
                    st.error('The key could not be stored securely. You can configure GROQ_API_KEY in your ignored ai_engine/.env instead.')
        if st.button('Test Groq connection', key='mm_test_groq_key'):
            with st.spinner('Checking Groq key and speech model; no audio is sent…'):
                result = GroqWhisperAdapter(model=os.getenv('MINDMATE_VIDEO_GROQ_MODEL') or 'whisper-large-v3', timeout=10).check_connection()
            (st.success if result.ok else st.error)(result.message)
        st.caption('Connection testing contacts Groq only when you press the button. It checks key/model access, not transcription accuracy or quota for a future request.')
        if st.button('Remove saved Groq key', key='mm_remove_groq_key'):
            try:
                CredentialStore().delete_provider_secret('groq')
                st.success('Saved Groq key removed. Without an environment-provided key, Video Chat is text-only; there is no local speech fallback.')
                if os.getenv('GROQ_API_KEY'):
                    st.caption('An environment-provided key is still configured; remove it from your local environment to disable it as well.')
            except Exception:
                st.error('The saved key could not be removed. No account credentials were changed.')
        st.caption('Video Chat starts online speech recognition only after Start session with Microphone enabled. Chat’s cloud-AI login is not a Groq API key.')
