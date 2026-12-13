from pathlib import Path

import pytest

from ai_engine.navigation import PRIMARY_NAVIGATION


@pytest.fixture(autouse=True)
def isolated_settings_account(tmp_path, monkeypatch):
    import ai_engine.app as app
    import ai_engine.chat_page as chat
    from ai_engine.chat.consent import ConsentStore
    from ai_engine.llm.oauth import ChatGPTOAuthClient
    from ai_engine.llm.storage import CredentialStore, InMemoryBackend

    store = CredentialStore(backend=InMemoryBackend())
    consent = ConsentStore(tmp_path / "consent.json")
    monkeypatch.setattr(chat, "ChatGPTOAuthClient", lambda **kwargs: ChatGPTOAuthClient(storage=store))
    monkeypatch.setattr(chat, "CONSENT_PATH", tmp_path / "consent.json")
    monkeypatch.setattr(chat, "NOTES_PATH", tmp_path / "notes.sqlite3")
    monkeypatch.setattr(chat, "HISTORY_PATH", tmp_path / "history.json")
    monkeypatch.setattr(app, "_CONSENT_STORE", consent)
    yield store


def test_settings_uses_shared_light_shell_and_keeps_existing_controls():
    from streamlit.testing.v1 import AppTest

    app = Path(__file__).resolve().parents[1] / "ai_engine" / "app.py"
    test_app = AppTest.from_file(str(app), default_timeout=30)
    test_app.query_params["nav"] = "settings"
    test_app.run()

    assert not test_app.exception
    markup = "\n".join(
        [item.value for item in test_app.markdown]
        + [getattr(item.proto, "body", "") for item in test_app.get("html")]
    )
    assert "linear-gradient(115deg,#eef2f9,#e4eaf5)" in markup
    assert "--mm-sidebar-width:218px" in markup
    assert "MM_SCENE" not in markup
    assert "mm-settings-header" in markup
    assert "Video Chat has its own consent" in markup
    labels = {button.label for button in test_app.button}
    assert "Continue with ChatGPT" in labels
    assert "Start a new conversation" in labels
    assert "Save Groq key" in labels
    checkbox_labels = {checkbox.label for checkbox in test_app.checkbox}
    assert "Use a cloud AI provider for replies" in checkbox_labels
    assert "Save chat history on this device" in checkbox_labels
    assert "Send my voice to Groq for transcription" in checkbox_labels
    inputs = {item.label for item in test_app.text_input}
    assert "Groq API key" in inputs
    assert "OpenAI-compatible API key (optional)" in inputs
    for item in test_app.text_input:
        if "key" in item.label.lower():
            assert not item.value
    tab_labels = [item.label for item in test_app.get("tab")]
    assert tab_labels == ["AI & connections", "Privacy & consent", "Voice & video", "Data & personalization"]
    assert '<nav class="mm-nav"' in markup
    assert [slug for _, slug, _ in PRIMARY_NAVIGATION] == [
        "home", "chat", "video-chat", "journal", "insights", "twin", "settings"
    ]


def test_new_conversation_from_settings_clears_chat_and_opens_chat():
    from streamlit.testing.v1 import AppTest
    import ai_engine.chat_page as chat

    app = Path(__file__).resolve().parents[1] / "ai_engine" / "app.py"
    test_app = AppTest.from_file(str(app), default_timeout=30)
    test_app.query_params["nav"] = "chat"
    test_app.run()
    test_app.session_state["mm_messages"] = [
        {"role": "assistant", "content": chat.WELCOME_TEXT, "welcome": True},
        {"role": "user", "content": "I feel overwhelmed"},
    ]
    test_app.session_state["mm_crisis_latch"] = True
    test_app.query_params["nav"] = "settings"
    test_app.run()
    next(button for button in test_app.button if button.label == "Start a new conversation").click()
    test_app.run()
    assert not test_app.exception
    messages = list(test_app.session_state["mm_messages"])
    assert not any(item.get("role") == "user" for item in messages)
    assert test_app.session_state["mm_crisis_latch"] is False
    assert test_app.session_state["nav"] == "Chat" or str(test_app.query_params["nav"]) in {"chat", "['chat']"}
