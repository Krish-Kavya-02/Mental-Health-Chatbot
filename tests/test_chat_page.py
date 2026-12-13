from __future__ import annotations

import time
from pathlib import Path

import pytest

from ai_engine.chat_page import _privacy_copy, provider_status
from ai_engine.chat.stt import GroqWhisperAdapter
from ai_engine.chat.consent import ConsentState


@pytest.fixture(autouse=True)
def isolated_chat_account(tmp_path, monkeypatch):
    import ai_engine.chat_page as chat
    from ai_engine.llm.oauth import ChatGPTOAuthClient
    from ai_engine.llm.storage import CredentialStore, InMemoryBackend
    store = CredentialStore(backend=InMemoryBackend())
    monkeypatch.setattr(chat, "ChatGPTOAuthClient", lambda **kwargs: ChatGPTOAuthClient(storage=store))
    monkeypatch.setattr(chat, "CONSENT_PATH", tmp_path / "consent.json")
    monkeypatch.setattr(chat, "NOTES_PATH", tmp_path / "notes.sqlite3")
    monkeypatch.setattr(chat, "HISTORY_PATH", tmp_path / "history.json")
    yield store


@pytest.mark.parametrize("consented", [True, False])
def test_saved_oauth_account_and_shared_consent_drive_chat_badge(isolated_chat_account, consented):
    from streamlit.testing.v1 import AppTest
    import ai_engine.chat_page as chat
    from ai_engine.chat.consent import ConsentStore
    from ai_engine.llm.oauth import PLAN_SCOPE
    isolated_chat_account.save_record("fake-account", {"access_token":"test-only-not-real", "scopes":[PLAN_SCOPE]})
    ConsentStore(chat.CONSENT_PATH).update("local", cloud_ai=consented)
    test_app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ai_engine/app.py"), default_timeout=30)
    test_app.query_params["nav"] = "chat"
    test_app.run()
    assert not test_app.exception
    markup = "\n".join(item.value for item in test_app.markdown)
    assert ("Private · Cloud AI" in markup) == consented
    labels = {button.label for button in test_app.button}
    assert ("Connect ChatGPT" in labels) != consented


def test_crisis_followup_greeting_stays_local_and_latched(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import ai_engine.chat_page as chat
    test_app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ai_engine/app.py"), default_timeout=30)
    test_app.query_params["fixture"] = "reference"
    test_app.run()
    test_app.chat_input[0].set_value("I want to kill myself")
    for _ in range(10):
        time.sleep(.05)
        test_app.run()
        if not test_app.session_state["mm_streaming"]:
            break
    assert test_app.session_state["mm_crisis_latch"]
    monkeypatch.setattr(chat, "_provider_for", lambda *_: pytest.fail("latched follow-up must stay local"))
    test_app.chat_input[0].set_value("Hello there")
    test_app.run()
    assert not test_app.exception
    assert "14416" in test_app.session_state["mm_messages"][-1]["content"]
    assert test_app.session_state["mm_crisis_latch"]


def test_reference_fixture_renders_without_exceptions():
    from streamlit.testing.v1 import AppTest

    app = Path(__file__).resolve().parents[1] / "ai_engine" / "app.py"
    test_app = AppTest.from_file(str(app), default_timeout=30)
    test_app.query_params["fixture"] = "reference"
    test_app.run()

    assert not test_app.exception
    labels = {button.label for button in test_app.button}
    # The reference already contains a user turn, so it is not a new chat.
    assert {"Help me unwind", "Sort through my thoughts", "Try a grounding exercise"}.isdisjoint(labels)
    assert len(test_app.chat_input) == 1
    markup = "\n".join(item.value for item in test_app.markdown)
    assert "Chat with MindMate" in markup
    assert "10:24 AM" in markup
    assert "10:25 AM" in markup
    assert "10:26 AM" in markup
    assert "Your space" in markup
    assert "Conversation notes" in markup


def test_new_chat_grounding_chip_works_without_a_provider():
    from streamlit.testing.v1 import AppTest

    app = Path(__file__).resolve().parents[1] / "ai_engine" / "app.py"
    test_app = AppTest.from_file(str(app), default_timeout=30)
    test_app.query_params["nav"] = "chat"
    test_app.run()
    next(button for button in test_app.button if button.label == "Try a grounding exercise").click()
    test_app.run()

    assert not test_app.exception
    markup = "\n".join(item.value for item in test_app.markdown)
    assert "5 things you can see" in markup
    assert not any(button.label == "Try a grounding exercise" for button in test_app.button)


def test_starters_hide_after_send_and_only_return_for_a_new_chat():
    from streamlit.testing.v1 import AppTest

    app = Path(__file__).resolve().parents[1] / "ai_engine" / "app.py"
    test_app = AppTest.from_file(str(app), default_timeout=30)
    test_app.query_params["nav"] = "chat"
    starters = {"Help me unwind", "Sort through my thoughts", "Try a grounding exercise"}
    test_app.run()
    assert starters.issubset({button.label for button in test_app.button})
    test_app.chat_input[0].set_value("Hello there")
    for _ in range(10):
        time.sleep(.05)
        test_app.run()
        assert starters.isdisjoint({button.label for button in test_app.button})
        if not test_app.session_state["mm_streaming"]:
            break
    assert not test_app.session_state["mm_streaming"]
    test_app.run()
    assert starters.isdisjoint({button.label for button in test_app.button})
    next(button for button in test_app.button if button.label == "New conversation").click()
    test_app.run()
    assert not test_app.exception
    assert starters.issubset({button.label for button in test_app.button})


def test_reference_send_finishes_an_offline_stream():
    from streamlit.testing.v1 import AppTest

    app = Path(__file__).resolve().parents[1] / "ai_engine" / "app.py"
    test_app = AppTest.from_file(str(app), default_timeout=30)
    test_app.query_params["fixture"] = "reference"
    test_app.run()
    test_app.chat_input[0].set_value("Hello there")
    for _ in range(8):
        time.sleep(0.05)
        test_app.run()
        if not test_app.session_state["mm_streaming"]:
            break

    assert not test_app.exception
    messages = list(test_app.session_state["mm_messages"])
    assert any(item.get("role") == "assistant" and "what's on your mind" in str(item.get("content", "")).lower() for item in messages)


def test_privacy_footer_copy_is_truthful():
    assert "sent securely" in _privacy_copy({"state": "cloud", "cloud_consent": True}).lower()
    assert "consent is off" in _privacy_copy({"state": "cloud", "cloud_consent": False}).lower()
    assert "nothing is being sent" in _privacy_copy({"state": "offline"}).lower()
    assert "nothing is being sent" in _privacy_copy({"state": "disconnected"}).lower()


def test_groq_adapter_rejects_unallowlisted_hosts():
    with pytest.raises(ValueError):
        GroqWhisperAdapter(api_key="fake", endpoint="https://unexpected.example/transcribe")


def test_consent_aliases_cover_the_chat_settings():
    state = ConsentState().with_updates(cloud_ai=True, voice_groq=True, save_history=True, twin_learning=True)
    assert state.is_granted("llm")
    assert state.is_granted("voice")
    assert state.is_granted("history")
    assert state.is_granted("twin_learning")


def test_settings_exposes_provider_consent_and_chatgpt_controls():
    from streamlit.testing.v1 import AppTest

    app = Path(__file__).resolve().parents[1] / "ai_engine" / "app.py"
    test_app = AppTest.from_file(str(app), default_timeout=30)
    test_app.query_params["nav"] = "settings"
    test_app.run()

    assert not test_app.exception
    labels = {button.label for button in test_app.button}
    assert "Continue with ChatGPT" in labels
    checkbox_labels = {checkbox.label for checkbox in test_app.checkbox}
    assert "Use a cloud AI provider for replies" in checkbox_labels
