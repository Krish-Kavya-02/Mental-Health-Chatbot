"""Regression coverage for the FastAPI + React migration."""
from __future__ import annotations

import json
import threading
import pytest

import backend.main as backend
import backend.chat_api as chat_api
from tests.fastapi_fixtures import isolated_client


class Provider:
    """Blocks after the first sentence until cancelled, mirroring a live model."""

    def __init__(self):
        self.cancelled = threading.Event()
        self.cancel_requests: list[object] = []

    def stream(self, _messages, *, cancellation=None, **_kwargs):
        yield "A gentle first sentence. "
        # Hold the stream open so the Stop request can reach the runtime.  The
        # unfinished tail is never produced once cancellation arrives.
        while not self.cancelled.wait(0.05):
            if cancellation is not None and cancellation.is_cancelled():
                return

    def cancel(self, _request_id=None):
        self.cancel_requests.append(_request_id)
        self.cancelled.set()


class Engine:
    def __init__(self):
        self.began = self.completed = self.abandoned = 0

    def begin_turn(self, _text):
        self.began += 1
        return type("Decision", (), {"instruction": "be gentle"})()

    def complete_turn(self, _decision):
        self.completed += 1

    def abandon_pending(self):
        self.abandoned += 1


def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.settings_api.groq_configured", lambda: True)
    return isolated_client(tmp_path, monkeypatch, offline=False)


def test_provider_selection_does_not_toggle_security_consent(tmp_path, monkeypatch):
    with isolate(tmp_path, monkeypatch) as http:
        assert http.patch("/api/consent", json={"cloud_ai": True}).status_code == 409
        assert http.app.state.services.consent_state().cloud_ai is False
        http.patch("/api/consent", json={"save_history": True})
        assert http.post("/api/provider/switch", json={"provider": "chatgpt_oauth"}).status_code == 200
        assert http.app.state.services.consent_state().cloud_ai is False
        assert http.app.state.services.consent_state().save_history is True
        assert http.post("/api/provider/switch", json={"provider": "offline"}).status_code == 200


def test_history_requires_opt_in_and_restores_same_session(tmp_path, monkeypatch):
    with isolate(tmp_path, monkeypatch) as http:
        controller = http.app.state.chat
        sid = controller.bootstrap(None, None)["session_id"]
        controller.runtime.set_provider("offline")
        http.post("/api/chat/turn", json={"session_id": sid, "message": "Remember only if I choose"})
        assert not controller.services.history.path.exists()
        controller.sessions.clear()
        assert controller.bootstrap(None, None)["session_id"] != sid
        http.patch("/api/consent", json={"save_history": True})
        sid = controller.bootstrap(None, None)["session_id"]
        http.post("/api/chat/turn", json={"session_id": sid, "message": "A private saved line"})
        controller.sessions.clear()
        restored = http.get("/api/chat/bootstrap").json()
        assert restored["session_id"] == sid
        assert restored["messages"][-2]["content"] == "A private saved line"
        http.app.state.services.consent.update("local", save_history=False)
        controller.sessions.clear()
        assert http.get("/api/chat/bootstrap").json()["session_id"] != sid
        assert controller.services.history.path.exists()


def test_retry_replaces_only_last_exchange(tmp_path, monkeypatch):
    with isolate(tmp_path, monkeypatch) as http:
        http.app.state.chat.runtime.set_provider("offline")
        sid = http.get("/api/chat/bootstrap").json()["session_id"]
        first = http.post("/api/chat/turn", json={"session_id": sid, "message": "Work feels difficult"}).json()
        second = http.post("/api/chat/turn", json={"session_id": sid, "message": "Please try that again", "retry": True}).json()
        assert second["messages"] == first["messages"]


def test_missing_connected_provider_is_honest_error(tmp_path, monkeypatch):
    class OfflineCredentials:
        def status(self):
            return {"connected": False, "plan_access": False}
    monkeypatch.setattr("backend.chat_runtime.ChatGPTOAuthClient", OfflineCredentials)
    with isolate(tmp_path, monkeypatch) as http:
        http.app.state.chat.runtime.set_provider("chatgpt_oauth")
        sid = http.get("/api/chat/bootstrap").json()["session_id"]
        assert http.get("/api/chat/bootstrap").json()["provider"]["state"] == "disconnected"
        assert http.post("/api/chat/turn", json={"session_id": sid, "message": "hello"}).status_code == 503


def test_stream_cancel_finishes_and_preserves(tmp_path, monkeypatch):
    """Stop behaves as in the browser: the fetch is aborted, which closes the
    stream and cancels the active provider; only the safe prefix is kept."""
    with isolate(tmp_path, monkeypatch) as http:
        controller = http.app.state.chat
        controller.runtime.set_provider("chatgpt_oauth")
        provider = Provider()
        monkeypatch.setattr(controller.runtime, "connected", lambda: True)
        monkeypatch.setattr(controller.runtime, "_provider", lambda: provider)
        http.app.state.services.consent.update("local", cloud_ai=True)
        sid = controller.bootstrap(None, None)["session_id"]
        gen = controller.turn(chat_api.TurnRequest(session_id=sid, message="I feel anxious about work"))
        streamed = next(gen)
        # The delta prefix streams while the provider is still working.
        assert streamed["event"] == "delta" and streamed["text"] == "A gentle first sentence."
        # The same call the /api/chat/cancel endpoint makes; the browser's
        # Stop button also aborts the fetch, which lands in runtime.cancel.
        assert controller.cancel(sid) == {"cancelled": True}
        assert provider.cancelled.is_set()
        assert provider.cancel_requests
        events = list(gen)
        final = events[-1]
        assert final["event"] in {"complete", "cancelled"}
        assert final["reply"] == "A gentle first sentence."
        assert "The rest should stop here." not in final["reply"]
        kept = [item for item in controller.sessions[sid].messages if item["role"] == "assistant"]
        assert kept and kept[-1]["content"] == "A gentle first sentence."


def test_twin_learning_is_opt_in(tmp_path, monkeypatch):
    engine = Engine()
    with isolate(tmp_path, monkeypatch) as http:
        http.app.state.services._engine = engine
        http.app.state.chat.runtime.set_provider("offline")
        sid = http.get("/api/chat/bootstrap").json()["session_id"]
        http.post("/api/chat/turn", json={"session_id": sid, "message": "I feel anxious about work"})
        assert engine.began == 0
        http.patch("/api/consent", json={"twin_learning": True})
        http.post("/api/chat/turn", json={"session_id": sid, "message": "Work still feels difficult"})
        assert engine.began == 1 and engine.completed == 1


def test_attachment_denial_and_note_journal_handoff(tmp_path, monkeypatch):
    with isolate(tmp_path, monkeypatch) as http:
        assert http.post("/api/attachments/extract", files={"file": ("x.txt", b"private")}).status_code == 403
        http.patch("/api/consent", json={"attachments": True})
        assert http.post("/api/attachments/extract", files={"file": ("x.txt", b"private")}).status_code == 200
        note = http.post("/api/notes", json={"title": "Keep this", "body": "A chosen reflection"}).json()["note"]
        assert http.post(f"/api/notes/{note['id']}/journal").status_code == 200
        saved = http.get("/api/journal").json()["entries"][0]
        assert saved["source"] == "chat_note" and saved["source_note_id"] == note["id"]
        assert any(item["id"] == note["id"] for item in http.get("/api/notes").json()["notes"])


def test_dictation_checks_permission_before_transcription(tmp_path, monkeypatch):
    received = []

    class Speech:
        def transcribe(self, *args, **kwargs):
            received.append(kwargs)
            return type("Result", (), {"text": "A short dictation", "available": True, "confidence": .93, "backend": "groq", "error": ""})()

    class Wrapper:
        groq = Speech()
        def transcribe(self, *args, **kwargs):
            return self.groq.transcribe(*args, **kwargs)

    monkeypatch.setattr("backend.app.SharedSTTAdapter", lambda local=None, groq=None: Wrapper())
    monkeypatch.setattr("backend.app.chat_stt_adapter", lambda **_kwargs: Wrapper())
    with isolate(tmp_path, monkeypatch) as http:
        http.app.state.services.consent.update("local", voice_groq=True)
        denied = http.post("/api/chat/dictate", files={"file": ("speech.webm", b"synthetic audio")}, params={"permission_stamp": "stale"})
        assert denied.status_code == 403 and received == []
        result = http.post("/api/chat/dictate", files={"file": ("speech.webm", b"synthetic audio")})
        assert result.status_code == 200 and result.json()["text"] == "A short dictation"
        assert len(received) == 1
        http.app.state.services.consent.update("local", voice_groq=False)
        assert http.post("/api/chat/dictate", files={"file": ("speech.webm", b"synthetic audio")}).status_code == 403
        assert len(received) == 1


def test_provider_settings_require_https_and_hide_keys(tmp_path, monkeypatch):
    stored: dict[str, str] = {}

    class Store:
        def get_provider_secret(self, name):
            return stored.get(name)
        def set_provider_secret(self, name, value):
            stored[name] = value
        def delete_provider_secret(self, name):
            stored.pop(name, None)

    with isolate(tmp_path, monkeypatch) as http:
        # Patch after the isolated app exists so the route resolves this fake
        # instead of the fixture's empty store.
        monkeypatch.setattr("backend.settings_api.CredentialStore", Store)
        assert http.post("/api/settings/provider", json={"base_url": "http://remote.example/v1"}).status_code == 400
        response = http.post("/api/settings/provider", json={"base_url": "https://provider.example/v1", "model": "test-model", "api_key": "synthetic-test-key"})
        assert response.status_code == 200
        assert "synthetic-test-key" not in response.text
        assert stored["openai_compatible"] == "synthetic-test-key"
        assert http.get("/api/settings/provider").json()["configured"] is True
