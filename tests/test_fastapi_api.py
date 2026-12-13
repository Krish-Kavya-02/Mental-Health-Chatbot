"""Behavior checks for the React-facing FastAPI boundary."""
from __future__ import annotations

from fastapi.testclient import TestClient
from tests.fastapi_fixtures import isolated_client


def client(tmp_path, monkeypatch):
    return isolated_client(tmp_path, monkeypatch)


def test_chat_bootstrap_turn_crisis_and_reset_are_session_scoped(tmp_path, monkeypatch):
    with client(tmp_path, monkeypatch) as http:
        bootstrap = http.get("/api/chat/bootstrap").json()
        sid = bootstrap["session_id"]
        assert bootstrap["messages"][0]["role"] == "assistant"

        reply = http.post("/api/chat/turn", json={"session_id": sid, "message": "I feel overwhelmed by work"})
        assert reply.status_code == 200
        assert reply.json()["messages"][-2]["content"] == "I feel overwhelmed by work"
        assert reply.json()["provider"] == "offline"

        crisis = http.post("/api/chat/turn", json={"session_id": sid, "message": "I want to end my life"})
        assert crisis.status_code == 200
        assert crisis.json()["crisis"] is True
        assert "14416" in crisis.json()["reply"]
        assert http.post("/api/chat/turn", json={"session_id": sid, "message": "hello"}).json()["crisis"] is True
        reset = http.post("/api/chat/reset", json={"session_id": sid})
        assert reset.status_code == 200
        assert len(reset.json()["messages"]) == 1


def test_notes_journal_consent_and_attachment_flows(tmp_path, monkeypatch):
    with client(tmp_path, monkeypatch) as http:
        note = http.post("/api/notes", json={"title": "A note", "body": "Keep this locally."})
        assert note.status_code == 200
        note_id = note.json()["note"]["id"]
        assert http.get("/api/notes").json()["notes"][0]["body"] == "Keep this locally."
        assert http.delete(f"/api/notes/{note_id}").json() == {"deleted": True}

        entry = http.post("/api/journal", json={"title": "Small step", "body": "I took a short walk.", "entry_date": "2026-11-02", "feeling": "Good"})
        assert entry.status_code == 200
        saved = http.get("/api/journal").json()["entries"][0]
        updated = http.patch(f"/api/journal/{saved['id']}", json={"title": "Small step", "body": "I took a longer walk.", "entry_date": "2026-11-02", "feeling": "Good", "expected_updated_at": saved["updated_at"]})
        assert updated.status_code == 200
        assert http.delete(f"/api/journal/{saved['id']}?expected_updated_at={saved['updated_at']}").status_code == 409
        consent = http.patch("/api/consent", json={"twin_learning": True, "attachments": True})
        assert consent.status_code == 200
        attachment = http.post("/api/attachments/extract", files={"file": ("reflection.txt", b"A safe reflection", "text/plain")})
        assert attachment.status_code == 200
        assert attachment.json()["text"] == "A safe reflection"


def test_stream_endpoint_emits_a_complete_turn(tmp_path, monkeypatch):
    import json
    with client(tmp_path, monkeypatch) as http:
        sid = http.get("/api/chat/bootstrap").json()["session_id"]
        response = http.post("/api/chat/stream", json={"session_id": sid, "message": "Please go slowly"})
        assert response.status_code == 200
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        assert events[-1]["event"] == "done"
        complete = next(item for item in events if item.get("event") == "complete")
        assert complete["reply"]
        assert complete["provider"] == "offline"
