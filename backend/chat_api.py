"""Pure Chat request handling for FastAPI.

The owning application supplies stores and model data. There is intentionally
no import of the FastAPI application here: no circular initialization and no
second channel for local persistence.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from typing import Any, Callable, Iterator, Optional

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from ai_engine.chat.attachments import Attachment, AttachmentExtractor
from ai_engine.chat.crisis import build_crisis_response
from ai_engine.chat.notes import LocalNotesStore
from ai_engine.chat.consent import ConsentStore
from ai_engine.life_map.service import LifeMapService
from ai_engine.personalization.mood import estimate_mood
from ai_engine.personalization.safety import is_crisis_message
from backend.chat_runtime import ChatRuntime, HistoryStore

WELCOME_TEXT = "Hi, I’m here with you.\nWhat’s been on your mind today?"


class ChatServices:
    def __init__(
        self,
        *,
        consent: ConsentStore,
        history: HistoryStore,
        settings: Any,
        engine_getter: Callable[[], Any],
        life_map_getter: Callable[[], LifeMapService],
    ):
        self.consent = consent
        self.history = history
        self.settings = settings
        self.engine_getter = engine_getter
        self.life_map_getter = life_map_getter
        self.sessions: dict[str, ChatSession] = {}
        self.sessions_lock = threading.RLock()
        self.runtime = ChatRuntime(consent, history, engine_getter)
        self.runtime.configure(settings)


class ChatSession:
    def __init__(self, session_id: str, *, fixture: bool = False):
        self.session_id = session_id
        self.fixture = fixture
        self.messages: list[dict[str, Any]] = []
        self.crisis_latched = False
        self.lock = threading.RLock()


class TurnRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    session_id: Optional[str] = Field(default=None, max_length=200)
    message: str = Field(min_length=1, max_length=8000)
    attachment_text: Optional[str] = Field(default=None, max_length=40000)
    attachment_name: Optional[str] = Field(default=None, max_length=255)
    attachment_acknowledged: bool = False
    voice_confidence: Optional[float] = Field(default=None, ge=0, le=1)
    retry: bool = False


class SessionRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=200)


class ChatController:
    def __init__(self, services: ChatServices):
        self.services = services

    @property
    def sessions(self) -> dict[str, ChatSession]:
        return self.services.sessions

    @property
    def runtime(self) -> ChatRuntime:
        return self.services.runtime

    def session(self, session_id: Optional[str], *, fixture: bool = False) -> ChatSession:
        import uuid
        with self.services.sessions_lock:
            if session_id and session_id in self.sessions:
                return self.sessions[session_id]
            session = ChatSession(session_id or str(uuid.uuid4()), fixture=fixture)
            session.messages = [{"role": "assistant", "content": WELCOME_TEXT, "time": clock(), "welcome": "true"}]
            self.sessions[session.session_id] = session
            if len(self.sessions) > 128:
                for old in list(self.sessions)[:len(self.sessions) - 128]:
                    self.sessions.pop(old, None)
            return session

    def bootstrap(self, session_id: Optional[str] = None, fixture: Optional[str] = None) -> dict[str, Any]:
        reference = fixture in {"reference", "chat", "1"}
        if not session_id and not reference and self.services.consent.get("local").save_history:
            saved = self.services.history.read()
            session_id = saved.get("session_id") or None
        session = self.session(session_id, fixture=reference)
        if saved := (self.services.history.read() if session_id and not reference else {}):
            if saved.get("session_id") == session.session_id:
                session.messages = saved["messages"]
                session.crisis_latched = bool(saved["crisis"])
        return {"session_id": session.session_id, "messages": list(session.messages), "provider": self.runtime.status(reference), "consent": self.services.consent.get("local").as_dict(), "fixture": reference, "crisis": session.crisis_latched}

    def prepare(self, request: TurnRequest) -> tuple[ChatSession, TurnRequest]:
        message = request.message.strip()
        if not message:
            raise HTTPException(400, "Please enter a message.")
        consent = self.services.consent.get("local")
        if request.attachment_text and not consent.attachments:
            raise HTTPException(403, "Enable attachments in Settings → Privacy & consent first.")
        if request.attachment_text and not request.attachment_acknowledged:
            raise HTTPException(400, "Acknowledge the attachment before sharing its extracted text.")
        session = self.session(request.session_id)
        if request.retry:
            index = latest_user(session.messages)
            if index is None:
                raise HTTPException(400, "There is no message to retry.")
            message = str(session.messages[index]["content"])
            # Keep the chosen preceding user turn and discard only its response
            # and later messages. Typed text is not duplicated by Retry.
            session.messages = session.messages[:index]
            request = request.model_copy(update={"message": message, "retry": False})
        session.messages.append({"role": "user", "content": message, "time": clock()})
        return session, request

    def turn(self, request: TurnRequest) -> Iterator[dict[str, Any]]:
        session, request = self.prepare(request)
        if is_crisis_message(request.message) or session.crisis_latched:
            session.crisis_latched = True
            self.abandon_pending()
            text = build_crisis_response()
            yield self.complete(session, text=text, provider="safety", crisis=True)
            return
        attachment = Attachment(request.attachment_name or "attachment.txt", "text/plain", request.attachment_text, len(request.attachment_text.encode("utf-8"))) if request.attachment_text else None
        try:
            for event in self.runtime.stream(session.session_id, session.messages, fixture=session.fixture, attachment=attachment, learning_eligible=request.voice_confidence is None or request.voice_confidence >= .6):
                if event["event"] == "delta":
                    yield self.payload(session) | {"event": "delta", "text": event["text"]}
                elif event["event"] == "error":
                    yield self.payload(session) | {"event": "error", "error": event["error"]}
                else:
                    yield self.complete(session, text=str(event.get("text") or ""), provider=str(event.get("provider") or "offline"), cancelled=bool(event.get("cancelled")))
                    if not event.get("cancelled"):
                        self.ingest(request)
        except RuntimeError as exc:
            yield self.payload(session) | {"event": "error", "error": str(exc)}

    def synchronous(self, request: TurnRequest) -> dict[str, Any]:
        for item in self.turn(request):
            if item["event"] in {"complete", "cancelled"}:
                return item
            if item["event"] == "error":
                raise HTTPException(503, item["error"])
        raise HTTPException(503, "No safe response was completed. Please try again.")

    def stream(self, request: TurnRequest):
        try:
            for item in self.turn(request):
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
        except HTTPException as exc:
            yield f"data: {json.dumps({'event': 'error', 'error': str(exc.detail)}, ensure_ascii=False)}\n\n"
        except GeneratorExit:
            self.runtime.cancel(request.session_id or "")
            raise
        yield f'data: {{"event": "done"}}\n\n'

    def response(self, request: Iterator[str]):
        from fastapi.responses import StreamingResponse
        return StreamingResponse(request, media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    def cancel(self, session_id: str) -> dict[str, bool]:
        self.runtime.cancel(session_id)
        return {"cancelled": True}

    def reset(self, session_id: str) -> dict[str, Any]:
        session = self.session(session_id)
        self.cancel(session.session_id)
        with session.lock:
            self.services.history.clear()
            session.messages = [{"role": "assistant", "content": WELCOME_TEXT, "time": clock(), "welcome": "true"}]
            session.crisis_latched = False
            session.fixture = False
            if self.services.consent.get("local").save_history:
                self.save(session)
        return self.payload(session) | {"event": "reset"}

    def complete(self, session: ChatSession, *, text: str, provider: str, cancelled: bool = False, crisis: bool = False) -> dict[str, Any]:
        with session.lock:
            if text.strip():
                session.messages.append({"role": "assistant", "content": text.strip(), "time": clock(), **({"cancelled": "true"} if cancelled else {})})
            session.crisis_latched = session.crisis_latched or crisis
            if self.services.consent.get("local").save_history and not session.fixture:
                self.save(session)
        return self.payload(session) | {"event": "cancelled" if cancelled else "complete", "reply": text, "provider": provider, "cancelled": cancelled}

    def save(self, session: ChatSession) -> None:
        self.services.history.write(session_id=session.session_id, messages=session.messages, crisis=session.crisis_latched)

    def payload(self, session: ChatSession) -> dict[str, Any]:
        return {"session_id": session.session_id, "messages": list(session.messages), "crisis": session.crisis_latched}

    def abandon_pending(self) -> None:
        engine = self.services.engine_getter()
        if engine:
            try:
                engine.abandon_pending()
            except Exception:
                pass

    def ingest(self, request: TurnRequest) -> None:
        try:
            life = self.services.life_map_getter()
            life.set_cloud_ai_consent(self.services.consent.get("local").cloud_ai)
            life.ingest_message(request.message, mood_score=float(estimate_mood(request.message)), is_crisis=False)
        except Exception:
            pass


def register_chat_routes(app: Any, services: ChatServices) -> None:
    controller = ChatController(services)
    app.state.chat = controller
    app.get("/api/chat/bootstrap", response_model=None)(controller.bootstrap)
    app.post("/api/chat/turn", response_model=None)(controller.synchronous)

    def stream(request: TurnRequest):
        return controller.response(controller.stream(request))
    app.post("/api/chat/stream")(stream)
    def cancel(request: SessionRequest) -> dict[str, bool]:
        return controller.cancel(request.session_id)

    def reset(request: SessionRequest) -> dict:
        return controller.reset(request.session_id)

    app.post("/api/chat/cancel")(cancel)
    app.post("/api/chat/reset")(reset)


def latest_user(messages: list[dict[str, Any]]) -> Optional[int]:
    return next((index for index in range(len(messages) - 1, -1, -1) if messages[index].get("role") == "user"), None)


def clock() -> str:
    return datetime.now().strftime("%I:%M %p").lstrip("0")
