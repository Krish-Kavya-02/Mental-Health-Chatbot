"""FastAPI application factory for the React migration."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ai_engine.chat.attachments import AttachmentError, AttachmentExtractor
from ai_engine.chat.crisis import VERIFIED_CRISIS_RESOURCES
from ai_engine.chat.network import chat_stt_adapter
from ai_engine.chat.stt import SharedSTTAdapter
from backend.chat_api import ChatServices, register_chat_routes
from backend.data_api import register_data_routes
from backend.services import AppServices
from backend.settings_api import register_settings_routes


def create_app(services: Any = None) -> FastAPI:
    """Construct an app whose routes all use the same local service container."""
    if services is None:
        services = AppServices(Path(os.getenv("MINDMATE_DATA_DIR") or Path(__file__).resolve().parents[1] / "ai_engine" / "data"))
    app = FastAPI(title="MindMate API", version="2.0.0", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.services = services
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[os.getenv("MINDMATE_WEB_ORIGIN", "http://localhost:3000")],
        allow_origin_regex=r"https?://(?:localhost|127\.0\.0\.1)(?::\d+)?$",
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.middleware("http")
    async def privacy_headers(request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "service": "mindmate-api", "version": app.version}

    @app.get("/api/crisis-resources")
    def crisis_resources():
        return {"resources": [{"name": item.name, "region": item.region, "contact": item.contact, "url": item.url} for item in VERIFIED_CRISIS_RESOURCES]}

    register_chat_routes(app, ChatServices(
        consent=services.consent,
        history=services.history,
        settings=services.settings,
        engine_getter=services.engine,
        life_map_getter=services.life_map,
    ))
    register_data_routes(app, services)
    register_settings_routes(app, services)

    @app.post("/api/attachments/extract")
    async def attachment(file: UploadFile = File(...)) -> JSONResponse:
        if not services.consent_state().attachments:
            raise HTTPException(403, "Enable attachments in Settings → Privacy & consent first.")
        try:
            data = await file.read(5 * 1024 * 1024 + 1)
            if len(data) > 5 * 1024 * 1024:
                raise AttachmentError("Attachments must be 5 MB or smaller.")
            item = AttachmentExtractor(max_bytes=5 * 1024 * 1024, max_text_chars=20_000, reject_oversize=True).extract_bytes(data, name=file.filename or "attachment.txt", media_type=file.content_type)
            return JSONResponse(item.as_dict())
        except AttachmentError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/chat/dictate")
    async def dictate(file: UploadFile = File(...), permission_stamp: str | None = None) -> dict[str, Any]:
        state = services.consent_state()
        if permission_stamp is not None and permission_stamp != state.updated_at:
            raise HTTPException(403, "Voice permissions changed. No audio or transcript was sent. Review Settings and record again.")
        use_groq = bool(state.voice_groq)
        local_model = os.getenv("MINDMATE_WHISPER_MODEL") or os.getenv("WHISPER_MODEL_PATH") or ""
        if not use_groq and not local_model:
            raise HTTPException(403, "Enable Groq voice consent and add a key, or configure local Whisper. No audio was sent.")
        audio = await file.read(10 * 1024 * 1024 + 1)
        if not audio or len(audio) > 10 * 1024 * 1024:
            raise HTTPException(400, "The recording must contain speech and be smaller than 10 MB.")
        allowed = lambda: bool(services.consent_state().voice_groq and services.consent_state().updated_at == state.updated_at)
        local_audio = None
        audio_value: Any = audio
        if local_model and not use_groq:
            import tempfile
            handle = tempfile.NamedTemporaryFile(prefix="mindmate-dictate-", suffix=".webm", delete=False)
            local_audio = Path(handle.name)
            with handle:
                handle.write(audio)
            audio_value = str(local_audio)
        try:
            from ai_engine.video_chat.speech import WhisperTranscriptionAdapter
            local = WhisperTranscriptionAdapter(local_model) if local_model else None
            try:
                result = SharedSTTAdapter(local=local, groq=chat_stt_adapter(allowed=allowed).groq).transcribe(audio_value, send_to_groq=use_groq, filename=file.filename or "dictation.webm", media_type=file.content_type)
            finally:
                if local_audio is not None:
                    local_audio.unlink(missing_ok=True)
        except Exception as exc:
            raise HTTPException(503, "Dictation is unavailable. You can keep typing instead.") from exc
        if use_groq and not allowed():
            raise HTTPException(403, "Voice permission changed during transcription. No transcript was returned or sent.")
        if not result.text:
            return {"available": False, "text": "", "confidence": None, "message": result.error or "I did not catch clear words. Try again or type instead."}
        return {"available": bool(result.available), "text": result.text, "confidence": result.confidence, "backend": result.backend, "message": "Dictation transcribed. You can review or send the message."}

    return app
