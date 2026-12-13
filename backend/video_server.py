"""Dedicated FastAPI media transport used by the Next.js Video page."""

from __future__ import annotations

import os

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ai_engine.chat.notes import LocalNotesStore
from ai_engine.video_chat.config import VideoConfig
from ai_engine.video_chat.router import Registry, create_app
from ai_engine.video_chat.storage import TwinBridge


config = VideoConfig.from_env()
registry = Registry(config)
app = create_app(config, registry=registry)
web_origin = os.getenv("MINDMATE_WEB_ORIGIN", "http://localhost:3000")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[web_origin, "http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.post("/session")
def create_session() -> JSONResponse:
    """Create a capability-scoped media session for one browser tab."""

    notes = LocalNotesStore(config.data_dir.parent / "chat_notes.sqlite3")
    try:
        from ai_engine.personalization.runtime import open_local_engine

        engine = open_local_engine(async_updates=False)
        twin = TwinBridge(engine)
    except Exception:
        twin = None
    session = registry.create(notes=notes, twin=twin)
    return JSONResponse({"id": session.id, "cap": session.cap})


__all__ = ["app"]
