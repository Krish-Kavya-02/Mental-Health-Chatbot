"""Local Journal, Notes, Insights and Twin API routes."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional

from fastapi import HTTPException, Query
from pydantic import BaseModel, Field
from ai_engine.life_map.service import FEELINGS


class NoteRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    body: str = Field(default="", max_length=20000)


class JournalRequest(BaseModel):
    title: str = Field(default="Untitled entry", max_length=120)
    body: str = Field(min_length=1, max_length=20000)
    entry_date: Optional[str] = None
    feeling: Optional[str] = None


class JournalUpdate(JournalRequest):
    expected_updated_at: str = Field(min_length=1)


class ContextConsent(BaseModel):
    granted: bool


class ContextCorrection(BaseModel):
    description: str = Field(min_length=1, max_length=500)
    event_date: Optional[str] = None
    deadline: Optional[str] = None
    relationship: Optional[str] = Field(default=None, max_length=150)
    concern: Optional[str] = Field(default=None, max_length=500)


def register_data_routes(app: Any, services: Any) -> None:
    @app.get("/api/notes")
    def notes(query: str = "", limit: int = Query(100, ge=1, le=1000)):
        return { "notes": [item.as_dict() for item in services.notes.list(limit=limit, query=query.strip() or None)] }

    @app.post("/api/notes")
    def create_note(request: NoteRequest):
        return {"note": services.notes.create(request.title, request.body).as_dict()}

    @app.patch("/api/notes/{note_id}")
    def edit_note(note_id: int, request: NoteRequest):
        result = services.notes.update(note_id, request.title, request.body)
        if result is None:
            raise HTTPException(404, "Note not found.")
        return {"note": result.as_dict()}

    @app.delete("/api/notes/{note_id}")
    def remove_note(note_id: int):
        if services.notes.delete(note_id):
            return {"deleted": True}
        raise HTTPException(404, "Note not found.")

    @app.post("/api/notes/{note_id}/journal")
    def note_to_journal(note_id: int):
        note = services.notes.get(note_id)
        if note is None:
            raise HTTPException(404, "Note not found.")
        try:
            return {"entry": services.life_map().save_journal_entry(title=note.title, body=note.body, source="chat_note", source_note_id=note.id)}
        except Exception as exc:
            raise HTTPException(503, "The note could not be copied to Journal.") from exc

    @app.get("/api/journal")
    def journal(query: str = "", since: Optional[str] = None, until: Optional[str] = None, feeling: Optional[str] = None, limit: int = Query(10, ge=1, le=100), offset: int = Query(0, ge=0)):
        # Empty query params arrive as "" and must not filter rows out.
        query = (query or "").strip()
        since = since or None
        until = until or None
        feeling = feeling or None
        if feeling and feeling not in FEELINGS:
            raise HTTPException(400, "Unknown feeling.")
        try:
            return services.life_map().journal_entries(query=query, since=since, until=until, feeling=feeling, limit=limit, offset=offset)
        except Exception as exc:
            raise HTTPException(503, "Journal entries could not be read.") from exc

    @app.post("/api/journal")
    def create_journal(request: JournalRequest):
        try:
            return {"entry": services.life_map().save_journal_entry(**request.model_dump())}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(503, "This entry could not be saved.") from exc

    @app.patch("/api/journal/{entry_id}")
    def edit_journal(entry_id: int, request: JournalUpdate):
        fields = request.model_dump(exclude={"expected_updated_at"})
        fields["entry_date"] = fields["entry_date"] or date.today().isoformat()
        try:
            changed = services.life_map().update_journal_entry(entry_id, expected_updated_at=request.expected_updated_at, **fields)
            if not changed:
                raise HTTPException(409, "This entry changed or was removed. Refresh before editing it.")
            return {"updated": True}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(503, "This entry could not be updated.") from exc

    @app.delete("/api/journal/{entry_id}")
    def delete_journal(entry_id: int, expected_updated_at: str = Query(..., min_length=1)):
        try:
            if not services.life_map().delete_journal_entry(entry_id, expected_updated_at=expected_updated_at):
                raise HTTPException(409, "This entry changed or was already removed.")
            return {"deleted": True}
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(503, "This entry could not be deleted.") from exc

    @app.get("/api/journal/context")
    def journal_context():
        return context(services)

    @app.patch("/api/journal/context/consent")
    def update_context_consent(request: ContextConsent):
        services.life_map().set_consent(request.granted)
        return context(services)

    @app.patch("/api/journal/context/{event_id}")
    def correct_context(event_id: int, request: ContextCorrection):
        try:
            if not services.life_map().correct_event(event_id, **request.model_dump()):
                raise HTTPException(404, "This context no longer exists.")
            return {"updated": True}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(503, "The context could not be corrected.") from exc

    @app.delete("/api/journal/context/{event_id}")
    def delete_context(event_id: int):
        try:
            if not services.life_map().delete_event(event_id):
                raise HTTPException(404, "This context no longer exists.")
            return {"deleted": True}
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(503, "The context could not be removed.") from exc

    @app.get("/api/insights")
    def insights(period: str = "Past 30 days"):
        engine = services.engine()
        if engine is None:
            return {"available": False, "sample_count": 0, "samples": [], "styles": [], "source": "message estimates", "error": "Local insights are unavailable."}
        if period not in {"Past 7 days", "Past 30 days", "All saved data"}:
            raise HTTPException(400, "Unknown insight period.")
        days = 7 if period == "Past 7 days" else 30 if period == "Past 30 days" else None
        now = datetime.now(timezone.utc)
        try:
            return {"available": True, **engine.store.load_insight_records(engine.user_id, since=(now - timedelta(days=days)).isoformat() if days else None, until=now.isoformat())}
        except Exception:
            return {"available": False, "sample_count": 0, "samples": [], "styles": [], "source": "message estimates", "error": "Saved insights could not be read."}

    @app.get("/api/twin")
    def twin():
        engine = services.engine()
        if engine is None:
            return {"available": False, "total_scored": 0, "arms": {}, "samples": [], "events": [], "memories": [], "disclaimer": "Local Twin storage is unavailable."}
        try:
            from ai_engine.video_chat.storage import TwinBridge
            panel = engine.get_panel_data()
            return {"available": True, "total_scored": int(panel.total_scored), "arms": panel.arms, "twin": panel.twin, "positive_associations": panel.positive_associations, "samples": engine.mood_history(limit=24), "events": [row for row in engine.journey_events(limit=16) if not row.get("was_crisis")], "memories": TwinBridge(engine).list(), "disclaimer": panel.disclaimer}
        except Exception:
            return {"available": False, "total_scored": 0, "arms": {}, "samples": [], "events": [], "memories": [], "disclaimer": "Saved Twin data could not be read."}

    @app.delete("/api/twin/memories/{memory_id}")
    def remove_twin_memory(memory_id: int):
        engine = services.engine()
        if engine is None:
            raise HTTPException(503, "Local Twin storage is unavailable.")
        try:
            from ai_engine.video_chat.storage import TwinBridge
            if not TwinBridge(engine).delete(memory_id):
                raise HTTPException(404, "This Twin memory was already removed.")
            return {"deleted": True}
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(503, "The memory could not be removed.") from exc

    @app.post("/api/twin/reset")
    def reset_twin():
        engine = services.engine()
        if engine is None:
            raise HTTPException(503, "Local Twin storage is unavailable.")
        try:
            engine.reset()
            return {"reset": True}
        except Exception as exc:
            raise HTTPException(503, "Twin personalization could not be reset.")


def context(services: Any) -> dict:
    service = services.life_map()
    return {"consented": service.consented, "events": service.memories() if service.consented else [], "patterns": service.patterns() if service.consented else [], "followups": service.due_followups() if service.consented else []}
