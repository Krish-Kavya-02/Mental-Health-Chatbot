"""Orchestration boundary from a chat message to Life Map state."""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from ..personalization.safety import is_crisis_message
from .extractor import LifeEventExtractor
from .patterns import discover_patterns
from .store import LifeMapStore
from .models import LifeEvent

FEELINGS = ('Heavy', 'Low', 'Mixed', 'Okay', 'Good')


def _entry_fields(title: str, body: str, entry_date: str, feeling: Optional[str]) -> Dict[str, Any]:
    title, body = str(title or '').strip() or 'Untitled entry', str(body or '').strip()
    if len(title)>120 or not body or len(body)>20000:
        raise ValueError('Use a title of up to 120 characters and 1–20,000 characters of writing.')
    if date.fromisoformat(str(entry_date)).isoformat() != entry_date:
        raise ValueError('Choose a valid entry date.')
    if feeling not in (*FEELINGS,None):
        raise ValueError('Choose one of the optional feelings.')
    return {'title':title,'body':body,'entry_date':entry_date,'feeling':feeling}


class LifeMapService:
    """Consent-gated service used by the app and the Digital Twin."""

    def __init__(self, db_path: str, user_id: str = "local", extractor: Optional[LifeEventExtractor] = None, timezone_name: Optional[str] = None) -> None:
        self.user_id = user_id or "local"
        self.store = LifeMapStore(db_path)
        self.extractor = extractor or LifeEventExtractor(timezone=timezone_name)

    def save_journal_entry(self, *, title: str, body: str, entry_date: Optional[str] = None, feeling: Optional[str] = None, source: str = 'manual', source_note_id: Optional[int] = None) -> Dict[str, Any]:
        """An explicit private save. Never ingest, extract or enable consent."""
        fields = _entry_fields(title,body,entry_date or date.today().isoformat(),feeling)
        if source not in {'manual','chat_note'} or (source_note_id is not None and (source!='chat_note' or int(source_note_id)<1)):
            raise ValueError('Unsupported journal source.')
        return self.store.create_journal_entry(self.user_id,**fields,source=source,source_note_id=source_note_id)

    def journal_entries(self, **filters) -> Dict[str, Any]:
        return self.store.journal_entries(self.user_id,**filters)

    def update_journal_entry(self, entry_id: int, *, expected_updated_at: str, title: str, body: str, entry_date: str, feeling: Optional[str]) -> bool:
        fields = _entry_fields(title,body,entry_date,feeling)
        return self.store.update_journal_entry(self.user_id,entry_id,**fields,expected_updated_at=expected_updated_at)

    def delete_journal_entry(self, entry_id: int, *, expected_updated_at: str) -> bool:
        return self.store.delete_journal_entry(self.user_id,entry_id,expected_updated_at)

    @property
    def consented(self) -> bool:
        return self.store.consent(self.user_id)

    def set_consent(self, granted: bool) -> None:
        self.store.set_consent(self.user_id, granted)

    def set_cloud_ai_consent(self, granted: bool) -> None:
        """Propagate reply-cloud consent to the optional extractor only."""

        setter = getattr(self.extractor, "set_cloud_consent", None)
        if callable(setter):
            setter(bool(granted))

    def ingest_message(self, message: str, mood_score: Optional[float] = None, is_crisis: Optional[bool] = None, observed_at: Optional[datetime] = None) -> Dict[str, Any]:
        if not self.consented:
            return {"status": "consent_required", "events": [], "context": {}}
        text = str(message or "").strip()
        if not text:
            return {"status": "empty", "events": [], "context": {}}
        crisis = bool(is_crisis if is_crisis is not None else is_crisis_message(text))
        stamp = observed_at or datetime.now(timezone.utc)
        # Crisis turns are retained only as a flagged numeric observation, not
        # as searchable text or Twin training data.
        message_id = None if crisis else self.store.add_message(self.user_id, text, mood_score, crisis, stamp.isoformat())
        if mood_score is not None:
            self.store.add_mood_sample(self.user_id, float(mood_score), crisis, stamp.isoformat())
        if crisis:
            return {"status": "safety_bypassed", "events": [], "context": {"events": []}}
        events = self.extractor.extract(text, stamp)
        stored: List[Dict[str, Any]] = []
        for event in events:
            event_id = self.store.add_event(self.user_id, event, message_id)
            event.event_id = event_id
            stored.append(event.to_dict())
            self._schedule_for_event(event_id, event)
        return {"status": "stored", "events": stored, "context": self.context()}

    def _schedule_for_event(self, event_id: int, event: Any) -> None:
        target = event.event_date or event.deadline
        if not target:
            return
        try:
            due = datetime.fromisoformat(str(target)).replace(tzinfo=timezone.utc) + timedelta(days=1)
        except ValueError:
            return
        kind = str(event.event_type or "event").replace("_", " ")
        question = f"How did {kind} go? You mentioned: {event.description}"
        self.store.schedule_followup(self.user_id, event_id, due.isoformat(), question)

    def context(self, limit: int = 8) -> Dict[str, Any]:
        if not self.consented:
            return {"events": [], "consented": False}
        events = self.store.list_events(self.user_id, limit=limit)
        safe = []
        for event in events:
            if float(event.get("confidence") or 0) < 0.6:
                continue
            safe.append({key: event.get(key) for key in ("id", "event_type", "description", "event_date", "deadline", "relationship", "concern", "confidence", "evidence")})
        return {"events": safe, "consented": True}

    def discover_patterns(self, minimum_samples: int = 12, alpha: float = 0.05) -> List[Dict[str, Any]]:
        if not self.consented:
            return []
        results = discover_patterns(self.store.list_events(self.user_id, limit=1000), self.store.list_mood_samples(self.user_id), minimum_samples=minimum_samples, alpha=alpha)
        self.store.save_patterns(self.user_id, results)
        return [result.to_dict() for result in results]

    def patterns(self) -> List[Dict[str, Any]]:
        return self.store.list_patterns(self.user_id)

    def due_followups(self, now: Optional[str] = None) -> List[Dict[str, Any]]:
        stamp = now or datetime.now(timezone.utc).isoformat()
        return self.store.due_followups(self.user_id, stamp)

    def mark_followup_notified(self, followup_id: int) -> bool:
        return self.store.mark_followup_notified(self.user_id,followup_id)

    def delete_event(self, event_id: int) -> bool:
        return self.store.delete_event(self.user_id, int(event_id))

    def correct_event(self, event_id: int, *, description: str, event_date: Optional[str], deadline: Optional[str], relationship: Optional[str], concern: Optional[str]) -> bool:
        description = str(description or '').strip()
        if not description or len(description)>500:
            raise ValueError('Use a description of 1–500 characters.')
        for value in (event_date,deadline):
            if value and date.fromisoformat(value).isoformat()!=value:
                raise ValueError('Use valid dates in YYYY-MM-DD format.')
        changed = self.store.update_event(self.user_id, int(event_id), description=description, event_date=event_date, deadline=deadline, relationship=relationship, concern=concern)
        if not changed:
            return False
        # Corrections change the event feature/date, so old derived results are
        # no longer valid even though the memory itself remains active.
        self.store.invalidate_event_derivatives(self.user_id, int(event_id))
        current = next((row for row in self.memories() if row['id']==int(event_id)),None)
        if current is not None:
            self._schedule_for_event(int(event_id),LifeEvent(event_type=current['event_type'],description=current['description'],evidence=current['evidence'],confidence=current['confidence'],event_date=event_date,deadline=deadline))
        return True

    def memories(self) -> List[Dict[str, Any]]:
        return self.store.list_events(self.user_id, limit=1000)


__all__ = ["LifeMapService"]
