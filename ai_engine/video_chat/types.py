"""Consent and lifecycle values shared by the local video-chat adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
from uuid import uuid4


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class ConsentState:
    """Explicit user permissions for a video-chat session.

    Processing is allowed only after ``granted`` is true.  Raw video and audio
    are transient inputs by default: the adapters never write them to disk and
    ``raw_media_storage`` remains false unless a caller explicitly changes it.
    ``transcript_storage`` is separate because a transcript can be sensitive
    even after the microphone buffer has been released.
    """

    granted: bool = False
    raw_media_storage: bool = False
    transcript_storage: bool = False
    granted_at: Optional[datetime] = None
    revoked_at: Optional[datetime] = None

    def grant(self, *, at: Optional[datetime] = None) -> None:
        self.granted = True
        self.granted_at = at or _utc_now()
        self.revoked_at = None

    def revoke(self, *, at: Optional[datetime] = None) -> None:
        self.granted = False
        self.revoked_at = at or _utc_now()

    @property
    def allows_processing(self) -> bool:
        return bool(self.granted)

    def require_processing(self) -> None:
        if not self.allows_processing:
            raise PermissionError("video-chat processing requires explicit user consent")


@dataclass
class SessionState:
    """Short-lived session metadata; no frame or audio payload is retained."""

    session_id: str = field(default_factory=lambda: uuid4().hex)
    consent: ConsentState = field(default_factory=ConsentState)
    active: bool = False
    created_at: datetime = field(default_factory=_utc_now)
    last_activity_at: Optional[datetime] = None
    frames_processed: int = 0
    audio_chunks_processed: int = 0

    def start(self) -> None:
        self.consent.require_processing()
        self.active = True
        self.last_activity_at = _utc_now()

    def stop(self) -> None:
        self.active = False
        self.last_activity_at = _utc_now()

    def record_frame(self) -> None:
        self._require_active()
        self.frames_processed += 1
        self.last_activity_at = _utc_now()

    def record_audio_chunk(self) -> None:
        self._require_active()
        self.audio_chunks_processed += 1
        self.last_activity_at = _utc_now()

    def _require_active(self) -> None:
        self.consent.require_processing()
        if not self.active:
            raise RuntimeError("video-chat session is not active")
