"""Tiny JSON-backed consent state store for optional chat capabilities."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


_ALIASES = {
    "cloud": "cloud_ai",
    "cloud_ai": "cloud_ai",
    "llm": "cloud_ai",
    "provider": "cloud_ai",
    "voice": "voice_groq",
    "groq": "voice_groq",
    "groq_voice": "voice_groq",
    "voice_groq": "voice_groq",
    "history": "save_history",
    "save_history": "save_history",
    "chat_history": "save_history",
    "twin_learning": "twin_learning",
    "retrieval": "retrieval",
    "rag": "retrieval",
    "twin": "twin_context",
    "twin_context": "twin_context",
    "personalization": "twin_context",
    "attachments": "attachments",
    "attachment": "attachments",
    "notes": "notes",
    "local_notes": "notes",
}


@dataclass
class ConsentState:
    """Consent flags that are safe to persist and easy to inspect."""

    user_id: str = "default"
    retrieval: bool = False
    twin_context: bool = False
    twin_learning: bool = False
    cloud_ai: bool = False
    voice_groq: bool = False
    save_history: bool = False
    attachments: bool = False
    notes: bool = False
    updated_at: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def is_granted(self, feature: str) -> bool:
        key = _ALIASES.get(str(feature).strip().lower(), str(feature).strip().lower())
        if key == "twin_learning":
            return bool(self.twin_learning or self.twin_context)
        if key in {"retrieval", "twin_context", "cloud_ai", "voice_groq", "save_history", "attachments", "notes"}:
            return bool(getattr(self, key))
        return bool(self.extra.get(key, False))

    has = is_granted

    def has_consent(self, feature: str) -> bool:
        return self.is_granted(feature)

    @property
    def retrieval_enabled(self) -> bool:
        return self.retrieval

    @property
    def twin_enabled(self) -> bool:
        return self.twin_context or self.twin_learning

    @property
    def cloud_enabled(self) -> bool:
        return self.cloud_ai

    @property
    def voice_enabled(self) -> bool:
        return self.voice_groq

    @property
    def history_enabled(self) -> bool:
        return self.save_history

    @property
    def attachments_enabled(self) -> bool:
        return self.attachments

    @property
    def notes_enabled(self) -> bool:
        return self.notes

    def with_updates(self, **changes: Any) -> "ConsentState":
        values = self.as_dict()
        extras = dict(values.pop("extra", {}) or {})
        for key, value in changes.items():
            canonical = _ALIASES.get(str(key).strip().lower(), str(key).strip().lower())
            if canonical in {"retrieval", "twin_context", "twin_learning", "cloud_ai", "voice_groq", "save_history", "attachments", "notes"}:
                values[canonical] = bool(value)
                if canonical in {"twin_context", "twin_learning"}:
                    values["twin_context"] = bool(value)
                    values["twin_learning"] = bool(value)
            else:
                extras[canonical] = value
        values["extra"] = extras
        values["updated_at"] = _now()
        return ConsentState.from_dict(values, user_id=self.user_id)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "user_id": self.user_id,
            "retrieval": bool(self.retrieval),
            "twin_context": bool(self.twin_context),
            "twin_learning": bool(self.twin_learning or self.twin_context),
            "cloud_ai": bool(self.cloud_ai),
            "voice_groq": bool(self.voice_groq),
            "save_history": bool(self.save_history),
            "attachments": bool(self.attachments),
            "notes": bool(self.notes),
            "updated_at": self.updated_at,
            "extra": dict(self.extra),
        }

    to_dict = as_dict

    @classmethod
    def from_dict(cls, value: Optional[Mapping[str, Any]], *, user_id: str = "default") -> "ConsentState":
        raw = dict(value or {})
        extras = dict(raw.get("extra") or {})
        for key, item in raw.items():
            if key not in {"user_id", "retrieval", "twin_context", "twin_learning", "cloud_ai", "voice_groq", "save_history", "attachments", "notes", "updated_at", "extra"}:
                extras.setdefault(key, item)
        return cls(
            user_id=str(raw.get("user_id") or user_id or "default"),
            retrieval=bool(raw.get("retrieval", False)),
            twin_context=bool(raw.get("twin_context", False)),
            twin_learning=bool(raw.get("twin_learning", raw.get("twin_context", False))),
            cloud_ai=bool(raw.get("cloud_ai", False)),
            voice_groq=bool(raw.get("voice_groq", False)),
            save_history=bool(raw.get("save_history", False)),
            attachments=bool(raw.get("attachments", False)),
            notes=bool(raw.get("notes", False)),
            updated_at=str(raw.get("updated_at") or ""),
            extra=extras,
        )


class ConsentStore:
    """Persist consent for one or more local users in an atomic JSON file."""

    def __init__(self, path: Optional[os.PathLike[str] | str] = None) -> None:
        self.path = Path(path) if path is not None else None
        self._lock = threading.RLock()
        self._memory: Dict[str, Dict[str, Any]] = {}

    def load(self, user_id: str = "default") -> ConsentState:
        key = str(user_id or "default")
        with self._lock:
            payload = self._read()
            users = payload.get("users", {})
            if not isinstance(users, Mapping):
                users = {}
            value = users.get(key, {})
            return ConsentState.from_dict(value if isinstance(value, Mapping) else {}, user_id=key)

    get = load

    def save(self, state: ConsentState, user_id: Optional[str] = None) -> ConsentState:
        key = str(user_id or state.user_id or "default")
        saved = ConsentState.from_dict(state.as_dict(), user_id=key)
        saved.user_id = key
        with self._lock:
            payload = self._read()
            users = dict(payload.get("users") or {})
            users[key] = saved.as_dict()
            self._write({"version": 2, "users": users})
        return saved

    def update(self, user_id: str = "default", **changes: Any) -> ConsentState:
        return self.save(self.load(user_id).with_updates(**changes), user_id=user_id)

    set = update

    def grant(self, feature: str, user_id: str = "default") -> ConsentState:
        return self.update(user_id, **{feature: True})

    def revoke(self, feature: str, user_id: str = "default") -> ConsentState:
        return self.update(user_id, **{feature: False})

    def clear(self, user_id: str = "default") -> ConsentState:
        return self.save(ConsentState(user_id=str(user_id or "default")), user_id=user_id)

    def has_consent(self, user_id: str, feature: str) -> bool:
        return self.get(user_id).is_granted(feature)

    def _read(self) -> Dict[str, Any]:
        if self.path is None:
            return {"version": 2, "users": dict(self._memory)}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return {"version": 2, "users": {}}
        if not isinstance(data, Mapping):
            return {"version": 2, "users": {}}
        # Accept a single-state legacy shape as well as the multi-user shape.
        if "users" not in data and any(key in data for key in ("retrieval", "twin_context", "twin_learning", "cloud_ai", "voice_groq", "save_history", "attachments", "notes")):
            user_id = str(data.get("user_id") or "default")
            return {"version": 2, "users": {user_id: dict(data)}}
        return dict(data)

    def _write(self, payload: Mapping[str, Any]) -> None:
        if self.path is None:
            self._memory = dict(payload.get("users") or {})
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=self.path.name + ".", suffix=".tmp", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        finally:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def load_consent(path: Optional[os.PathLike[str] | str], user_id: str = "default") -> ConsentState:
    return ConsentStore(path).load(user_id)


def save_consent(
    path: Optional[os.PathLike[str] | str],
    state: ConsentState,
    user_id: Optional[str] = None,
) -> ConsentState:
    return ConsentStore(path).save(state, user_id=user_id)


def set_consent(
    path: Optional[os.PathLike[str] | str],
    user_id: str,
    feature: str,
    granted: bool,
) -> ConsentState:
    return ConsentStore(path).update(user_id, **{feature: bool(granted)})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


ConsentManager = ConsentStore


__all__ = [
    "ConsentManager",
    "ConsentState",
    "ConsentStore",
    "load_consent",
    "save_consent",
    "set_consent",
]
