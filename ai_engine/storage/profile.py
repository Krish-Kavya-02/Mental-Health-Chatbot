"""A small local profile and onboarding persistence boundary.

The store deliberately contains only profile metadata.  It has no password,
token, or other credential fields and is intended for local, single-user use.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union


ONBOARDING_VERSION = 1
_DISPLAY_NAME_MIN_LENGTH = 2
_DISPLAY_NAME_MAX_LENGTH = 60
_EMAIL_PATTERN = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


@dataclass(frozen=True)
class LocalProfile:
    """The non-secret profile data persisted for the local user."""

    display_name: str
    email: str
    created_at: str
    updated_at: str
    onboarding_version: int = ONBOARDING_VERSION


# A short alias keeps the profile type convenient for callers that do not need
# to distinguish it from the local store implementation.
Profile = LocalProfile


def default_profile_path() -> Path:
    """Return MindMate's default local profile path.

    The path is resolved relative to this package rather than the process
    working directory, so launching Streamlit from another directory keeps the
    profile in ``ai_engine/data/profile.json``.
    """

    return Path(__file__).resolve().parents[1] / "data" / "profile.json"


def get_default_profile_path() -> Path:
    """Compatibility-friendly name for :func:`default_profile_path`."""

    return default_profile_path()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalise_display_name(display_name: str) -> str:
    if not isinstance(display_name, str):
        raise ValueError("display_name must be a string")

    value = display_name.strip()
    if not _DISPLAY_NAME_MIN_LENGTH <= len(value) <= _DISPLAY_NAME_MAX_LENGTH:
        raise ValueError("display_name must be 2-60 characters after trimming")
    return value


def _normalise_email(email: Optional[str]) -> str:
    if email is None:
        return ""
    if not isinstance(email, str):
        raise ValueError("email must be a string")

    value = email.strip()
    if value and _EMAIL_PATTERN.fullmatch(value) is None:
        raise ValueError("email must have a basic local@domain.tld shape")
    return value


def _is_iso_timestamp(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    try:
        # ``fromisoformat`` on supported Python versions does not consistently
        # accept the common UTC ``Z`` suffix, while both forms are ISO-shaped.
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


def _profile_from_payload(payload: Any) -> Optional[LocalProfile]:
    if not isinstance(payload, dict):
        return None

    required = {"display_name", "email", "created_at", "updated_at", "onboarding_version"}
    if not required.issubset(payload):
        return None

    try:
        display_name = _normalise_display_name(payload["display_name"])
        email = _normalise_email(payload["email"])
    except (TypeError, ValueError):
        return None

    created_at = payload["created_at"]
    updated_at = payload["updated_at"]
    onboarding_version = payload["onboarding_version"]
    if not _is_iso_timestamp(created_at) or not _is_iso_timestamp(updated_at):
        return None
    if (
        isinstance(onboarding_version, bool)
        or not isinstance(onboarding_version, int)
        or onboarding_version < 1
    ):
        return None

    return LocalProfile(
        display_name=display_name,
        email=email,
        created_at=created_at,
        updated_at=updated_at,
        onboarding_version=onboarding_version,
    )


PathInput = Union[str, os.PathLike]


class LocalProfileStore:
    """Persist one local profile as JSON with atomic, locked writes.

    ``load`` intentionally returns ``None`` for an absent or malformed file so
    onboarding can start cleanly.  Validation failures from ``save`` raise
    ``ValueError`` and leave any existing profile untouched.
    """

    def __init__(
        self,
        path: Optional[PathInput] = None,
        *,
        profile_path: Optional[PathInput] = None,
    ) -> None:
        if path is not None and profile_path is not None:
            raise ValueError("provide either path or profile_path, not both")

        selected_path = profile_path if profile_path is not None else path
        self.path = Path(selected_path) if selected_path is not None else default_profile_path()
        self._lock = threading.RLock()

    def load(self) -> Optional[LocalProfile]:
        """Load the profile, returning ``None`` when it is missing or corrupt."""

        with self._lock:
            return self._load_unlocked()

    def save(self, display_name: str, email: Optional[str] = "") -> LocalProfile:
        """Validate and atomically save the local profile."""

        normalised_name = _normalise_display_name(display_name)
        normalised_email = _normalise_email(email)

        with self._lock:
            existing = self._load_unlocked()
            now = _utc_now()
            profile = LocalProfile(
                display_name=normalised_name,
                email=normalised_email,
                created_at=existing.created_at if existing is not None else now,
                updated_at=now,
                onboarding_version=ONBOARDING_VERSION,
            )
            self._write_unlocked(profile)
            return profile

    def clear(self) -> None:
        """Remove the local profile if it exists."""

        with self._lock:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass

    def _load_unlocked(self) -> Optional[LocalProfile]:
        try:
            with self.path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, TypeError, ValueError):
            return None
        return _profile_from_payload(payload)

    def _write_unlocked(self, profile: LocalProfile) -> None:
        parent = self.path.parent
        parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Optional[Path] = None
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=".%s." % self.path.name,
            suffix=".tmp",
            dir=str(parent),
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(file_descriptor, "w", encoding="utf-8") as handle:
                json.dump(asdict(profile), handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(str(temporary_path), str(self.path))
            temporary_path = None
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink()
                except FileNotFoundError:
                    pass


__all__ = [
    "ONBOARDING_VERSION",
    "LocalProfile",
    "LocalProfileStore",
    "Profile",
    "default_profile_path",
    "get_default_profile_path",
]
