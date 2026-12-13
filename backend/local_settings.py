"""Small, atomic settings for the local FastAPI application.

This file contains non-secret endpoint/model/provider preferences only. API
keys and OAuth tokens stay in the OS keyring/encrypted credential store.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from threading import RLock
from typing import Any

PROVIDERS = {"offline", "chatgpt_oauth", "openai_compatible"}


class LocalSettingsStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.lock = RLock()

    def read(self) -> dict[str, Any]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        provider = str(raw.get("provider") or os.getenv("LLM_PROVIDER") or "chatgpt_oauth")
        if provider in {"offline_demo", "fake"}:
            provider = "offline"
        if provider not in PROVIDERS:
            provider = "chatgpt_oauth"
        base_url = str(raw.get("base_url") or os.getenv("OPENAI_BASE_URL") or os.getenv("LLM_OPENAI_COMPATIBLE_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        model = str(raw.get("model") or os.getenv("OPENAI_MODEL") or os.getenv("LLM_OPENAI_COMPATIBLE_MODEL") or "gpt-4o-mini")
        return {"provider": provider, "base_url": base_url, "model": model}

    def write(self, settings: dict[str, Any]) -> dict[str, Any]:
        output = self.read()
        output.update({key: value for key, value in settings.items() if key in {"provider", "base_url", "model"}})
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary = tempfile.mkstemp(prefix="mindmate-settings-", suffix=".tmp", dir=str(self.path.parent))
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                    json.dump(output, stream, indent=2)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, self.path)
            finally:
                try:
                    os.unlink(temporary)
                except FileNotFoundError:
                    pass
        return output
