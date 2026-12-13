"""One fully isolated application fixture for FastAPI tests."""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.services import AppServices


class EmptyCredentials:
    def get_provider_secret(self, _name: str) -> str:
        return ""

    def set_provider_secret(self, _name: str, _value: str) -> None:
        return None

    def delete_provider_secret(self, _name: str) -> None:
        return None


class EmptyOAuth:
    def status(self):
        return {"connected": False, "plan_access": False}


def isolated_client(path: Path, monkeypatch: Any, *, offline: bool = True) -> TestClient:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_OPENAI_COMPATIBLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_OPENAI_COMPATIBLE_API_KEY", raising=False)
    path.mkdir(parents=True, exist_ok=True)
    for module in ("backend.chat_runtime", "backend.settings_api", "ai_engine.chat.stt"):
        monkeypatch.setattr(f"{module}.CredentialStore", EmptyCredentials, raising=False)
    monkeypatch.setattr("backend.chat_runtime.ChatGPTOAuthClient", EmptyOAuth)
    monkeypatch.setattr("backend.settings_api.groq_configured", lambda: False)
    services = AppServices(path)
    services._oauth = EmptyOAuth()
    if offline:
        services.settings.write({"provider": "offline"})
    return TestClient(create_app(services))
