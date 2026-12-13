"""Route-level checks for the isolated FastAPI LLM API."""

from __future__ import annotations

from urllib.parse import urlparse

import pytest

from ai_engine.llm.api import create_app
from ai_engine.llm.oauth import OAuthConfig
from ai_engine.llm.storage import CredentialStore, InMemoryBackend


def test_route_payloads_do_not_return_credential_fields():
    fastapi = pytest.importorskip("fastapi")
    try:
        from fastapi.testclient import TestClient
    except Exception:
        pytest.skip("FastAPI test client is unavailable")

    app = create_app(
        config=OAuthConfig(
            authorization_endpoint="https://mock.test/authorize",
            enforce_loopback=False,
        ),
        storage=CredentialStore(backend=InMemoryBackend()),
        id_token_verifier=lambda token, **kwargs: {},
    )
    try:
        client = TestClient(app, base_url="http://127.0.0.1")
    except TypeError:
        pytest.skip("installed Starlette/httpx versions do not expose TestClient")

    connected = client.get("/api/llm/status")
    assert connected.status_code == 200
    assert connected.json()["connected"] is False

    started = client.post("/api/llm/chatgpt/connect", json={})
    assert started.status_code == 200
    body = started.json()
    assert body["authorization_url"]
    assert urlparse(body["redirect_uri"]).hostname == "127.0.0.1"
    assert "access_token" not in body
    assert "refresh_token" not in body

    denied = client.post("/api/llm/provider", json={"provider": "codex"})
    assert denied.status_code == 400
    assert denied.json()["error"] == "unsupported_provider"

    switched = client.post("/api/llm/provider", json={"provider": "openai_compatible", "model": "mock-model"})
    assert switched.status_code == 200
    assert switched.json() == {"ok": True, "provider": "openai_compatible", "model": "mock-model"}

    status = client.get("/api/llm/status")
    assert status.status_code == 200
    assert status.json()["provider"] == "openai_compatible"
    assert status.json()["model"] == "mock-model"
