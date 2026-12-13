"""Focused contract tests for the local Sign in with ChatGPT client."""

from __future__ import annotations

import json
import os
import stat
from urllib.parse import parse_qs, urlparse

import pytest

from ai_engine.llm.oauth import (
    API_BASE_URL,
    DYNAMIC_AGENT_CLIENT,
    HTTPResult,
    OAuthConfig,
    OAuthError,
    PLAN_SCOPE,
    ChatGPTOAuthClient,
    pkce_challenge,
)
from ai_engine.llm.storage import (
    CredentialStore,
    EncryptedFileBackend,
    InMemoryBackend,
    public_record,
    redact_for_log,
    redact_secrets,
)


class FakeClock:
    def __init__(self, value: float = 1_000.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


class FakeTransport:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, str], bytes | None, bool]] = []
        self.model_calls = 0
        self.refresh_calls = 0

    def request(self, method, url, *, headers=None, data=None, timeout=30, stream=False):
        self.calls.append((method, url, dict(headers or {}), data, stream))
        if url.endswith("/oauth/token"):
            values = parse_qs((data or b"").decode("utf-8"))
            if values.get("grant_type") == ["refresh_token"]:
                self.refresh_calls += 1
                return HTTPResult(
                    status=200,
                    body={
                        "access_token": "access-refreshed",
                        "refresh_token": "refresh-rotated",
                        "expires_in": 3600,
                        "scope": "openid profile email offline_access resource.invoke " + PLAN_SCOPE,
                    },
                )
            return HTTPResult(
                status=200,
                body={
                    "access_token": "access-initial",
                    "refresh_token": "refresh-initial",
                    "id_token": "id-token",
                    "token_type": "Bearer",
                    "expires_in": 10,
                    "scope": "openid profile email offline_access resource.invoke " + PLAN_SCOPE,
                },
            )
        if url.endswith("/models"):
            self.model_calls += 1
            return HTTPResult(
                status=200,
                body={
                    "models": [
                        {"slug": "hidden", "display_name": "Hidden", "visibility": "private"},
                        {"slug": "gpt-visible", "display_name": "Visible", "visibility": "list"},
                    ]
                },
            )
        if url.endswith("/responses"):
            return HTTPResult(status=200, stream=[b"data: {\"type\":\"response.completed\"}\n\n"])
        if url.endswith("/oauth/revoke"):
            return HTTPResult(status=200, body=b"")
        return HTTPResult(status=404, body={"error": "not_found"})


def _client(tmp_path, *, clock=None, transport=None):
    return ChatGPTOAuthClient(
        config=OAuthConfig(
            authorization_endpoint="https://mock.test/authorize",
            token_endpoint="https://mock.test/oauth/token",
            revocation_endpoint="https://mock.test/oauth/revoke",
            api_base_url="https://mock.test/v1",
            resource="https://api.openai.com/v1",
            callback_port=1455,
        ),
        storage=CredentialStore(backend=InMemoryBackend()),
        transport=transport or FakeTransport(),
        clock=clock or FakeClock(),
        id_token_verifier=lambda token, **kwargs: {
            "iss": "https://auth.openai.com",
            "aud": kwargs.get("audience"),
            "sub": "subject-1",
            "email": "person@example.com",
            "nonce": kwargs.get("nonce"),
            "iat": 999,
            "exp": 2_000,
        },
    )


def test_authorization_uses_fresh_state_nonce_pkce_and_loopback(tmp_path):
    client = _client(tmp_path)
    first = client.begin_authorization()
    second = client.begin_authorization(new_account=True)

    assert first.state != second.state
    assert first.nonce != second.nonce
    assert first.code_verifier != second.code_verifier
    assert pkce_challenge(first.code_verifier) == first.code_challenge
    assert urlparse(first.redirect_uri).hostname == "127.0.0.1"
    assert "localhost" not in first.authorization_url

    params = parse_qs(urlparse(first.authorization_url).query)
    assert params["client_id"] == [DYNAMIC_AGENT_CLIENT]
    assert params["code_challenge_method"] == ["S256"]
    assert params["code_challenge"] == [first.code_challenge]
    assert params["resource"] == ["https://api.openai.com/v1"]
    assert "chatgpt.tokens.use.direct" in params["scope"][0].split()
    assert params["ext_agent_host_id"][0].startswith("urn:uuid:")
    assert "agent_name_hint" in params


def test_callback_state_is_one_time_and_access_denied_is_not_exchanged(tmp_path):
    transport = FakeTransport()
    client = _client(tmp_path, transport=transport)
    attempt = client.begin_authorization()
    with pytest.raises(OAuthError) as denied:
        client.complete_authorization({"state": attempt.state, "error": "access_denied"})
    assert denied.value.code == "access_denied"
    assert not any(call[1].endswith("/oauth/token") for call in transport.calls)
    with pytest.raises(OAuthError) as replay:
        client.complete_authorization({"state": attempt.state, "code": "replay"})
    assert replay.value.code == "invalid_state"


def test_exchange_refresh_catalog_stream_and_revoke_are_contract_shaped(tmp_path):
    clock = FakeClock()
    transport = FakeTransport()
    client = _client(tmp_path, clock=clock, transport=transport)
    attempt = client.begin_authorization()
    status = client.complete_authorization(
        {
            "state": attempt.state,
            "code": "one-time-code",
            "client_id": "oaiapp_issued",
        }
    )

    assert status["connected"] is True
    assert status["plan_access"] is True
    assert status["client_id"] == "oaiapp_issued"
    assert "access_token" not in json.dumps(status)

    models = client.list_models()
    assert models == [{"slug": "gpt-visible", "display_name": "Visible"}]
    assert client.list_models() == models
    assert transport.model_calls == 1
    assert transport.refresh_calls == 1

    chunks = list(client.stream_responses({"model": "gpt-visible", "input": [], "store": True, "stream": False}))
    assert chunks and b"response.completed" in chunks[0]
    response_call = next(call for call in transport.calls if call[1].endswith("/responses"))
    request_body = json.loads((response_call[3] or b"{}").decode("utf-8"))
    assert request_body["store"] is False
    assert request_body["stream"] is True
    assert response_call[2]["Authorization"] == "Bearer access-refreshed"

    disconnected = client.disconnect()
    assert disconnected["disconnected"] is True
    revoke_call = next(call for call in transport.calls if call[1].endswith("/oauth/revoke"))
    revoke_values = parse_qs((revoke_call[3] or b"").decode("utf-8"))
    assert revoke_values["token"] == ["refresh-rotated"]
    assert revoke_values["token_type_hint"] == ["refresh_token"]
    assert client.status()["connected"] is False


def test_missing_plan_scope_blocks_model_use(tmp_path):
    client = _client(tmp_path)
    client.storage.save_record(
        "oaiapp_existing",
        {
            "client_id": "oaiapp_existing",
            "access_token": "access",
            "refresh_token": "refresh",
            "scopes": ["openid", "offline_access"],
            "expires_at": 9_999,
        },
    )
    with pytest.raises(OAuthError) as raised:
        client.list_models()
    assert raised.value.code == "insufficient_scope"


def test_file_storage_is_authenticated_owner_only_and_public_records_redact(tmp_path):
    path = tmp_path / "credentials.json"
    backend = EncryptedFileBackend(path, key_material="test-key")
    store = CredentialStore(backend=backend)
    store.save_record(
        "oaiapp_test",
        {
            "client_id": "oaiapp_test",
            "access_token": "access-secret",
            "refresh_token": "refresh-secret",
            "id_token": "id-secret",
            "email": "person@example.com",
            "scopes": [PLAN_SCOPE],
        },
    )
    raw = path.read_text(encoding="utf-8")
    assert "access-secret" not in raw
    assert "refresh-secret" not in raw
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert "access_token" not in public_record(store.get_record("oaiapp_test"))
    assert redact_secrets({"access_token": "secret", "ok": 1})["access_token"] == "[REDACTED]"
    assert "access_token" not in redact_for_log({"access_token": "secret", "ok": 1})


def test_token_like_values_never_appear_in_public_oauth_shapes():
    client = _client(None)
    client.storage.save_record(
        "oaiapp_test",
        {
            "client_id": "oaiapp_test",
            "access_token": "eyJhbGciOiJSUzI1NiJ9.access.payload",
            "refresh_token": "refresh-secret-value",
            "id_token": "eyJ0eXAiOiJKV1QifQ.id.payload",
            "email": "person@example.com",
            "scopes": [PLAN_SCOPE],
        },
    )
    payload = json.dumps(client.status())
    assert "refresh-secret-value" not in payload
    assert "eyJhbGci" not in payload
    assert "access_token" not in payload
