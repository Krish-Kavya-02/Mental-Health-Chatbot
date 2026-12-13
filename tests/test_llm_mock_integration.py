"""Mock-provider integration coverage for the migrated generation boundary."""

from __future__ import annotations

import json
from urllib.parse import parse_qs

import pytest

from ai_engine.llm import (
    ChatGPTOAuthProvider,
    ChatRequest,
    FakeProvider,
    LLMClient,
    LLMConfig,
    ProviderError,
    StreamDelta,
)
from ai_engine.llm.oauth import HTTPResult, OAuthConfig, ChatGPTOAuthClient
from ai_engine.llm.storage import CredentialStore, InMemoryBackend


class MockResponsesTransport:
    def __init__(self) -> None:
        self.responses: list[dict] = []
        self.models = 0

    def request(self, method="POST", url=None, *, headers=None, data=None, timeout=30, stream=False, json=None):
        if data is None and json is not None:
            data = __import__("json").dumps(json).encode()
        if url.endswith("/oauth/token"):
            values = parse_qs((data or b"").decode())
            if values.get("grant_type") == ["refresh_token"]:
                return HTTPResult(
                    body={
                        "access_token": "access-refreshed",
                        "refresh_token": "refresh-rotated",
                        "expires_in": 3600,
                        "scope": "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct",
                    }
                )
            return HTTPResult(
                body={
                    "access_token": "access-initial",
                    "refresh_token": "refresh-initial",
                    "id_token": "mock-id-token",
                    "expires_in": 3600,
                    "scope": "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct",
                }
            )
        if url.endswith("/models"):
            self.models += 1
            return HTTPResult(body={"models": [{"slug": "fast-mini", "display_name": "Fast mini", "visibility": "list"}]})
        if url.endswith("/responses"):
            body = json.loads((data or b"{}").decode())
            self.responses.append(body)
            return HTTPResult(
                stream=[
                    b'data: {"type":"response.output_text.delta","delta":"Hello from ChatGPT."}\n\n',
                    b'data: {"type":"response.completed","response":{"usage":{"input_tokens":2,"output_tokens":4,"total_tokens":6}}}\n\n',
                ]
            )
        return HTTPResult(status=404, body={"error": "not_found"})

    def stream(self, *, url, headers=None, json=None, timeout=30):
        body = dict(json or {})
        self.responses.append(body)
        return iter(
            [
                b'data: {"type":"response.output_text.delta","delta":"Hello from ChatGPT."}\n\n',
                b'data: {"type":"response.completed","response":{"usage":{"input_tokens":2,"output_tokens":4,"total_tokens":6}}}\n\n',
            ]
        )


def _oauth_client(transport: MockResponsesTransport) -> ChatGPTOAuthClient:
    return ChatGPTOAuthClient(
        config=OAuthConfig(
            authorization_endpoint="https://mock.test/authorize",
            token_endpoint="https://mock.test/oauth/token",
            revocation_endpoint="https://mock.test/oauth/revoke",
            api_base_url="https://mock.test/v1",
            callback_port=1455,
        ),
        storage=CredentialStore(backend=InMemoryBackend()),
        transport=transport,
        id_token_verifier=lambda _token, **kwargs: {
            "iss": "https://auth.openai.com",
            "aud": kwargs.get("audience"),
            "sub": "mock-subject",
            "nonce": kwargs.get("nonce"),
            "email": "mock@example.test",
            "iat": 1,
            "exp": 10_000,
        },
        clock=lambda: 100,
    )


def test_mock_oauth_to_responses_stream_uses_official_body_shape():
    transport = MockResponsesTransport()
    oauth = _oauth_client(transport)
    attempt = oauth.begin_authorization()
    oauth.complete_authorization({"state": attempt.state, "code": "mock-code", "client_id": "oaiapp_mock"})

    provider = ChatGPTOAuthProvider(
        base_url="https://mock.test/v1",
        token_provider=lambda: oauth.refresh_access_token(),
        model_resolver=lambda: oauth.choose_model(),
        transport=transport,
    )
    client = LLMClient(
        LLMConfig(provider="chatgpt_oauth", fallbacks=()),
        providers={"chatgpt_oauth": provider},
        require_consent=False,
        cloud_allowed=True,
    )
    events = list(
        _run_stream(
            client,
            ChatRequest(messages=({"role": "user", "content": "hello"},), consent_granted=True),
        )
    )
    assert any(isinstance(event, StreamDelta) and "Hello" in event.delta for event in events)
    assert transport.models == 1
    body = transport.responses[0]
    assert body["store"] is False
    assert body["stream"] is True
    assert body["model"] == "fast-mini"
    assert "temperature" not in body
    assert "max_output_tokens" not in body


def test_limit_or_provider_failure_moves_once_to_next_provider():
    primary = FakeProvider(error=ProviderError("subscription_sharing_usage_limit_exceeded", provider="chatgpt_oauth"))
    fallback = FakeProvider("Fallback reply.")
    client = LLMClient(
        LLMConfig(provider="chatgpt_oauth", fallbacks=("openai_compatible",), breaker_failure_threshold=1),
        providers={"chatgpt_oauth": primary, "openai_compatible": fallback},
        require_consent=False,
        cloud_allowed=True,
    )
    response = _run_chat(client, ChatRequest(current_text="I need support", consent_granted=True))
    assert response.text == "Fallback reply."
    assert response.provider == "openai_compatible"
    assert response.fallback is True
    assert primary.call_count == 1
    assert fallback.call_count == 1


def test_compact_async_interface_accepts_messages_generation_options():
    provider = FakeProvider("Compact response.")
    client = LLMClient(
        LLMConfig(provider="fake", fallbacks=()),
        providers={"fake": provider},
        require_consent=False,
        cloud_allowed=True,
    )
    events = list(
        _run_stream_compact(
            client,
            messages=[{"role": "user", "content": "hello"}],
            max_tokens=12,
            temperature=0.1,
            stop=["END"],
            timeout=2,
        )
    )
    assert any(isinstance(event, StreamDelta) and event.delta == "Compact response." for event in events)


def test_cloud_first_defaults_do_not_assume_a_chatgpt_model_slug():
    config = LLMConfig.from_env(
        {
            "LLM_PROVIDER": "chatgpt_oauth",
            "LLM_FALLBACKS": "openai_compatible,fake",
        }
    )
    assert config.ordered_providers() == ("chatgpt_oauth", "openai_compatible", "fake")
    assert config.provider_settings("chatgpt_oauth").model == ""


def test_async_stream_cancellation_stops_before_the_next_delta():
    import asyncio

    from ai_engine.llm import CancellationToken

    async def scenario():
        provider = FakeProvider(chunks=("First sentence.", "Second sentence."), delay=0)
        client = LLMClient(
            LLMConfig(provider="fake", fallbacks=()),
            providers={"fake": provider},
            require_consent=False,
            cloud_allowed=True,
        )
        token = CancellationToken()
        stream = client.stream_chat(
            ChatRequest(current_text="hello", consent_granted=True, cancellation=token)
        )
        first = await stream.__anext__()
        assert isinstance(first, StreamDelta)
        token.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stream.__anext__()

    asyncio.run(scenario())


def _run_stream(client: LLMClient, request: ChatRequest):
    import asyncio

    async def collect():
        return [event async for event in client.stream_chat(request)]

    return asyncio.run(collect())


def _run_chat(client: LLMClient, request: ChatRequest):
    import asyncio

    return asyncio.run(client.chat(request))


def _run_stream_compact(client: LLMClient, **kwargs):
    import asyncio

    async def collect():
        return [event async for event in client.stream_chat(**kwargs)]

    return asyncio.run(collect())
