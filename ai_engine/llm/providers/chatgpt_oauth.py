"""ChatGPT OAuth provider for the official Responses API flow.

ChatGPT plan usage is not a chat-completions-compatible API.  The preview
contract requires ``POST /v1/responses`` with ``store=false`` and ``stream=true``
and rejects several generic generation options, so this provider deliberately
has its own small wire adapter while reusing the transport/cancellation code.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import Any, Callable, Mapping

from ..config import ProviderSettings
from ..errors import ProviderError
from ..types import ChatRequest, ChatResponse, StreamDelta, StreamDone, Usage, coerce_usage
from .base import BaseAsyncLLMProvider, await_or_cancel, ensure_request_with_cancellation
from .openai_compatible import OpenAICompatibleProvider


class ChatGPTOAuthProvider(OpenAICompatibleProvider):
    """Official SIWC Responses API provider authenticated with OAuth."""

    name = "chatgpt_oauth"

    def __init__(
        self,
        oauth_token: str | None = None,
        *,
        token: str | None = None,
        access_token: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        model: str = "",
        timeout: float = 45.0,
        max_tokens: int = 512,
        temperature: float = 0.2,
        headers: Mapping[str, str] | None = None,
        token_provider: Callable[[], str | None] | None = None,
        model_resolver: Callable[[], str | None] | None = None,
        reasoning_effort: str | None = None,
        transport: Any = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            api_key=access_token or oauth_token or token,
            model=model,
            timeout=timeout,
            max_tokens=max_tokens,
            temperature=temperature,
            headers=headers,
            transport=transport,
            name=self.name,
        )
        self._oauth_token = access_token or oauth_token or token
        self._token_provider = token_provider
        self._model_resolver = model_resolver
        if reasoning_effort is not None and reasoning_effort not in {"none", "minimal", "low", "medium", "high", "xhigh", "max"}:
            raise ValueError("Unsupported reasoning effort")
        self.reasoning_effort = reasoning_effort

    @classmethod
    def from_settings(cls, settings: ProviderSettings, *, transport: Any = None) -> "ChatGPTOAuthProvider":
        return cls(
            oauth_token=settings.oauth_token or settings.api_key,
            base_url=settings.base_url or "https://api.openai.com/v1",
            model=settings.model,
            timeout=settings.timeout,
            max_tokens=settings.max_tokens,
            temperature=settings.temperature,
            reasoning_effort=settings.reasoning_effort,
            headers=settings.headers,
            transport=transport,
        )

    def _selected_model(self, request: ChatRequest) -> str:
        selected = str(request.model or self.model or "").strip()
        if not selected and self._model_resolver is not None:
            try:
                selected = str(self._model_resolver() or "").strip()
            except Exception as exc:
                raise ProviderError("ChatGPT model catalog is unavailable", provider=self.name, cause=exc) from exc
        if not selected:
            raise ProviderError(
                "No ChatGPT model is available for this account; connect ChatGPT and refresh the model list.",
                provider=self.name,
            )
        return selected

    def _body(self, request: ChatRequest, *, stream: bool) -> dict[str, Any]:
        """Build the documented plan-usage Responses body.

        Do not add temperature or max_output_tokens here: the SIWC preview
        explicitly lists both as unsupported fields.
        """

        messages = self._request_messages(request)
        instructions = "\n\n".join(
            item["content"] for item in messages if item.get("role") in {"system", "developer"}
        ).strip()
        inputs = [item for item in messages if item.get("role") not in {"system", "developer"}]
        body: dict[str, Any] = {
            "model": self._selected_model(request),
            "input": inputs,
            "store": False,
            "stream": True,
        }
        if instructions:
            body["instructions"] = instructions
        if self.reasoning_effort is not None:
            body["reasoning"] = {"effort": self.reasoning_effort}
        return body

    def _url(self) -> str:
        return f"{self.base_url.rstrip('/')}/responses"

    def _request_messages(self, request: ChatRequest) -> list[dict[str, str]]:
        # Use the inherited PII-scrubbing/message shaping without relying on
        # the inherited chat-completions body format.
        from .openai_compatible import _request_messages

        return _request_messages(request)

    async def chat(
        self,
        request: ChatRequest,
        cancellation=None,
        *,
        cancellation_token=None,
    ) -> ChatResponse:
        request = ensure_request_with_cancellation(request, cancellation, cancellation_token)
        parts: list[str] = []
        usage: Usage | None = None
        finish = "stop"
        provider = self.name
        model = request.model or self.model or None
        async for event in self.stream_chat(request):
            if isinstance(event, StreamDelta):
                parts.append(event.delta)
                model = event.model or model
            else:
                usage = event.usage or usage
                finish = event.finish_reason or finish
                model = event.model or model
        return ChatResponse(
            text="".join(parts),
            usage=usage or Usage(),
            finish_reason=finish,
            provider=provider,
            model=model,
        )

    async def stream_chat(self, request: ChatRequest, cancellation=None, *, cancellation_token=None):
        request = ensure_request_with_cancellation(request, cancellation, cancellation_token)
        async with self._track(request) as token:
            # Catalog lookup / refresh use the synchronous protected OAuth
            # client. Keep them off the event loop so timeout/Stop can work.
            if not (request.model or self.model) and self._model_resolver is not None:
                selected = await await_or_cancel(asyncio.to_thread(self._selected_model, request), token)
                request = replace(request, model=selected)
            if not self._oauth_token and self._token_provider is not None:
                self._oauth_token = await await_or_cancel(asyncio.to_thread(self._token_provider), token)
            body = self._body(request, stream=True)
            model = str(body["model"])
            usage: Usage | None = None
            completed = False
            try:
                async for chunk in self._request_stream(body, token):
                    for event in _responses_events(chunk, provider=self.name, model=model):
                        if isinstance(event, StreamDelta):
                            yield event
                        else:
                            usage = event.usage or usage
                            if event.finish_reason == "stop":
                                completed = True
                            yield event
                token.raise_if_cancelled()
                if not completed:
                    # A clean EOF without response.completed is not a success
                    # under the official contract; the fallback router can try
                    # the next provider without exposing a partial tail.
                    raise ProviderError("Responses stream ended without response.completed", provider=self.name)
                if usage is None:
                    yield StreamDone(usage=Usage(), finish_reason="stop", provider=self.name, model=model)
            except asyncio.CancelledError:
                raise
            except ProviderError:
                raise
            except Exception as exc:
                raise ProviderError("ChatGPT Responses request failed", provider=self.name, cause=exc) from exc

    def _headers(self) -> dict[str, str]:
        token = self._oauth_token
        if not token and self._token_provider is not None:
            token = self._token_provider()
        result = {"Content-Type": "application/json", **self.headers}
        if token and "Authorization" not in result:
            result["Authorization"] = f"Bearer {token}"
        return result


def _responses_events(chunk: Any, *, provider: str, model: str):
    """Parse Responses SSE records into provider-neutral events."""

    if isinstance(chunk, bytes):
        chunk = chunk.decode("utf-8", errors="replace")
    if not isinstance(chunk, str):
        chunk = str(chunk)
    for line in chunk.splitlines() or [chunk]:
        value = line.strip()
        if not value or value.startswith(":"):
            continue
        if value.startswith("data:"):
            value = value[5:].strip()
        if value == "[DONE]":
            yield StreamDone(usage=Usage(), finish_reason="stop", provider=provider, model=model)
            continue
        try:
            payload = json.loads(value)
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, Mapping):
            continue
        event_type = str(payload.get("type") or "")
        if event_type == "response.output_text.delta":
            delta = payload.get("delta")
            if delta:
                yield StreamDelta(str(delta), provider=provider, model=model)
        elif event_type == "response.completed":
            response = payload.get("response") if isinstance(payload.get("response"), Mapping) else {}
            usage = coerce_usage(response.get("usage") if isinstance(response, Mapping) else None)
            yield StreamDone(usage=usage or Usage(), finish_reason="stop", provider=provider, model=model)
        elif event_type in {"response.failed", "error"}:
            error = payload.get("error") if isinstance(payload.get("error"), Mapping) else payload
            code = str(error.get("code") or error.get("type") or "responses_failed")
            raise ProviderError(code, provider=provider)
        elif event_type == "response.incomplete":
            raise ProviderError("responses_incomplete", provider=provider)


ChatGPTOAuth = ChatGPTOAuthProvider


__all__ = ["ChatGPTOAuth", "ChatGPTOAuthProvider"]
