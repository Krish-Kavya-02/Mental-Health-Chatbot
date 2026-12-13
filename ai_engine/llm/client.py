"""Async fallback router for the provider-agnostic LLM package."""

from __future__ import annotations

import asyncio
import re
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Any, AsyncIterator, Mapping

from .circuit import CircuitBreakerRegistry, CircuitSnapshot
from .config import DEFAULT_SAFE_RESPONSE, LLMConfig
from .errors import CircuitOpenError, ProviderError
from .privacy import ensure_consent, sanitize_request
from .providers import AsyncLLMProvider, create_provider, normalize_provider_name
from .providers.base import ensure_request
from .types import (
    CancellationToken,
    ChatRequest,
    ChatResponse,
    StreamDelta,
    StreamDone,
    Usage,
    coerce_stream_event,
    coerce_usage,
)


_SENTENCE_END_RE = re.compile(r"[.!?。！？](?:[\"'’”»)]*)?(?=\s|$)")


class LLMClient:
    """Route requests through an ordered provider list with safe fallback.

    The default is consent-gated.  Applications that already enforce consent
    at a higher boundary can pass ``require_consent=False`` while still using
    the standalone :func:`ensure_consent` helper for other purposes.
    """

    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        providers: Mapping[str, AsyncLLMProvider] | None = None,
        breaker_registry: CircuitBreakerRegistry | None = None,
        require_consent: bool = True,
        cloud_allowed: bool | None = None,
        safe_response: str | None = None,
        buffer_sentences: bool = True,
    ) -> None:
        self.config = config or LLMConfig.from_env()
        self.require_consent = require_consent
        # Chat already applies its sentence Governor. Do not buffer twice.
        self.buffer_sentences = buffer_sentences
        # ``None`` leaves library callers in charge of consent; the Streamlit
        # application passes an explicit boolean from its persisted consent
        # store so cloud use is off by default on first launch.
        self.cloud_allowed = cloud_allowed
        self.safe_response = safe_response or self.config.safe_response or DEFAULT_SAFE_RESPONSE
        self.breakers = breaker_registry or CircuitBreakerRegistry(
            failure_threshold=self.config.breaker_failure_threshold,
            recovery_seconds=self.config.breaker_recovery_seconds,
        )
        self._providers: dict[str, AsyncLLMProvider] = {
            normalize_provider_name(name): provider for name, provider in (providers or {}).items()
        }
        self._provider_errors: dict[str, BaseException] = {}
        self._active: dict[str, tuple[asyncio.Task[Any], CancellationToken]] = {}

    @property
    def providers(self) -> Mapping[str, AsyncLLMProvider]:
        return dict(self._providers)

    def ordered_providers(self) -> tuple[str, ...]:
        return self.config.ordered_providers()

    def provider(self, name: str) -> AsyncLLMProvider:
        """Return a cached provider, creating it lazily when necessary."""

        key = normalize_provider_name(name)
        existing = self._providers.get(key)
        if existing is not None:
            return existing
        try:
            created = create_provider(key, self.config)
        except BaseException as exc:
            self._provider_errors[key] = exc
            raise
        self._providers[key] = created
        return created

    async def chat(
        self,
        request: ChatRequest | str | None = None,
        cancellation: CancellationToken | None = None,
        *,
        cancellation_token: CancellationToken | None = None,
        messages: Any = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        stop: Any = None,
        timeout: float | None = None,
    ) -> ChatResponse:
        prepared = self._prepare(
            _request_with_overrides(
                request,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop,
                timeout=timeout,
            ),
            cancellation=cancellation_token or cancellation,
        )
        async with self._track(prepared):
            for position, name in enumerate(self.ordered_providers()):
                if not self._provider_allowed(name):
                    continue
                try:
                    provider = self.provider(name)
                    breaker = self.breakers.get(name)
                    breaker.before_call()
                except CircuitOpenError:
                    continue
                except asyncio.CancelledError:
                    raise
                except Exception:
                    self.breakers.get(name).record_failure()
                    continue

                try:
                    async with asyncio.timeout(self._provider_timeout(name, prepared.timeout)):
                        response = await provider.chat(prepared)
                    breaker.record_success()
                    return _normalize_response(response, provider=name, fallback=position > 0)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    breaker.record_failure()
                    continue

            return ChatResponse(
                text=self.safe_response,
                usage=Usage(),
                finish_reason="fallback",
                provider="safe",
                model=None,
                fallback=True,
                error="all configured providers were unavailable",
            )

    async def stream_chat(
        self,
        request: ChatRequest | str | None = None,
        cancellation: CancellationToken | None = None,
        *,
        cancellation_token: CancellationToken | None = None,
        messages: Any = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        stop: Any = None,
        timeout: float | None = None,
    ) -> AsyncIterator[StreamDelta | StreamDone]:
        """Yield complete-enough sentence deltas and one final record.

        A provider's partial sentence stays buffered until a sentence boundary
        is seen.  If that provider fails, the buffer is discarded before the
        next provider is attempted, so callers never receive a trailing
        half-sentence from a failed stream.
        """

        prepared = self._prepare(
            _request_with_overrides(
                request,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop,
                timeout=timeout,
            ),
            cancellation=cancellation_token or cancellation,
        )
        async with self._track(prepared):
            for name in self.ordered_providers():
                if not self._provider_allowed(name):
                    continue
                try:
                    provider = self.provider(name)
                    breaker = self.breakers.get(name)
                    breaker.before_call()
                except CircuitOpenError:
                    continue
                except asyncio.CancelledError:
                    raise
                except Exception:
                    self.breakers.get(name).record_failure()
                    continue

                buffer = ""
                emitted_raw = False
                usage: Usage | None = None
                finish_reason = "stop"
                model: str | None = prepared.model
                try:
                    async with asyncio.timeout(self._provider_timeout(name, prepared.timeout)):
                        async for raw_event in provider.stream_chat(prepared):
                            prepared.cancellation.raise_if_cancelled()  # type: ignore[union-attr]
                            event = coerce_stream_event(raw_event, provider=name)
                            if isinstance(event, StreamDelta):
                                model = event.model or model
                                if not self.buffer_sentences:
                                    emitted_raw = emitted_raw or bool(event.delta)
                                    yield StreamDelta(event.delta, provider=name, model=model)
                                else:
                                    buffer += event.delta
                                    complete, buffer = _take_complete_sentences(buffer)
                                    for sentence in complete:
                                        yield StreamDelta(sentence, provider=name, model=model)
                            else:
                                if event.error:
                                    raise ProviderError("provider stream ended with an error", provider=name)
                                usage = event.usage or usage
                                finish_reason = event.finish_reason or finish_reason
                                model = event.model or model

                    prepared.cancellation.raise_if_cancelled()  # type: ignore[union-attr]
                    if buffer:
                        # A normal successful stream is allowed to end without
                        # punctuation; only failed streams discard this tail.
                        yield StreamDelta(buffer, provider=name, model=model)
                    breaker.record_success()
                    yield StreamDone(
                        usage=usage or Usage(),
                        finish_reason=finish_reason,
                        provider=name,
                        model=model,
                    )
                    return
                except asyncio.CancelledError:
                    raise
                except Exception:
                    breaker.record_failure()
                    # Raw-mode consumers own the safety buffer. Never join a
                    # failed provider's unfinished sentence to another answer.
                    if emitted_raw:
                        raise ProviderError('provider stream interrupted', provider=name) from None
                    # Deliberately drop ``buffer`` and try the next provider.
                    continue

            prepared.cancellation.raise_if_cancelled()  # type: ignore[union-attr]
            yield StreamDelta(self.safe_response, provider="safe", model=None)
            yield StreamDone(
                usage=Usage(),
                finish_reason="fallback",
                provider="safe",
                model=None,
                error="all configured providers were unavailable",
            )

    def cancel(self, request_id: str | None = None) -> bool:
        """Cancel one active request, or all active requests when omitted."""

        entries = (
            [self._active.get(request_id)]
            if request_id is not None
            else list(self._active.values())
        )
        cancelled = False
        for entry in entries:
            if entry is None:
                continue
            task, token = entry
            token.cancel()
            cancelled = True
            if task is not asyncio.current_task() and not task.done():
                task.cancel()
        return cancelled

    def circuit_snapshots(self) -> Mapping[str, CircuitSnapshot]:
        return self.breakers.snapshot()

    def reset_circuits(self, provider: str | None = None) -> None:
        self.breakers.reset(provider)

    def _prepare(
        self,
        request: ChatRequest | str,
        *,
        cancellation: CancellationToken | None = None,
    ) -> ChatRequest:
        original = ensure_request(request)
        if self.require_consent:
            ensure_consent(
                original.consent_granted if original.consent_granted is not None else original.consent,
                "llm",
            )
        token = cancellation or original.cancellation or CancellationToken()
        sanitized = sanitize_request(original, require_consent=False)
        return sanitized.with_cancellation(token)

    def _provider_timeout(self, name: str, request_timeout: float | None = None) -> float:
        if request_timeout is not None:
            try:
                return max(0.001, float(request_timeout))
            except (TypeError, ValueError):
                pass
        try:
            return max(0.001, self.config.provider_settings(name).timeout)
        except Exception:
            return max(0.001, self.config.timeout)

    def _provider_allowed(self, name: str) -> bool:
        """Enforce the application's cloud-consent boundary before I/O."""

        if self.cloud_allowed is not False:
            return True
        normalized = normalize_provider_name(name)
        if normalized == "chatgpt_oauth":
            return False
        if normalized == "openai_compatible":
            # The default chain should not probe an unconfigured cloud
            # endpoint. Injected fake/test providers are allowed explicitly.
            if normalized not in self._providers:
                try:
                    if not self.config.provider_settings(normalized).api_key:
                        return False
                except Exception:
                    return False
            try:
                base_url = self.config.provider_settings(normalized).base_url or ""
            except Exception:
                base_url = ""
            host = (base_url.split("://", 1)[-1].split("/", 1)[0].split(":", 1)[0]).lower()
            # A loopback OpenAI-compatible endpoint is local; everything else
            # is a cloud destination and requires the explicit toggle.
            return host in {"127.0.0.1", "localhost", "::1", "host.docker.internal"}
        return True

    @asynccontextmanager
    async def _track(self, request: ChatRequest) -> AsyncIterator[None]:
        task = asyncio.current_task()
        if task is None:
            raise RuntimeError("LLM request must run in an asyncio task")
        token = request.cancellation or CancellationToken()
        self._active[request.request_id] = (task, token)
        try:
            yield None
        finally:
            current = self._active.get(request.request_id)
            if current is not None and current[0] is task:
                self._active.pop(request.request_id, None)


def _take_complete_sentences(buffer: str) -> tuple[list[str], str]:
    complete: list[str] = []
    remaining = buffer
    while remaining:
        match = _SENTENCE_END_RE.search(remaining)
        if match is None:
            break
        end = match.end()
        sentence = remaining[:end]
        remaining = remaining[end:]
        if sentence.strip():
            complete.append(sentence)
    return complete, remaining


def _request_with_overrides(
    request: ChatRequest | str | None,
    *,
    messages: Any = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    stop: Any = None,
    timeout: float | None = None,
) -> ChatRequest | str:
    """Support both the structured request API and the compact interface.

    ``stream_chat(messages=..., max_tokens=..., temperature=..., stop=...,
    timeout=...)`` is intentionally accepted so callers do not need to know
    the internal ``ChatRequest`` dataclass.
    """

    if request is None:
        request = ChatRequest(messages=tuple(messages or ()))
    if not any(value is not None for value in (messages, max_tokens, temperature, stop, timeout)):
        return request
    if isinstance(request, ChatRequest):
        return replace(
            request,
            messages=tuple(messages) if messages is not None else request.messages,
            max_tokens=max_tokens if max_tokens is not None else request.max_tokens,
            temperature=temperature if temperature is not None else request.temperature,
            stop=stop if stop is not None else request.stop,
            timeout=timeout if timeout is not None else request.timeout,
        )
    return ChatRequest(
        messages=tuple(messages) if messages is not None else (),
        current_text=request if isinstance(request, str) else None,
        max_tokens=max_tokens,
        temperature=temperature,
        stop=stop,
        timeout=timeout,
    )


def _normalize_response(value: Any, *, provider: str, fallback: bool = False) -> ChatResponse:
    if isinstance(value, ChatResponse):
        if value.provider and (value.fallback or not fallback):
            return value
        return ChatResponse(
            text=value.text,
            usage=value.usage,
            finish_reason=value.finish_reason,
            provider=provider,
            model=value.model,
            fallback=value.fallback or fallback,
            error=value.error,
        )
    if isinstance(value, str):
        return ChatResponse(text=value, provider=provider, usage=Usage(), fallback=fallback)
    if isinstance(value, Mapping):
        text = value.get("text", value.get("content", ""))
        usage = coerce_usage(value.get("usage"))
        return ChatResponse(
            text=str(text or ""),
            usage=usage or Usage(),
            finish_reason=str(value.get("finish_reason", "stop")),
            provider=provider,
            model=value.get("model"),
            fallback=fallback,
        )
    return ChatResponse(text=str(value or ""), provider=provider, usage=Usage(), fallback=fallback)


ProviderRouter = LLMClient
FallbackLLMClient = LLMClient
LLMRouter = LLMClient


__all__ = [
    "FallbackLLMClient",
    "LLMClient",
    "LLMRouter",
    "ProviderRouter",
]
