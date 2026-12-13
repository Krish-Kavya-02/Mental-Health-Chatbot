"""Provider interface and async cancellation helpers."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from dataclasses import replace
from collections.abc import Mapping, Sequence
from typing import Any, AsyncIterator, Awaitable

from ..errors import ProviderError, provider_error
from ..types import (
    CancellationToken,
    ChatRequest,
    ChatResponse,
    StreamDelta,
    StreamDone,
    StreamEvent,
    Usage,
    coerce_stream_event,
)


class AsyncLLMProvider(ABC):
    """Minimal async contract implemented by every provider.

    ``stream_chat`` must emit zero or more :class:`StreamDelta` records and
    should emit a provider terminal :class:`StreamDone` when it can.  The
    shared ``chat`` implementation still produces a terminal response if a
    provider omits that record.
    """

    name = "provider"

    @abstractmethod
    def stream_chat(
        self,
        request: ChatRequest,
        cancellation: CancellationToken | None = None,
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Yield text deltas followed by an optional terminal record."""

    async def chat(
        self,
        request: ChatRequest,
        cancellation: CancellationToken | None = None,
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> ChatResponse:
        request = ensure_request_with_cancellation(request, cancellation, cancellation_token)
        parts: list[str] = []
        usage: Usage | None = None
        finish_reason = "stop"
        provider = self.name
        model = request.model
        async for raw_event in self.stream_chat(request):
            event = coerce_stream_event(raw_event, provider=provider)
            if isinstance(event, StreamDelta):
                parts.append(event.delta)
                provider = event.provider or provider
                model = event.model or model
            else:
                usage = event.usage
                finish_reason = event.finish_reason or finish_reason
                provider = event.provider or provider
                model = event.model or model
        return ChatResponse(
            text="".join(parts),
            usage=usage or Usage(),
            finish_reason=finish_reason,
            provider=provider,
            model=model,
        )

    async def cancel(self, request_id: str | None = None) -> None:
        """Best-effort provider-side cancellation hook."""


class BaseAsyncLLMProvider(AsyncLLMProvider):
    """Convenience base class with request tracking and cancellation."""

    def __init__(self, *, name: str | None = None) -> None:
        if name:
            self.name = name
        self._active: dict[str, tuple[asyncio.Task[Any], CancellationToken]] = {}

    @asynccontextmanager
    async def _track(self, request: ChatRequest) -> AsyncIterator[CancellationToken]:
        request = ensure_request(request)
        token = request.cancellation or CancellationToken()
        token.raise_if_cancelled()
        task = asyncio.current_task()
        if task is None:
            raise RuntimeError("provider request must run in an asyncio task")
        request_id = request.request_id
        self._active[request_id] = (task, token)
        try:
            yield token
        finally:
            current = self._active.get(request_id)
            if current is not None and current[0] is task:
                self._active.pop(request_id, None)

    async def cancel(self, request_id: str | None = None) -> None:
        entries = (
            [self._active.get(request_id)]
            if request_id is not None
            else list(self._active.values())
        )
        for entry in entries:
            if entry is None:
                continue
            task, token = entry
            token.cancel()
            if task is not asyncio.current_task() and not task.done():
                task.cancel()


LLMProvider = AsyncLLMProvider


def ensure_request(request: ChatRequest | str | Any) -> ChatRequest:
    if isinstance(request, ChatRequest):
        return request
    if isinstance(request, str):
        return ChatRequest(current_text=request)
    if isinstance(request, Mapping):
        if "messages" in request or "current_text" in request:
            return ChatRequest(**dict(request))
        if "text" in request:
            return ChatRequest(current_text=str(request.get("text") or ""))
        if "role" in request or "content" in request:
            return ChatRequest(messages=(dict(request),))
    if isinstance(request, Sequence) and not isinstance(request, (bytes, bytearray, str)):
        return ChatRequest(messages=tuple(request))
    raise TypeError("request must be a ChatRequest or text")


def ensure_request_with_cancellation(
    request: ChatRequest | str | Any,
    cancellation: CancellationToken | None = None,
    cancellation_token: CancellationToken | None = None,
) -> ChatRequest:
    result = ensure_request(request)
    token = cancellation_token or cancellation
    return replace(result, cancellation=token) if token is not None else result


async def sleep_or_cancel(delay: float, token: CancellationToken) -> None:
    """Sleep while allowing a cooperative token to interrupt immediately."""

    token.raise_if_cancelled()
    if delay <= 0:
        await asyncio.sleep(0)
        token.raise_if_cancelled()
        return
    sleep_task = asyncio.create_task(asyncio.sleep(delay))
    cancel_task = asyncio.create_task(token.wait())
    try:
        done, _ = await asyncio.wait(
            (sleep_task, cancel_task),
            return_when=asyncio.FIRST_COMPLETED,
        )
        if cancel_task in done:
            raise asyncio.CancelledError()
    finally:
        for task in (sleep_task, cancel_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(sleep_task, cancel_task, return_exceptions=True)


async def await_or_cancel(
    awaitable: Awaitable[Any],
    token: CancellationToken,
) -> Any:
    """Await an operation and interrupt it if the request token is cancelled."""

    operation = asyncio.ensure_future(awaitable)
    cancel_task = asyncio.create_task(token.wait())
    try:
        done, _ = await asyncio.wait(
            (operation, cancel_task),
            return_when=asyncio.FIRST_COMPLETED,
        )
        if cancel_task in done:
            operation.cancel()
            await asyncio.gather(operation, return_exceptions=True)
            raise asyncio.CancelledError()
        return operation.result()
    finally:
        if not operation.done():
            operation.cancel()
        if not cancel_task.done():
            cancel_task.cancel()
        await asyncio.gather(operation, cancel_task, return_exceptions=True)


def safe_provider_error(provider: str, exc: BaseException, *, retryable: bool = True) -> ProviderError:
    """Public adapter helper that never copies a payload into an exception."""

    return provider_error(provider, exc, retryable=retryable)


__all__ = [
    "AsyncLLMProvider",
    "BaseAsyncLLMProvider",
    "LLMProvider",
    "await_or_cancel",
    "ensure_request",
    "ensure_request_with_cancellation",
    "safe_provider_error",
    "sleep_or_cancel",
]
