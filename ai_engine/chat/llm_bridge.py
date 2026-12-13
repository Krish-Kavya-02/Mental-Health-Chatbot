"""Synchronous bridge from the chat-page protocol to ``ai_engine.llm``.

The existing Streamlit chat worker is deliberately synchronous: it owns a
thread, a stop button, and sentence-level safety buffering.  The migrated LLM
layer is async.  This adapter keeps that UI contract while ensuring every
network request, token refresh, fallback, and cancellation goes through the
provider-neutral async client.
"""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import CancelledError as FutureCancelledError, Future

from .network import chat_transport


async def _advance(stream):
    return await stream.__anext__()


async def _close(stream):
    await stream.aclose()
from typing import Any, AsyncIterator, Iterable, Mapping, Optional, Sequence

from ai_engine.llm import (
    CancellationToken as AsyncCancellationToken,
    ChatRequest,
    LLMClient,
    LLMConfig,
    StreamDelta,
    StreamDone,
)

from .providers import CancelledError


class ProviderLayerStreamingAdapter:
    """Expose ``stream(messages, cancellation, request_id)`` to ChatOrchestrator."""

    def __init__(self, client: LLMClient, *, max_tokens: int = 256, temperature: float = 0.2) -> None:
        self.client = client
        self.max_tokens = max(1, int(max_tokens))
        self.temperature = float(temperature)
        self._active: dict[str, tuple[AsyncCancellationToken, asyncio.AbstractEventLoop]] = {}
        self._inflight: dict[str, Future] = {}
        self.first_token_ms: Optional[float] = None
        self.last_provider: Optional[str] = None
        self.last_model: Optional[str] = None
        self.fallback_used = False
        self._lock = threading.RLock()

    def stream(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        cancellation: Any = None,
        request_id: Optional[str] = None,
        **_: Any,
    ) -> Iterable[str]:
        request_id = request_id or "chat-request"
        async_token = AsyncCancellationToken()
        loop = chat_transport().loop
        started = time.perf_counter()
        self.first_token_ms = None
        with self._lock:
            self._active[request_id] = (async_token, loop)
        request = ChatRequest(
            messages=tuple(messages),
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            consent_granted=True,
            cancellation=async_token,
            request_id=request_id,
        )
        stream = self.client.stream_chat(request)
        try:
            while True:
                if async_token.is_cancelled() or (cancellation is not None and cancellation.is_cancelled()):
                    async_token.cancel()
                    raise CancelledError("stream cancelled")
                try:
                    task = asyncio.run_coroutine_threadsafe(_advance(stream), loop)
                    with self._lock:
                        self._inflight[request_id] = task
                    event = task.result()
                except StopAsyncIteration:
                    break
                if isinstance(event, (StreamDelta, StreamDone)):
                    self.last_provider = event.provider or self.last_provider
                    self.last_model = event.model or self.last_model
                    self.fallback_used = self.fallback_used or event.provider in {"safe", "fake"} or (isinstance(event, StreamDone) and event.finish_reason == "fallback")
                if isinstance(event, StreamDelta) and event.delta:
                    if self.first_token_ms is None:
                        self.first_token_ms = round((time.perf_counter()-started)*1000, 2)
                    yield event.delta
        except (asyncio.CancelledError, FutureCancelledError) as exc:
            raise CancelledError("stream cancelled") from exc
        finally:
            loop.call_soon_threadsafe(async_token.cancel)
            try:
                asyncio.run_coroutine_threadsafe(_close(stream), loop).result(timeout=3)
            except Exception:
                pass
            with self._lock:
                self._active.pop(request_id, None)
                self._inflight.pop(request_id, None)

    def cancel(self, request_id: Optional[str] = None) -> None:
        with self._lock:
            ids = list(self._active) if request_id is None else [request_id] if request_id in self._active else []
            entries = [(key, *self._active[key], self._inflight.get(key)) for key in ids]
        for key, token, loop, task in entries:
            try:
                # Cancellation originates in Streamlit's thread. asyncio.Event
                # and Task cancellation must run on their owning event loop.
                loop.call_soon_threadsafe(token.cancel)
                loop.call_soon_threadsafe(self.client.cancel, key)
                if task is not None:
                    loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass  # the worker finished and closed this loop concurrently


__all__ = ["ProviderLayerStreamingAdapter"]
