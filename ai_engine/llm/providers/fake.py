"""Deterministic in-process provider for tests and local development."""

from __future__ import annotations

import asyncio
from typing import Iterable, Sequence

from ..errors import ProviderError
from ..types import ChatRequest, StreamDelta, StreamDone, Usage, coerce_usage
from .base import BaseAsyncLLMProvider, ensure_request_with_cancellation, sleep_or_cancel


class FakeProvider(BaseAsyncLLMProvider):
    """A configurable provider with no network or optional dependencies."""

    name = "fake"

    def __init__(
        self,
        response: str = "I’m here with you.",
        *,
        chunks: Sequence[str] | None = None,
        delay: float = 0.0,
        fail_after: int | None = None,
        error: BaseException | None = None,
        usage: Usage | dict[str, int] | None = None,
        model: str = "fake",
        finish_reason: str = "stop",
    ) -> None:
        super().__init__(name=self.name)
        self.response = response
        self.chunks = tuple(chunks) if chunks is not None else None
        self.delay = max(0.0, float(delay))
        self.fail_after = fail_after
        self.error = error
        self.usage = coerce_usage(usage) or Usage()
        self.model = model
        self.finish_reason = finish_reason
        self.call_count = 0

    async def stream_chat(
        self,
        request: ChatRequest,
        cancellation=None,
        *,
        cancellation_token=None,
    ):
        request = ensure_request_with_cancellation(request, cancellation, cancellation_token)
        self.call_count += 1
        async with self._track(request) as token:
            if self.error is not None and self.fail_after is None:
                raise self.error
            chunks: Iterable[str]
            if self.chunks is None:
                chunks = (self.response,)
            else:
                chunks = self.chunks
            emitted = 0
            for chunk in chunks:
                token.raise_if_cancelled()
                if self.fail_after is not None and emitted >= self.fail_after:
                    raise self.error or ProviderError("fake provider failure", provider=self.name)
                await sleep_or_cancel(self.delay, token)
                token.raise_if_cancelled()
                text = str(chunk)
                if text:
                    yield StreamDelta(text, provider=self.name, model=request.model or self.model)
                emitted += 1
            if self.fail_after is not None and emitted >= self.fail_after:
                raise self.error or ProviderError("fake provider failure", provider=self.name)
            token.raise_if_cancelled()
            yield StreamDone(
                usage=self.usage,
                finish_reason=self.finish_reason,
                provider=self.name,
                model=request.model or self.model,
            )


FakeLLMProvider = FakeProvider


__all__ = ["FakeLLMProvider", "FakeProvider"]
