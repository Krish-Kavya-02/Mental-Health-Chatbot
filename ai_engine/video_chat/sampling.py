"""Asynchronous, bounded-rate frame sampling.

The sampler consumes an async iterable and forwards each selected frame to a
callback. It does not cache frames, create files, or keep a reference after
the callback returns. Callers should release camera resources in their source.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from dataclasses import dataclass
from typing import Any, AsyncIterable, AsyncIterator, Awaitable, Callable, Optional, Protocol, Union


@dataclass(frozen=True)
class FrameSample:
    """One transient frame and its capture metadata."""

    frame: Any
    timestamp: float
    sequence: int


FrameCallback = Callable[[FrameSample], Union[None, Awaitable[None]]]


class FrameSource(Protocol):
    """Structural interface for an async camera/frame source."""

    def __aiter__(self) -> AsyncIterator[Any]: ...


class AsyncFrameSampler:
    """Select frames from an async source at a configurable maximum rate."""

    def __init__(self, rate_hz: float = 2.0) -> None:
        if rate_hz <= 0:
            raise ValueError("rate_hz must be greater than zero")
        self.rate_hz = float(rate_hz)

    async def stream(
        self,
        source: AsyncIterable[Any],
        *,
        stop_event: Optional[asyncio.Event] = None,
        max_frames: Optional[int] = None,
    ) -> AsyncIterator[FrameSample]:
        """Yield selected frames without retaining previous frames."""
        if max_frames is not None and max_frames < 0:
            raise ValueError("max_frames cannot be negative")
        if max_frames == 0:
            return
        interval = 1.0 / self.rate_hz
        next_due = time.monotonic()
        sequence = 0
        async for frame in source:
            if stop_event is not None and stop_event.is_set():
                break
            now = time.monotonic()
            if now < next_due:
                await asyncio.sleep(next_due - now)
            if stop_event is not None and stop_event.is_set():
                break
            sample = FrameSample(frame=frame, timestamp=time.time(), sequence=sequence)
            sequence += 1
            yield sample
            if max_frames is not None and sequence >= max_frames:
                break
            next_due = max(next_due + interval, time.monotonic())

    async def run(
        self,
        source: AsyncIterable[Any],
        callback: FrameCallback,
        *,
        stop_event: Optional[asyncio.Event] = None,
        max_frames: Optional[int] = None,
    ) -> int:
        """Forward selected frames and return the number processed."""
        count = 0
        async for sample in self.stream(source, stop_event=stop_event, max_frames=max_frames):
            result = callback(sample)
            if inspect.isawaitable(result):
                await result
            count += 1
        return count

    sample = run
