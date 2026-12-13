"""Per-provider circuit breakers used by the fallback router."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Mapping

from .errors import CircuitOpenError


@dataclass(frozen=True)
class CircuitSnapshot:
    provider: str
    state: str
    failures: int
    opened_at: float | None
    recovery_seconds: float


class CircuitBreaker:
    """A small closed/open/half-open breaker for one provider.

    The lock only protects counters and state.  Network work never runs while
    holding it, so a slow provider cannot block health checks for another one.
    """

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

    def __init__(
        self,
        provider: str,
        *,
        failure_threshold: int = 2,
        recovery_seconds: float = 30.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.provider = provider
        self.failure_threshold = max(1, int(failure_threshold))
        self.recovery_seconds = max(0.0, float(recovery_seconds))
        self._clock = clock or time.monotonic
        self._state = self.CLOSED
        self._failures = 0
        self._opened_at: float | None = None
        self._half_open_probe = False
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        with self._lock:
            self._refresh_locked()
            return self._state

    @property
    def failure_count(self) -> int:
        with self._lock:
            return self._failures

    def before_call(self) -> None:
        with self._lock:
            self._refresh_locked()
            if self._state == self.OPEN:
                raise CircuitOpenError(self.provider)
            if self._state == self.HALF_OPEN:
                if self._half_open_probe:
                    raise CircuitOpenError(self.provider)
                self._half_open_probe = True

    def record_success(self) -> None:
        with self._lock:
            self._state = self.CLOSED
            self._failures = 0
            self._opened_at = None
            self._half_open_probe = False

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            self._half_open_probe = False
            if self._failures >= self.failure_threshold:
                self._state = self.OPEN
                self._opened_at = self._clock()

    def snapshot(self) -> CircuitSnapshot:
        with self._lock:
            self._refresh_locked()
            return CircuitSnapshot(
                provider=self.provider,
                state=self._state,
                failures=self._failures,
                opened_at=self._opened_at,
                recovery_seconds=self.recovery_seconds,
            )

    def reset(self) -> None:
        self.record_success()

    def _refresh_locked(self) -> None:
        if self._state == self.OPEN and self._opened_at is not None:
            if self._clock() - self._opened_at >= self.recovery_seconds:
                self._state = self.HALF_OPEN
                self._half_open_probe = False


class CircuitBreakerRegistry:
    """Lazily create one breaker per provider name."""

    def __init__(
        self,
        *,
        failure_threshold: int = 2,
        recovery_seconds: float = 30.0,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_seconds = recovery_seconds
        self._breakers: dict[str, CircuitBreaker] = {}
        self._lock = threading.Lock()

    def get(self, provider: str) -> CircuitBreaker:
        key = str(provider).strip().lower()
        with self._lock:
            breaker = self._breakers.get(key)
            if breaker is None:
                breaker = CircuitBreaker(
                    key,
                    failure_threshold=self.failure_threshold,
                    recovery_seconds=self.recovery_seconds,
                )
                self._breakers[key] = breaker
            return breaker

    def snapshot(self) -> Mapping[str, CircuitSnapshot]:
        with self._lock:
            names = tuple(self._breakers)
        return {name: self.get(name).snapshot() for name in names}

    def reset(self, provider: str | None = None) -> None:
        if provider is not None:
            self.get(provider).reset()
            return
        with self._lock:
            breakers = tuple(self._breakers.values())
        for breaker in breakers:
            breaker.reset()


__all__ = [
    "CircuitBreaker",
    "CircuitBreakerRegistry",
    "CircuitSnapshot",
]
