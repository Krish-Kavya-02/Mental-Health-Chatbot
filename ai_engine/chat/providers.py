"""A small provider protocol plus offline and OpenAI-compatible transports.

No provider SDK is required.  The transport uses the standard library so the
chat core can be tested offline and applications can plug in any compatible
endpoint without changing orchestration code.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Iterator, Mapping, Optional, Protocol, Sequence, runtime_checkable


class ProviderError(RuntimeError):
    pass


class CancelledError(ProviderError):
    """Raised when a streaming request is cancelled by its caller."""


class CancellationToken:
    """Thread-safe cancellation primitive shared by orchestrator/providers."""

    def __init__(self, event: Optional[Any] = None) -> None:
        self._event = event if event is not None and hasattr(event, "is_set") else threading.Event()

    def cancel(self) -> None:
        setter = getattr(self._event, "set", None)
        if callable(setter):
            setter()

    def is_cancelled(self) -> bool:
        return bool(self._event.is_set())

    # ``threading.Event``-compatible spelling helps custom providers use the
    # token without knowing this class.
    is_set = is_cancelled

    @property
    def event(self) -> Any:
        return self._event

    def raise_if_cancelled(self) -> None:
        if self.is_cancelled():
            raise CancelledError("stream cancelled")


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str

    def as_dict(self) -> Dict[str, str]:
        return {"role": self.role, "content": self.content}


@runtime_checkable
class ChatProvider(Protocol):
    """Minimal protocol consumed by :class:`ChatOrchestrator`."""

    def stream(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        cancellation: Optional[CancellationToken] = None,
        request_id: Optional[str] = None,
        **kwargs: Any,
    ) -> Iterable[str]:
        ...

    def cancel(self, request_id: Optional[str] = None) -> None:
        ...


class FakeProvider:
    """Deterministic streaming provider for tests and offline development."""

    def __init__(
        self,
        response: str | Iterable[str] | Callable[[Sequence[Mapping[str, str]]], Any] = "",
        *,
        chunk_size: int = 24,
        delay: float = 0.0,
    ) -> None:
        self.response = response
        self.chunk_size = max(1, int(chunk_size))
        self.delay = max(0.0, float(delay))
        self.calls: list[Sequence[Mapping[str, str]]] = []
        self.cancelled = False
        self._active: Dict[str, CancellationToken] = {}

    def stream(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        cancellation: Optional[CancellationToken] = None,
        cancel_token: Optional[CancellationToken] = None,
        request_id: Optional[str] = None,
        **_: Any,
    ) -> Iterator[str]:
        token = cancellation or cancel_token or CancellationToken()
        request_id = request_id or uuid.uuid4().hex
        self.calls.append(messages)
        self._active[request_id] = token
        self.cancelled = False
        try:
            value = self.response(messages) if callable(self.response) else self.response
            if isinstance(value, str):
                chunks: Iterable[Any] = (
                    value[index : index + self.chunk_size]
                    for index in range(0, len(value), self.chunk_size)
                )
            else:
                chunks = value
            for chunk in chunks:
                if token.is_cancelled():
                    self.cancelled = True
                    raise CancelledError("fake stream cancelled")
                if self.delay:
                    time.sleep(self.delay)
                if chunk is not None and str(chunk):
                    yield str(chunk)
        finally:
            self._active.pop(request_id, None)

    def cancel(self, request_id: Optional[str] = None) -> None:
        self.cancelled = True
        if request_id is None:
            tokens = list(self._active.values())
        else:
            token = self._active.get(request_id)
            tokens = [token] if token is not None else []
        for token in tokens:
            token.cancel()


OfflineProvider = FakeProvider


class OpenAICompatibleTransport:
    """Streaming transport for an endpoint implementing chat completions."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        *,
        model: str,
        endpoint: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = 60.0,
        headers: Optional[Mapping[str, str]] = None,
        opener: Optional[Callable[..., Any]] = None,
    ) -> None:
        raw_url = endpoint or base_url
        if not str(raw_url or "").strip():
            raise ValueError("base_url or endpoint is required")
        if not str(model).strip():
            raise ValueError("model is required")
        self.base_url = str(raw_url).rstrip("/")
        self.model = str(model)
        self.api_key = api_key
        self.timeout = float(timeout)
        self.headers = dict(headers or {})
        self._opener = opener or urllib.request.urlopen
        self._active: Dict[str, tuple[CancellationToken, Any]] = {}
        self._lock = threading.RLock()

    @property
    def endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return self.base_url + "/chat/completions"

    def stream(
        self,
        messages: Sequence[Mapping[str, str] | ChatMessage | str],
        *,
        cancellation: Optional[CancellationToken] = None,
        cancel_token: Optional[CancellationToken] = None,
        request_id: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **_: Any,
    ) -> Iterator[str]:
        token = cancellation or cancel_token or CancellationToken()
        request_id = request_id or uuid.uuid4().hex
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [_message_dict(message) for message in messages],
            "stream": True,
        }
        if temperature is not None:
            payload["temperature"] = float(temperature)
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        headers.update(self.headers)
        if self.api_key:
            headers.setdefault("Authorization", "Bearer " + self.api_key)
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        response: Any = None
        with self._lock:
            self._active[request_id] = (token, None)
        try:
            token.raise_if_cancelled()
            try:
                response = self._opener(request, timeout=self.timeout)
            except TypeError:
                # Simple test doubles often accept only the request object.
                response = self._opener(request)
            with self._lock:
                self._active[request_id] = (token, response)
            token.raise_if_cancelled()
            for line in _response_lines(response):
                token.raise_if_cancelled()
                for content in _parse_stream_line(line):
                    token.raise_if_cancelled()
                    if content:
                        yield content
        except CancelledError:
            self._close(response)
            raise
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            raise ProviderError(f"provider returned HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise ProviderError(f"provider connection failed: {exc.reason}") from exc
        except OSError as exc:
            if token.is_cancelled():
                raise CancelledError("stream cancelled") from exc
            raise ProviderError(f"provider connection failed: {exc}") from exc
        except Exception as exc:
            if token.is_cancelled():
                raise CancelledError("stream cancelled") from exc
            raise ProviderError(f"provider stream failed: {exc}") from exc
        finally:
            self._close(response)
            with self._lock:
                self._active.pop(request_id, None)

    def cancel(self, request_id: Optional[str] = None) -> None:
        with self._lock:
            items = (
                list(self._active.items())
                if request_id is None
                else [(request_id, self._active[request_id])]
                if request_id in self._active
                else []
            )
        for _key, (token, response) in items:
            token.cancel()
            self._close(response)

    cancel_stream = cancel

    @staticmethod
    def _close(response: Any) -> None:
        close = getattr(response, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass


OpenAICompatibleProvider = OpenAICompatibleTransport
OpenAICompatibleStreamingProvider = OpenAICompatibleTransport
OfflineStreamingProvider = FakeProvider
ProviderProtocol = ChatProvider


def _message_dict(message: Mapping[str, str] | ChatMessage | str) -> Dict[str, str]:
    if isinstance(message, ChatMessage):
        return message.as_dict()
    if isinstance(message, Mapping):
        return {"role": str(message.get("role") or "user"), "content": str(message.get("content") or "")}
    return {"role": "user", "content": str(message)}


def _response_lines(response: Any) -> Iterator[str]:
    if hasattr(response, "iter_lines"):
        for raw in response.iter_lines():
            yield _decode_line(raw)
        return
    for raw in response:
        yield _decode_line(raw)


def _decode_line(raw: Any) -> str:
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def _parse_stream_line(line: str) -> Iterator[str]:
    line = line.strip()
    if not line or line.startswith(":"):
        return
    if line.lower().startswith("data:"):
        line = line[5:].strip()
    if line == "[DONE]":
        return
    try:
        payload = json.loads(line)
    except (TypeError, ValueError):
        # A few compatible endpoints emit plain text data lines.
        yield line
        return
    if isinstance(payload, str):
        yield payload
        return
    if not isinstance(payload, Mapping):
        return
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        choice = choices[0] if isinstance(choices[0], Mapping) else {}
        delta = choice.get("delta") if isinstance(choice, Mapping) else None
        if isinstance(delta, Mapping):
            yield from _content_values(delta.get("content"))
        elif isinstance(choice, Mapping):
            message = choice.get("message")
            if isinstance(message, Mapping):
                yield from _content_values(message.get("content"))
            else:
                yield from _content_values(choice.get("text"))
    else:
        yield from _content_values(payload.get("content"))


def _content_values(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, Mapping):
                value = item.get("text") or item.get("content")
                if isinstance(value, str):
                    yield value


__all__ = [
    "CancelledError",
    "CancellationToken",
    "ChatMessage",
    "ChatProvider",
    "FakeProvider",
    "OfflineProvider",
    "OpenAICompatibleProvider",
    "OpenAICompatibleStreamingProvider",
    "OpenAICompatibleTransport",
    "OfflineStreamingProvider",
    "ProviderProtocol",
    "ProviderError",
]
