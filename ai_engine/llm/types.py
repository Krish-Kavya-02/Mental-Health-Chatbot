"""Small, dependency-free data types used by the LLM package."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, AsyncIterator, Iterable, Mapping, Sequence


Role = str
MessageLike = "ChatMessage | Mapping[str, Any]"


@dataclass(frozen=True)
class ChatMessage:
    """A provider-neutral chat message."""

    role: Role
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class Usage:
    """Token accounting returned by a provider when available."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    @property
    def input_tokens(self) -> int | None:
        return self.prompt_tokens

    @property
    def output_tokens(self) -> int | None:
        return self.completion_tokens

    def as_dict(self) -> dict[str, int | None]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }

    def __getitem__(self, key: str) -> int | None:
        return self.as_dict()[key]

    def get(self, key: str, default: Any = None) -> int | None:
        return self.as_dict().get(key, default)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> "Usage | None":
        if value is None:
            return None
        prompt = value.get("prompt_tokens", value.get("input_tokens"))
        completion = value.get("completion_tokens", value.get("output_tokens"))
        total = value.get("total_tokens")
        return cls(_as_int(prompt), _as_int(completion), _as_int(total))


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class CancellationToken:
    """Cooperative cancellation shared by a request and its provider.

    Cancelling the surrounding asyncio task remains supported and is the
    strongest form of cancellation.  This token additionally lets callers
    cancel a request by id without needing the provider's internal task.
    """

    _event: asyncio.Event = field(default_factory=asyncio.Event, compare=False, repr=False)

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def is_cancelled(self) -> bool:
        return self.cancelled

    async def wait(self) -> None:
        await self._event.wait()

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise asyncio.CancelledError()


@dataclass(frozen=True)
class ChatRequest:
    """A provider-neutral request.

    ``current_text``/``history``/``retrieval_snippets``/``personalization``
    are the preferred fields because they make payload minimization explicit.
    ``messages`` is retained for LangChain and OpenAI-compatible callers.
    """

    messages: Sequence[ChatMessage | Mapping[str, Any]] = field(default_factory=tuple)
    current_text: str | None = None
    history: Sequence[ChatMessage | Mapping[str, Any]] = field(default_factory=tuple)
    retrieval_snippets: Sequence[str] = field(default_factory=tuple)
    personalization: Mapping[str, Any] | None = None
    system_prompt: str | None = None
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    stop: Sequence[str] | None = None
    timeout: float | None = None
    consent_granted: bool | None = None
    # ``consent`` is a compatibility alias for callers that use a generic
    # consent object or mapping rather than a boolean flag.
    consent: Any = None
    cancellation: CancellationToken | None = None
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def with_cancellation(self, token: CancellationToken) -> "ChatRequest":
        return replace(self, cancellation=token)

    def with_messages(self, messages: Sequence[ChatMessage]) -> "ChatRequest":
        return replace(self, messages=tuple(messages))

    def to_messages(self) -> tuple[ChatMessage, ...]:
        return tuple(coerce_message(item) for item in self.messages)


@dataclass(frozen=True)
class StreamDelta:
    """A text delta emitted while a response is being generated."""

    delta: str
    provider: str | None = None
    model: str | None = None
    index: int = 0

    @property
    def text(self) -> str:
        return self.delta

    @property
    def content(self) -> str:
        return self.delta

    @property
    def kind(self) -> str:
        return "delta"

    @property
    def type(self) -> str:
        return "delta"

    @property
    def event_type(self) -> str:
        return self.type

    @property
    def is_final(self) -> bool:
        return False

    def as_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "delta": self.delta,
            "provider": self.provider,
            "model": self.model,
            "index": self.index,
        }


@dataclass(frozen=True)
class StreamDone:
    """The terminal record for a stream.

    A router always emits exactly one of these records after successful
    provider generation or after returning the safe response.
    """

    usage: Usage | None = None
    finish_reason: str = "stop"
    provider: str | None = None
    model: str | None = None
    error: str | None = None

    @property
    def delta(self) -> str:
        return ""

    @property
    def text(self) -> str:
        return ""

    @property
    def kind(self) -> str:
        return "done"

    @property
    def type(self) -> str:
        return "done"

    @property
    def event_type(self) -> str:
        return self.type

    @property
    def is_final(self) -> bool:
        return True

    @property
    def final(self) -> bool:
        return True

    def as_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "usage": self.usage.as_dict() if self.usage else None,
            "finish_reason": self.finish_reason,
            "provider": self.provider,
            "model": self.model,
            "error": self.error,
        }


# Friendly aliases used by integrations that call the terminal record a
# "finish" or "usage" record.
LLMDelta = StreamDelta
LLMFinal = StreamDone
UsageRecord = StreamDone
StreamEvent = StreamDelta | StreamDone
ChatDelta = StreamDelta
FinishRecord = StreamDone
StreamFinish = StreamDone
UsageEvent = StreamDone


@dataclass(frozen=True)
class ChatResponse:
    """A complete non-streaming response."""

    text: str
    usage: Usage | None = None
    finish_reason: str = "stop"
    provider: str | None = None
    model: str | None = None
    fallback: bool = False
    error: str | None = None

    @property
    def content(self) -> str:
        return self.text

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "content": self.text,
            "usage": self.usage.as_dict() if self.usage else None,
            "finish_reason": self.finish_reason,
            "provider": self.provider,
            "model": self.model,
            "fallback": self.fallback,
            "error": self.error,
        }


def coerce_message(value: ChatMessage | Mapping[str, Any] | Any) -> ChatMessage:
    """Convert common message objects without importing a chat framework."""

    if isinstance(value, ChatMessage):
        return value
    if isinstance(value, Mapping):
        role = str(value.get("role", "user"))
        content = value.get("content", "")
        return ChatMessage(role, _content_text(content))

    role = getattr(value, "role", None) or getattr(value, "type", None) or "user"
    content = getattr(value, "content", value)
    role_map = {"human": "user", "ai": "assistant", "chat": "user"}
    return ChatMessage(role_map.get(str(role), str(role)), _content_text(content))


def _content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray, str)):
        parts: list[str] = []
        for item in value:
            if isinstance(item, Mapping):
                text = item.get("text") or item.get("content")
                if text:
                    parts.append(str(text))
            elif item:
                parts.append(str(item))
        return "".join(parts)
    return "" if value is None else str(value)


def coerce_usage(value: Usage | Mapping[str, Any] | None) -> Usage | None:
    if value is None or isinstance(value, Usage):
        return value
    return Usage.from_mapping(value)


def coerce_stream_event(value: Any, *, provider: str | None = None) -> StreamEvent:
    """Normalize provider/framework chunks into the public event types."""

    if isinstance(value, (StreamDelta, StreamDone)):
        return value
    if isinstance(value, str):
        return StreamDelta(value, provider=provider)
    if isinstance(value, Mapping):
        event_type = str(value.get("type", value.get("kind", "delta"))).lower()
        if (
            event_type in {"done", "finish", "final", "usage"}
            or value.get("is_final")
            or "usage" in value
            or "finish_reason" in value
        ):
            return StreamDone(
                usage=coerce_usage(value.get("usage")),
                finish_reason=str(value.get("finish_reason", "stop")),
                provider=value.get("provider", provider),
                model=value.get("model"),
                error=value.get("error"),
            )
        text = value.get("delta", value.get("text", value.get("content", "")))
        return StreamDelta(_content_text(text), provider=value.get("provider", provider), model=value.get("model"))

    content = getattr(value, "content", None)
    if content is None:
        content = getattr(value, "text", value)
    return StreamDelta(_content_text(content), provider=provider)


__all__ = [
    "CancellationToken",
    "ChatMessage",
    "ChatDelta",
    "ChatRequest",
    "ChatResponse",
    "LLMDelta",
    "LLMFinal",
    "FinishRecord",
    "MessageLike",
    "StreamDelta",
    "StreamDone",
    "StreamEvent",
    "StreamFinish",
    "Usage",
    "UsageRecord",
    "UsageEvent",
    "coerce_message",
    "coerce_stream_event",
    "coerce_usage",
]
