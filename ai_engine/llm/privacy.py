"""Payload minimization, lightweight PII scrubbing, and consent helpers.

This module is intentionally conservative.  It does not attempt to identify
every possible personal detail; it removes common high-signal identifiers and
limits the amount of context that can leave the process.  Callers should still
avoid putting secrets or unnecessary personal data into prompts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from .errors import ConsentRequiredError, PayloadError
from .types import ChatMessage, ChatRequest, coerce_message


_EMAIL_RE = re.compile(r"(?<![\w.+-])[\w.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![\w.-])")
_SSN_RE = re.compile(r"(?<!\d)\d{3}[- ]\d{2}[- ]\d{4}(?!\d)")
_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(?\d{3}\)?[ .-])\d{3}[ .-]\d{4}(?!\w)"
)
_IP_RE = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
_API_KEY_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9_]{12,}|xox[baprs]-[A-Za-z0-9-]{12,})(?![A-Za-z0-9])"
)

_ALLOWED_PERSONALIZATION_KEYS = frozenset(
    {
        "style",
        "tone",
        "preferences",
        "goals",
        "support_needs",
        "language",
        "accessibility",
    }
)


@dataclass(frozen=True)
class Consent:
    """Explicit consent flags for data uses performed by the LLM layer."""

    llm: bool = False
    retrieval: bool = False
    personalization: bool = False

    def allows(self, purpose: str = "llm") -> bool:
        if purpose in {"llm", "model", "provider"}:
            return self.llm
        return bool(getattr(self, purpose, False))


def has_consent(consent: Any, purpose: str = "llm") -> bool:
    """Return whether an explicitly granted consent value allows ``purpose``."""

    if consent is True:
        return True
    if consent is False or consent is None:
        return False
    if isinstance(consent, Consent):
        return consent.allows(purpose)
    if isinstance(consent, Mapping):
        if purpose in consent:
            return bool(consent[purpose])
        for key in ("llm", "model", "provider", "granted", "allowed"):
            if key in consent:
                return bool(consent[key])
        return False
    allows = getattr(consent, "allows", None)
    if callable(allows):
        try:
            return bool(allows(purpose))
        except TypeError:
            return bool(allows())
    for attr in (purpose, "llm", "granted", "allowed"):
        if hasattr(consent, attr):
            return bool(getattr(consent, attr))
    return False


def ensure_consent(consent: Any, purpose: str = "llm") -> None:
    """Raise unless the caller supplied explicit consent."""

    if not has_consent(consent, purpose):
        raise ConsentRequiredError(purpose)


class ConsentGate:
    """Reusable consent gate for services that send text to a provider."""

    def __init__(self, purpose: str = "llm") -> None:
        self.purpose = purpose

    def check(self, consent: Any) -> bool:
        return has_consent(consent, self.purpose)

    def require(self, consent: Any) -> None:
        ensure_consent(consent, self.purpose)


def scrub_pii(value: str | None) -> str:
    """Replace common direct identifiers with stable category markers."""

    if value is None:
        return ""
    text = str(value)
    text = _API_KEY_RE.sub("[SECRET]", text)
    text = _EMAIL_RE.sub("[EMAIL]", text)
    text = _SSN_RE.sub("[SSN]", text)
    # Apply cards before phones: a spaced card number can otherwise resemble
    # several phone-like groups.
    text = _CARD_RE.sub("[CARD]", text)
    text = _PHONE_RE.sub("[PHONE]", text)
    text = _IP_RE.sub("[IP]", text)
    return text


redact_pii = scrub_pii


def _bounded_text(value: Any, limit: int) -> str:
    text = scrub_pii("" if value is None else str(value)).strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _safe_personalization(value: Mapping[str, Any] | None, *, value_limit: int) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    result: dict[str, Any] = {}
    for key, raw in value.items():
        name = str(key)
        if name not in _ALLOWED_PERSONALIZATION_KEYS:
            continue
        if isinstance(raw, (str, int, float, bool)):
            result[name] = _bounded_text(raw, value_limit) if isinstance(raw, str) else raw
        elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray, str)):
            items = [_bounded_text(item, value_limit) for item in raw[:5]]
            result[name] = [item for item in items if item]
    return result


@dataclass(frozen=True)
class MinimizedPayload:
    """The only context the LLM client is permitted to forward."""

    current_text: str
    history: tuple[ChatMessage, ...] = ()
    retrieval_snippets: tuple[str, ...] = ()
    personalization: Mapping[str, Any] = None  # type: ignore[assignment]
    system_prompt: str | None = None

    def __post_init__(self) -> None:
        if self.personalization is None:
            object.__setattr__(self, "personalization", {})

    @property
    def messages(self) -> tuple[ChatMessage, ...]:
        messages: list[ChatMessage] = []
        if self.system_prompt:
            messages.append(ChatMessage("system", self.system_prompt))
        messages.extend(self.history)
        if self.current_text:
            messages.append(ChatMessage("user", self.current_text))
        if self.retrieval_snippets:
            context = "\n\n".join(self.retrieval_snippets)
            messages.insert(
                1 if self.system_prompt else 0,
                ChatMessage("system", f"Relevant context:\n{context}"),
            )
        return tuple(messages)

    def as_dict(self) -> dict[str, Any]:
        return {
            "current_text": self.current_text,
            "history": [item.as_dict() for item in self.history],
            "retrieval_snippets": list(self.retrieval_snippets),
            "personalization": dict(self.personalization),
            "system_prompt": self.system_prompt,
            "messages": [item.as_dict() for item in self.messages],
        }

    to_dict = as_dict


def minimize_payload(
    current_text: str | None = None,
    *,
    history: Iterable[Any] | None = None,
    retrieval_snippets: Iterable[Any] | None = None,
    personalization: Mapping[str, Any] | None = None,
    messages: Iterable[Any] | None = None,
    system_prompt: str | None = None,
    max_history: int = 6,
    max_history_chars: int = 1600,
    max_snippets: int = 4,
    max_snippet_chars: int = 1200,
    max_current_chars: int = 6000,
    personalization_value_chars: int = 240,
    consent: Any = None,
    require_consent: bool = False,
) -> MinimizedPayload:
    """Keep only short, relevant context and scrub common direct identifiers.

    The function intentionally has no logging side effect and returns a new
    object.  Unknown personalization keys and arbitrary metadata are dropped.
    """

    if require_consent:
        ensure_consent(consent, "llm")

    message_items = [coerce_message(item) for item in (messages or ())]
    history_items = [coerce_message(item) for item in (history or ())]

    if message_items and not current_text:
        # The last user message is the current turn; preceding messages become
        # the bounded history.  If there is no user role, use the last message
        # as a conservative current turn.
        current_index = next(
            (index for index in range(len(message_items) - 1, -1, -1) if message_items[index].role == "user"),
            len(message_items) - 1,
        )
        current_text = message_items[current_index].content
        history_items = message_items[:current_index]
    elif message_items and not history_items:
        # When a caller supplies both a canonical message list and an explicit
        # current turn, retain the messages as history without appending a
        # second copy of the current turn.
        last_user = next(
            (index for index in range(len(message_items) - 1, -1, -1) if message_items[index].role == "user"),
            len(message_items) - 1,
        )
        history_items = message_items[:last_user]

    safe_current = _bounded_text(current_text, max_current_chars)
    bounded_history: list[ChatMessage] = []
    selected_history = history_items[-max(0, max_history) :] if max_history > 0 else []
    for item in selected_history:
        role = item.role if item.role in {"system", "user", "assistant", "tool"} else "user"
        content = _bounded_text(item.content, max_history_chars)
        if content:
            bounded_history.append(ChatMessage(role, content))

    snippets: list[str] = []
    for item in list(retrieval_snippets or ())[: max(0, max_snippets)]:
        text = _bounded_text(item, max_snippet_chars)
        if text:
            snippets.append(text)

    safe_system = _bounded_text(system_prompt, max_history_chars) if system_prompt else None
    return MinimizedPayload(
        current_text=safe_current,
        history=tuple(bounded_history),
        retrieval_snippets=tuple(snippets),
        personalization=_safe_personalization(
            personalization,
            value_limit=personalization_value_chars,
        ),
        system_prompt=safe_system,
    )


def sanitize_request(request: ChatRequest, *, require_consent: bool = False) -> ChatRequest:
    """Return a request containing only minimized, scrubbed context."""

    payload = minimize_payload(
        request.current_text,
        history=request.history,
        retrieval_snippets=request.retrieval_snippets,
        personalization=request.personalization,
        messages=request.messages,
        system_prompt=request.system_prompt,
        consent=request.consent_granted if request.consent_granted is not None else request.consent,
        require_consent=require_consent,
    )
    return ChatRequest(
        messages=payload.messages,
        current_text=payload.current_text,
        history=payload.history,
        retrieval_snippets=payload.retrieval_snippets,
        personalization=payload.personalization,
        system_prompt=payload.system_prompt,
        model=request.model,
        temperature=request.temperature,
        max_tokens=request.max_tokens,
        stop=request.stop,
        timeout=request.timeout,
        consent_granted=request.consent_granted,
        consent=request.consent,
        cancellation=request.cancellation,
        request_id=request.request_id,
    )


build_minimized_payload = minimize_payload
sanitize_payload = minimize_payload
minimize_context = minimize_payload


__all__ = [
    "Consent",
    "ConsentGate",
    "MinimizedPayload",
    "build_minimized_payload",
    "ensure_consent",
    "has_consent",
    "minimize_payload",
    "minimize_context",
    "redact_pii",
    "sanitize_request",
    "sanitize_payload",
    "scrub_pii",
]
