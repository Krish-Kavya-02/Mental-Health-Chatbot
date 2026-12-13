"""Errors raised by the provider-agnostic LLM layer.

The exception messages in this module deliberately contain provider metadata
only.  Request and response bodies are never included, which makes it harder
for an accidental error report to become a prompt/response log.
"""

from __future__ import annotations

from typing import Any


class LLMError(Exception):
    """Base class for expected LLM-layer failures."""


class ProviderError(LLMError):
    """A provider could not complete a request."""

    def __init__(
        self,
        message: str = "provider request failed",
        *,
        provider: str | None = None,
        retryable: bool = True,
        cause: BaseException | None = None,
    ) -> None:
        # Do not interpolate exception text from HTTP clients: those strings
        # can contain URLs, request fragments, or response bodies.
        safe_message = str(message).splitlines()[0][:240] if message else "provider request failed"
        super().__init__(safe_message)
        self.provider = provider
        self.retryable = retryable
        self.cause = cause


class ProviderUnavailableError(ProviderError):
    """A provider's optional runtime dependency or configuration is absent."""

    def __init__(self, provider: str, message: str = "provider is unavailable") -> None:
        super().__init__(message, provider=provider, retryable=False)


class CircuitOpenError(ProviderError):
    """Raised when a provider is temporarily disabled by its circuit breaker."""

    def __init__(self, provider: str) -> None:
        super().__init__("provider circuit is open", provider=provider, retryable=True)


class ConsentRequiredError(LLMError):
    """The caller did not grant the consent required to send text to a model."""

    def __init__(self, purpose: str = "llm") -> None:
        self.purpose = purpose
        super().__init__(f"explicit consent is required for {purpose}")


ConsentRequired = ConsentRequiredError


class PayloadError(LLMError):
    """The input payload cannot be safely minimized."""


def provider_error(
    provider: str,
    exc: BaseException,
    *,
    retryable: bool = True,
) -> ProviderError:
    """Convert an arbitrary exception without exposing its payload.

    This helper is intentionally small and public so adapters can use the
    same safe conversion policy without importing an HTTP client.
    """

    if isinstance(exc, ProviderError):
        return exc
    return ProviderError(
        "provider request failed",
        provider=provider,
        retryable=retryable,
        cause=exc,
    )


__all__ = [
    "CircuitOpenError",
    "ConsentRequiredError",
    "ConsentRequired",
    "LLMError",
    "PayloadError",
    "ProviderError",
    "ProviderUnavailableError",
    "provider_error",
]
