"""Built-in LLM provider implementations and factory."""

from __future__ import annotations

from typing import Any

from ..config import LLMConfig, ProviderSettings
from ..errors import LLMError
from .base import AsyncLLMProvider, BaseAsyncLLMProvider
from .chatgpt_oauth import ChatGPTOAuth, ChatGPTOAuthProvider
from .fake import FakeLLMProvider, FakeProvider
from .openai_compatible import OpenAICompatibleProvider, OpenAIProvider


def normalize_provider_name(name: str) -> str:
    value = str(name).strip().lower().replace("-", "_")
    return {
        "openai": "openai_compatible",
        "openai_compat": "openai_compatible",
        "chatgpt": "chatgpt_oauth",
    }.get(value, value)


def create_provider(
    name: str,
    config: LLMConfig | None = None,
    *,
    transport: Any = None,
    **overrides: Any,
) -> AsyncLLMProvider:
    """Create one provider without importing optional runtimes eagerly."""

    provider_name = normalize_provider_name(name)
    resolved = config or LLMConfig.from_env()
    settings = resolved.provider_settings(provider_name)
    if provider_name == "fake":
        return FakeProvider(
            response=str(overrides.pop("response", "I’m here with you.")),
            model=overrides.pop("model", settings.model),
            delay=float(overrides.pop("delay", 0.0)),
            chunks=overrides.pop("chunks", None),
        )
    if provider_name == "openai_compatible":
        return OpenAICompatibleProvider(
            base_url=overrides.pop("base_url", settings.base_url or "http://127.0.0.1:8000/v1"),
            api_key=overrides.pop("api_key", settings.api_key),
            model=overrides.pop("model", settings.model),
            timeout=overrides.pop("timeout", settings.timeout),
            max_tokens=overrides.pop("max_tokens", settings.max_tokens),
            temperature=overrides.pop("temperature", settings.temperature),
            headers=overrides.pop("headers", settings.headers),
            transport=transport if transport is not None else overrides.pop("transport", None),
        )
    if provider_name == "chatgpt_oauth":
        return ChatGPTOAuthProvider(
            oauth_token=overrides.pop("oauth_token", settings.oauth_token or settings.api_key),
            base_url=overrides.pop("base_url", settings.base_url or "https://api.openai.com/v1"),
            model=overrides.pop("model", settings.model or ""),
            timeout=overrides.pop("timeout", settings.timeout),
            max_tokens=overrides.pop("max_tokens", settings.max_tokens),
            temperature=overrides.pop("temperature", settings.temperature),
            headers=overrides.pop("headers", settings.headers),
            token_provider=overrides.pop("token_provider", None),
            model_resolver=overrides.pop("model_resolver", None),
            transport=transport if transport is not None else overrides.pop("transport", None),
        )
    raise LLMError(f"unknown LLM provider: {provider_name}")


build_provider = create_provider


__all__ = [
    "AsyncLLMProvider",
    "BaseAsyncLLMProvider",
    "ChatGPTOAuth",
    "ChatGPTOAuthProvider",
    "FakeLLMProvider",
    "FakeProvider",
    "OpenAICompatibleProvider",
    "OpenAIProvider",
    "ProviderSettings",
    "build_provider",
    "create_provider",
    "normalize_provider_name",
]
