"""Environment-backed configuration for the LLM providers."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Mapping, MutableMapping


DEFAULT_SAFE_RESPONSE = (
    "I’m having trouble reaching the response service right now. "
    "Please try again in a moment. If you may be in immediate danger, "
    "contact local emergency services or a crisis line."
)
SAFE_RESPONSE = DEFAULT_SAFE_RESPONSE
SAFE_CANNED_RESPONSE = DEFAULT_SAFE_RESPONSE
DEFAULT_PROVIDER = "chatgpt_oauth"
DEFAULT_FALLBACKS: tuple[str, ...] = ("openai_compatible", "fake")

_KNOWN_PROVIDERS = ("chatgpt_oauth", "openai_compatible", "fake")
_DEFAULT_MODELS = {
    # ChatGPT plan models are account-scoped.  The OAuth client resolves this
    # from /v1/models rather than assuming a globally available slug.
    "chatgpt_oauth": "",
    "openai_compatible": "gpt-4o-mini",
    "fake": "fake",
}


@dataclass(frozen=True)
class ProviderSettings:
    """Resolved settings for one provider."""

    name: str
    model: str
    base_url: str | None = None
    api_key: str | None = None
    oauth_token: str | None = None
    reasoning_effort: str | None = None
    timeout: float = 45.0
    max_tokens: int = 512
    temperature: float = 0.2
    headers: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class LLMConfig:
    """Provider selection and common generation defaults.

    Per-provider mappings take precedence over the common fields.  This keeps
    the constructor convenient for tests while allowing environment variables
    such as ``LLM_OPENAI_COMPATIBLE_MODEL`` and provider-specific timeouts.
    """

    provider: str = DEFAULT_PROVIDER
    fallbacks: tuple[str, ...] = DEFAULT_FALLBACKS
    model: str | None = None
    timeout: float = 45.0
    max_tokens: int = 512
    temperature: float = 0.2
    safe_response: str = DEFAULT_SAFE_RESPONSE
    models: Mapping[str, str] = field(default_factory=dict)
    base_urls: Mapping[str, str] = field(default_factory=dict)
    api_keys: Mapping[str, str] = field(default_factory=dict)
    oauth_tokens: Mapping[str, str] = field(default_factory=dict)
    reasoning_efforts: Mapping[str, str] = field(default_factory=dict)
    timeouts: Mapping[str, float] = field(default_factory=dict)
    max_tokens_by_provider: Mapping[str, int] = field(default_factory=dict)
    temperatures: Mapping[str, float] = field(default_factory=dict)
    headers: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    breaker_failure_threshold: int = 2
    breaker_recovery_seconds: float = 30.0

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "LLMConfig":
        env = dict(os.environ if environ is None else environ)
        provider = _normal_provider(env.get("LLM_PROVIDER") or DEFAULT_PROVIDER) or DEFAULT_PROVIDER
        configured_fallbacks = env.get("LLM_FALLBACKS")
        fallbacks = _parse_fallbacks(
            configured_fallbacks if configured_fallbacks is not None else ",".join(DEFAULT_FALLBACKS),
            provider,
        )

        models: dict[str, str] = {}
        base_urls: dict[str, str] = {}
        api_keys: dict[str, str] = {}
        oauth_tokens: dict[str, str] = {}
        timeouts: dict[str, float] = {}
        max_tokens: dict[str, int] = {}
        temperatures: dict[str, float] = {}

        common_model = _clean(env.get("LLM_MODEL"))
        common_timeout = _float(env.get("LLM_TIMEOUT", env.get("LLM_TIMEOUT_SECONDS")), 45.0)
        common_max_tokens = _int(env.get("LLM_MAX_TOKENS"), 512)
        common_temperature = _float(env.get("LLM_TEMPERATURE"), 0.2)

        for name in _KNOWN_PROVIDERS:
            prefix = _env_prefix(name)
            model = _first(env, f"LLM_{prefix}_MODEL", _provider_alias_key(name, "MODEL"))
            if model:
                models[name] = model
            timeout = _first(env, f"LLM_{prefix}_TIMEOUT", f"LLM_{prefix}_TIMEOUT_SECONDS")
            if timeout is not None:
                timeouts[name] = _float(timeout, common_timeout)
            provider_max = _first(env, f"LLM_{prefix}_MAX_TOKENS")
            if provider_max is not None:
                max_tokens[name] = _int(provider_max, common_max_tokens)
            provider_temperature = _first(env, f"LLM_{prefix}_TEMPERATURE")
            if provider_temperature is not None:
                temperatures[name] = _float(provider_temperature, common_temperature)

        # Primary-provider generic variables are convenient in local .env
        # files and should only override that provider.
        if common_model:
            models.setdefault(provider, common_model)

        base_urls.update(
            _nonempty_values(
                {
                    "openai_compatible": _first(
                        env,
                        "LLM_OPENAI_COMPATIBLE_BASE_URL",
                        "OPENAI_BASE_URL",
                        "LLM_OPENAI_BASE_URL",
                    ),
                    "chatgpt_oauth": _first(
                        env,
                        "LLM_CHATGPT_OAUTH_BASE_URL",
                        "CHATGPT_OAUTH_BASE_URL",
                        "CHATGPT_BASE_URL",
                    ),
                }
            )
        )
        api_keys.update(
            _nonempty_values(
                {
                    "openai_compatible": _first(
                        env,
                        "LLM_OPENAI_COMPATIBLE_API_KEY",
                        "OPENAI_API_KEY",
                        "LLM_OPENAI_API_KEY",
                    ),
                    "chatgpt_oauth": _first(
                        env,
                        "LLM_CHATGPT_OAUTH_API_KEY",
                        "CHATGPT_OAUTH_API_KEY",
                    ),
                }
            )
        )
        oauth_tokens.update(
            _nonempty_values(
                {
                    "chatgpt_oauth": _first(
                        env,
                        "LLM_CHATGPT_OAUTH_TOKEN",
                        "CHATGPT_OAUTH_TOKEN",
                        "CHATGPT_ACCESS_TOKEN",
                    )
                }
            )
        )

        return cls(
            provider=provider,
            fallbacks=fallbacks,
            model=models.get(provider),
            timeout=common_timeout,
            max_tokens=common_max_tokens,
            temperature=common_temperature,
            safe_response=env.get("LLM_SAFE_RESPONSE", DEFAULT_SAFE_RESPONSE).strip() or DEFAULT_SAFE_RESPONSE,
            models=models,
            base_urls=base_urls,
            api_keys=api_keys,
            oauth_tokens=oauth_tokens,
            reasoning_efforts=_nonempty_values({"chatgpt_oauth": _first(env, "LLM_CHATGPT_OAUTH_REASONING_EFFORT", "LLM_REASONING_EFFORT")}),
            timeouts=timeouts,
            max_tokens_by_provider=max_tokens,
            temperatures=temperatures,
            breaker_failure_threshold=max(1, _int(env.get("LLM_BREAKER_FAILURE_THRESHOLD"), 2)),
            breaker_recovery_seconds=max(0.0, _float(env.get("LLM_BREAKER_RECOVERY_SECONDS"), 30.0)),
        )

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] | None = None) -> "LLMConfig":
        """Spelling alias for callers that prefer the longer method name."""

        return cls.from_env(environ)

    def ordered_providers(self) -> tuple[str, ...]:
        """Return primary plus ordered, de-duplicated fallback names."""

        names: list[str] = []
        for value in (self.provider, *self.fallbacks):
            normalized = _normal_provider(value)
            if normalized and normalized not in names:
                names.append(normalized)
        return tuple(names)

    @property
    def provider_models(self) -> Mapping[str, str]:
        return self.models

    @property
    def provider_timeouts(self) -> Mapping[str, float]:
        return self.timeouts

    @property
    def provider_max_tokens(self) -> Mapping[str, int]:
        return self.max_tokens_by_provider

    @property
    def provider_temperatures(self) -> Mapping[str, float]:
        return self.temperatures

    def provider_settings(self, name: str | None = None) -> ProviderSettings:
        provider = _normal_provider(name or self.provider)
        model = self.models.get(provider) or (self.model if provider == self.provider else None)
        model = model or _DEFAULT_MODELS.get(provider, provider)
        base_url = self.base_urls.get(provider)
        timeout = self.timeouts.get(provider, self.timeout)
        max_tokens = self.max_tokens_by_provider.get(provider, self.max_tokens)
        temperature = self.temperatures.get(provider, self.temperature)
        return ProviderSettings(
            name=provider,
            model=model,
            base_url=base_url,
            api_key=self.api_keys.get(provider),
            oauth_token=self.oauth_tokens.get(provider),
            reasoning_effort=self.reasoning_efforts.get(provider),
            timeout=max(0.001, float(timeout)),
            max_tokens=max(1, int(max_tokens)),
            temperature=float(temperature),
            headers=dict(self.headers.get(provider, {})),
        )


def _normal_provider(value: str | None) -> str:
    normalized = (value or "").strip().lower().replace("-", "_")
    aliases = {
        "openai": "openai_compatible",
        "openai_compat": "openai_compatible",
        "chatgpt": "chatgpt_oauth",
        "chatgpt_oauth2": "chatgpt_oauth",
    }
    return aliases.get(normalized, normalized)


def _parse_fallbacks(value: str, primary: str) -> tuple[str, ...]:
    result: list[str] = []
    for item in value.replace(";", ",").split(","):
        name = _normal_provider(item)
        if name and name != primary and name not in result:
            result.append(name)
    return tuple(result)


def _env_prefix(provider: str) -> str:
    return provider.upper()


def _provider_alias_key(provider: str, suffix: str) -> str:
    aliases = {
        "openai_compatible": f"LLM_OPENAI_{suffix}",
        "chatgpt_oauth": f"LLM_CHATGPT_{suffix}",
    }
    return aliases.get(provider, f"LLM_{provider.upper()}_{suffix}")


def _first(env: Mapping[str, str], *keys: str) -> str | None:
    for key in keys:
        value = _clean(env.get(key))
        if value:
            return value
    return None


def _clean(value: str | None) -> str | None:
    value = value.strip() if value is not None else None
    return value or None


def _float(value: str | None, default: float) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _int(value: str | None, default: int) -> int:
    try:
        return int(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _nonempty_values(values: Mapping[str, str | None]) -> dict[str, str]:
    return {key: value for key, value in values.items() if value}


load_config = LLMConfig.from_env
load_from_env = LLMConfig.from_env
ProviderConfig = ProviderSettings


__all__ = [
    "DEFAULT_SAFE_RESPONSE",
    "DEFAULT_PROVIDER",
    "DEFAULT_FALLBACKS",
    "SAFE_CANNED_RESPONSE",
    "SAFE_RESPONSE",
    "LLMConfig",
    "ProviderSettings",
    "ProviderConfig",
    "load_config",
    "load_from_env",
]
