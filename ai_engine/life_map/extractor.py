"""Evidence-first provider-neutral extraction and relative-date resolution."""

from __future__ import annotations

import json
import os
import re
import asyncio
import concurrent.futures
from datetime import date, datetime, timedelta
from dataclasses import replace
from typing import Any, Dict, Iterable, List, Mapping, Optional
from zoneinfo import ZoneInfo

from ..personalization.safety import is_crisis_message
from ..llm import ChatGPTOAuthClient, ChatGPTOAuthProvider, ChatRequest, LLMClient, LLMConfig
from .models import LifeEvent


def _timezone(name: Optional[str] = None) -> ZoneInfo:
    requested = name or os.getenv("MINDMATE_TIMEZONE", "Asia/Kolkata")
    try:
        return ZoneInfo(requested)
    except Exception:
        return ZoneInfo("UTC")


def _iso_now(now: Optional[datetime], tz: ZoneInfo) -> datetime:
    value = now or datetime.now(tz)
    if value.tzinfo is None:
        return value.replace(tzinfo=tz)
    return value.astimezone(tz)


def resolve_relative_date(value: Any, now: Optional[datetime] = None, timezone: Optional[str] = None) -> Optional[str]:
    """Resolve dates only when the text contains an understandable date.

    The returned value is an ISO calendar date in the configured local
    timezone.  Ambiguous numeric dates are rejected rather than guessed.
    """

    text = str(value or "").strip().lower()
    if not text:
        return None
    tz = _timezone(timezone)
    base = _iso_now(now, tz).date()
    if re.search(r"\bday after tomorrow\b", text):
        return (base + timedelta(days=2)).isoformat()
    if re.search(r"\btomorrow\b", text):
        return (base + timedelta(days=1)).isoformat()
    if re.search(r"\byesterday\b", text):
        return (base - timedelta(days=1)).isoformat()
    if re.search(r"\btoday\b|\btonight\b", text):
        return base.isoformat()
    match = re.search(r"\bin\s+(\d+)\s+days?\b", text)
    if match:
        return (base + timedelta(days=int(match.group(1)))).isoformat()
    match = re.search(r"\b(?:next|this)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", text)
    if match:
        weekdays = {name: index for index, name in enumerate(("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"))}
        target = weekdays[match.group(1)]
        delta = (target - base.weekday()) % 7
        if match.group(0).startswith("next"):
            delta = delta or 7
        return (base + timedelta(days=delta)).isoformat()
    match = re.search(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b", text)
    if match:
        try:
            return date(int(match.group(1)), int(match.group(2)), int(match.group(3))).isoformat()
        except ValueError:
            return None
    match = re.search(r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(20\d{2}))?\b", text)
    if match:
        months = {name: index for index, name in enumerate(("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"), 1)}
        year = int(match.group(3) or base.year)
        try:
            candidate = date(year, months[match.group(1)], int(match.group(2)))
        except ValueError:
            return None
        return candidate.isoformat()
    return None


class ProviderLifeEventClient:
    """Optional extraction adapter backed by the shared LLM provider layer.

    ``auto`` is inert until cloud consent is enabled. This makes Life Map a
    visible, separate privacy decision rather than a hidden network call.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: int = 45,
        *,
        provider: Optional[str] = None,
        cloud_allowed: bool = False,
    ) -> None:
        self.model = model or os.getenv("LLM_OPENAI_COMPATIBLE_MODEL") or os.getenv("OPENAI_MODEL") or ""
        self.base_url = (base_url or os.getenv("LLM_OPENAI_COMPATIBLE_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "").rstrip("/")
        self.timeout = max(1.0, float(timeout))
        self.provider = provider or os.getenv("MINDMATE_LIFE_MAP_PROVIDER", "auto")
        self.cloud_allowed = bool(cloud_allowed)
        self._client: Optional[LLMClient] = None

    def set_cloud_consent(self, enabled: bool) -> None:
        self.cloud_allowed = bool(enabled)
        self._client = None

    def _resolved_provider(self) -> str:
        requested = str(self.provider or "auto").strip().lower().replace("-", "_")
        if requested not in {"", "auto"}:
            return requested
        if self.cloud_allowed:
            return "chatgpt_oauth"
        return "none"

    def _build_client(self) -> Optional[LLMClient]:
        provider_name = self._resolved_provider()
        if provider_name in {"", "none", "offline", "disabled"}:
            return None
        config = LLMConfig.from_env()
        providers: Dict[str, Any] = {}
        if provider_name == "chatgpt_oauth":
            oauth = ChatGPTOAuthClient()
            configured_model = config.models.get("chatgpt_oauth")
            providers["chatgpt_oauth"] = ChatGPTOAuthProvider(
                base_url=oauth.config.api_base_url,
                token_provider=lambda oauth=oauth: oauth.refresh_access_token(),
                model_resolver=lambda oauth=oauth, configured_model=configured_model: oauth.choose_model(configured_model),
            )
        else:
            config = replace(config, provider=provider_name, fallbacks=())
        return LLMClient(config, providers=providers, require_consent=False, cloud_allowed=self.cloud_allowed)

    def generate(self, prompt: str) -> str:
        if self._client is None:
            try:
                self._client = self._build_client()
            except Exception:
                self._client = None
        if self._client is None:
            return ""
        self._client.cloud_allowed = self.cloud_allowed
        try:
            response = _run_sync(
                self._client.chat(
                    ChatRequest(current_text=str(prompt), max_tokens=500, temperature=0.0, consent_granted=self.cloud_allowed)
                )
            )
            if response.error or response.provider == "safe":
                return ""
            return str(response.text or "")
        except Exception:
            return ""


# Historical name retained for imports; it delegates to the shared lazy
# provider layer rather than performing raw OpenAI HTTP calls.
OpenAICompatibleLifeEventClient = ProviderLifeEventClient


def _run_sync(awaitable: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)
    result: List[Any] = []
    errors: List[BaseException] = []

    def worker() -> None:
        try:
            result.append(asyncio.run(awaitable))
        except BaseException as exc:
            errors.append(exc)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(worker).result()
    if errors:
        raise errors[0]
    return result[0]


def _json_payload(raw: str) -> Any:
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except ValueError:
        match = re.search(r"(\[.*\]|\{.*\})", text, flags=re.S)
        if not match:
            return []
        try:
            return json.loads(match.group(1))
        except ValueError:
            return []


def _supported_evidence(message: str, evidence: str) -> bool:
    normalized_message = " ".join(message.split()).lower()
    normalized_evidence = " ".join(str(evidence or "").split()).lower()
    return bool(normalized_evidence) and normalized_evidence in normalized_message


class LifeEventExtractor:
    """Extract only structured facts whose quoted evidence occurs in a message."""

    def __init__(self, client: Optional[Any] = None, timezone: Optional[str] = None) -> None:
        self.client = client or ProviderLifeEventClient()
        self.timezone = timezone or os.getenv("MINDMATE_TIMEZONE", "Asia/Kolkata")

    def set_cloud_consent(self, enabled: bool) -> None:
        setter = getattr(self.client, "set_cloud_consent", None)
        if callable(setter):
            setter(bool(enabled))

    def _prompt(self, message: str, observed_at: datetime) -> str:
        return (
            "Extract explicit life facts from the user's message. Return ONLY a JSON array. "
            "Never infer or diagnose. Every item must quote an exact substring in evidence. "
            "Fields: event_type, description, event_date, deadline, relationship, concern, evidence, confidence. "
            "Dates may be null; preserve relative wording in evidence. Confidence is 0..1. "
            f"Resolve dates relative to {observed_at.date().isoformat()} in timezone {self.timezone}.\n"
            f"USER MESSAGE:\n{message}"
        )

    def extract(self, message: str, observed_at: Optional[datetime] = None) -> List[LifeEvent]:
        text = str(message or "").strip()
        if not text or is_crisis_message(text):
            return []
        stamp = _iso_now(observed_at, _timezone(self.timezone))
        try:
            raw = self.client.generate(self._prompt(text, stamp))
        except Exception:
            return []
        payload = _json_payload(raw)
        if isinstance(payload, Mapping):
            payload = payload.get("events") or []
        if not isinstance(payload, list):
            return []
        result: List[LifeEvent] = []
        for item in payload:
            if not isinstance(item, Mapping):
                continue
            evidence = str(item.get("evidence") or "").strip()
            if not _supported_evidence(text, evidence):
                continue
            event_type = str(item.get("event_type") or "").strip().lower().replace(" ", "_")
            description = str(item.get("description") or evidence).strip()
            if not event_type or not description:
                continue
            try:
                confidence = max(0.0, min(1.0, float(item.get("confidence", 0.0))))
            except (TypeError, ValueError):
                confidence = 0.0
            if confidence <= 0:
                continue
            event_date = resolve_relative_date(item.get("event_date") or evidence, stamp, self.timezone)
            deadline = resolve_relative_date(item.get("deadline") or "", stamp, self.timezone)
            # A model cannot create a date from a field that is not supported by
            # the message; date resolution is therefore tied to evidence.
            if event_date and not resolve_relative_date(evidence, stamp, self.timezone) and not re.search(r"\b20\d{2}-\d{1,2}-\d{1,2}\b", evidence):
                event_date = None
            if deadline and not resolve_relative_date(evidence, stamp, self.timezone) and not re.search(r"\b20\d{2}-\d{1,2}-\d{1,2}\b", evidence):
                deadline = None
            result.append(LifeEvent(event_type=event_type, description=description, evidence=evidence, confidence=confidence, event_date=event_date, deadline=deadline, relationship=str(item.get("relationship") or "").strip() or None, concern=str(item.get("concern") or "").strip() or None, observed_at=stamp.isoformat()))
        return result


__all__ = [
    "LifeEventExtractor",
    "OpenAICompatibleLifeEventClient",
    "ProviderLifeEventClient",
    "resolve_relative_date",
]
