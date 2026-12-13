"""Consent-bound dictation adapters.

The adapter sends audio only to the configured Groq transcription endpoint when
the person has enabled voice consent.  Otherwise it tries the repository's
existing local Whisper adapter and reports a calm unavailable state when no
on-device speech weights are configured.  Audio bytes are never written to disk.
"""

from __future__ import annotations

import mimetypes
import math
import os
import re
import secrets
import urllib.request
import urllib.error
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import urlparse


GROQ_TRANSCRIPTION_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
ALLOWED_STT_HOSTS = frozenset({"api.groq.com"})

# Whisper often invents YouTube-style outros on silence/noise. Never send those.
_ASR_OUTRO_RE = re.compile(
    r"(?i)(?:thank(?:s| you)(?:\s+so\s+much)?\s+for\s+(?:watching|listening|viewing)"
    r"|thanks\s+for\s+watching"
    r"|please\s+subscribe|like\s+(?:and\s+)?subscribe"
    r"|don'?t\s+forget\s+to\s+subscribe"
    r"|see\s+you\s+(?:next\s+time|in\s+the\s+next\s+(?:one|video))"
    r"|subtitles?\s+by\b|transcribed\s+by\b"
    r"|\[(?:music|applause|silence|inaudible)\]"
    r"|\bthe\s+end\b)"
)
_THANKS_PHRASE = (
    r"(?:thank(?:s| you)|thanks you)"
    r"(?:\s+(?:so|very)\s+much|\s+again)?"
    r"(?:\s+for\s+(?:watching|listening|viewing(?:\s+this(?:\s+video)?)?|your\s+time))?"
)
_ASR_THANKS_ONLY_RE = re.compile(r"(?is)^[\s.!,]*(?:" + _THANKS_PHRASE + r"[\s.!,]*)+$")
_ASR_THANKS_TAIL_RE = re.compile(r"(?is)(?:(?<=[.!?])\s*|\s+)" + _THANKS_PHRASE + r"[\s.!,]*$")


def asr_hallucination(text: str) -> bool:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return True
    if _ASR_OUTRO_RE.search(cleaned):
        return True
    return bool(_ASR_THANKS_ONLY_RE.match(cleaned))


def strip_asr_thanks(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return ""
    if asr_hallucination(cleaned):
        return ""
    stripped = _ASR_THANKS_TAIL_RE.sub("", cleaned).strip()
    return "" if asr_hallucination(stripped) else stripped


def finalize_transcript(data: dict) -> tuple[str, Optional[float], str]:
    """Keep the complete spoken line; strip only outro/silence segments."""
    full = str(data.get("text") or "").strip()
    language = str(data.get("language") or "")
    segments = data.get("segments") or []
    if not isinstance(segments, list):
        raise ValueError("Invalid segment response")
    spoken: list[str] = []
    scores: list[float] = []
    usable = 0
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        try:
            if float(segment.get("no_speech_prob", 0)) >= .72:
                continue
            if float(segment.get("compression_ratio", 1) or 1) > 2.8:
                continue
            usable += 1
            part = str(segment.get("text") or "").strip()
            if part and not asr_hallucination(part):
                spoken.append(part)
            logprob = float(segment["avg_logprob"])
            if math.isfinite(logprob):
                scores.append(math.exp(min(0.0, logprob)))
        except (TypeError, ValueError, KeyError):
            continue
    joined = strip_asr_thanks(" ".join(spoken))
    text = strip_asr_thanks(full) if not asr_hallucination(full) else joined
    text = text or joined
    if not text or asr_hallucination(text) or (segments and usable == 0):
        return "", None, language
    confidence = sum(scores) / len(scores) if scores else None
    return text, confidence, language


@dataclass(frozen=True)
class STTResult:
    text: str = ""
    available: bool = False
    backend: str = "unavailable"
    error: str = ""
    confidence: Optional[float] = None
    language: str = ""
    error_code: str = ""


@dataclass(frozen=True)
class GroqConnectionResult:
    ok: bool
    message: str


def groq_api_key() -> str:
    """Server-only key resolution, shared by Chat and Video Chat."""
    configured = str(os.getenv("GROQ_API_KEY") or "").strip()
    if configured:
        return configured
    try:
        from ai_engine.llm.storage import CredentialStore
        return str(CredentialStore().get_provider_secret("groq") or "").strip()
    except Exception:
        return ""


def groq_configured() -> bool:
    return bool(groq_api_key())


class _GroqRedirectGuard(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        target = urlparse(newurl)
        if target.scheme != "https" or target.hostname not in ALLOWED_STT_HOSTS or target.port not in {None, 443} or target.username or target.password:
            raise ValueError("Blocked non-Groq transcription redirect")
        return super().redirect_request(request, fp, code, msg, headers, newurl)


def _multipart(fields: dict[str, str], name: str, data: bytes, media_type: str) -> tuple[bytes, str]:
    boundary = "----MindMateVoice" + secrets.token_hex(12)
    chunks: list[bytes] = []
    for key, value in fields.items():
        chunks.extend(
            [
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode(),
                str(value).encode("utf-8"),
                b"\r\n",
            ]
        )
    chunks.extend(
        [
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="file"; filename="{name}"\r\n'.encode(),
            f"Content-Type: {media_type}\r\n\r\n".encode(),
            data,
            b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
    )
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


class GroqWhisperAdapter:
    """Minimal standard-library Groq Whisper client with a host allowlist."""

    backend = "groq-whisper"

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        model: Optional[str] = None,
        endpoint: str = GROQ_TRANSCRIPTION_URL,
        timeout: float = 45.0,
        opener: Any = None,
        response_format: str = "verbose_json",
        language: Optional[str] = None,
    ) -> None:
        self.api_key = str(groq_api_key() if api_key is None else api_key).strip()
        self.model = str(model or os.getenv("GROQ_STT_MODEL") or "whisper-large-v3-turbo")
        self.endpoint = str(endpoint)
        self.timeout = max(1.0, float(timeout))
        self.response_format = response_format
        self.language = language
        if response_format not in {"json", "verbose_json"}:
            raise ValueError("Unsupported Groq transcription format")
        self.opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}), _GroqRedirectGuard()).open
        parsed = urlparse(self.endpoint)
        if parsed.scheme != "https" or parsed.hostname not in ALLOWED_STT_HOSTS or parsed.port not in {None, 443} or parsed.username or parsed.password:
            raise ValueError("Groq STT endpoint is not allowlisted")

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Accept": "application/json", "User-Agent": "MindMate/1.0 (Groq speech-to-text)"}

    def _failure(self, exc: Exception) -> STTResult:
        # Never surface HTTP response bodies, request headers or exception text.
        if isinstance(exc, urllib.error.HTTPError):
            code = exc.code
            exc.close()
            if code == 401:
                error_code, message = "GROQ_AUTH", "Groq rejected the API key. Save a valid Groq API key in Settings → Voice & video, then test the connection. ChatGPT login does not authenticate Groq."
            elif code == 403:
                error_code, message = "GROQ_FORBIDDEN", "Groq denied access. Check your Groq account permissions, region and network, then test the connection in Settings."
            elif code == 429:
                error_code, message = "GROQ_RATE_LIMIT", "Groq's rate limit or quota was reached. Wait before trying again, or check your Groq quota. You can use text meanwhile."
            elif code in {400, 404, 413, 422}:
                error_code, message = "GROQ_REQUEST", "Groq could not accept the audio or configured model. Use whisper-large-v3, try a shorter recording and check the connection in Settings."
            else:
                error_code, message = "GROQ_UNAVAILABLE", "Groq is temporarily unavailable. Try again shortly, or use text. There is no local Video Chat transcription fallback."
        elif isinstance(exc, PermissionError) or getattr(exc, 'code', '') == 'GROQ_CONSENT_REQUIRED':
            error_code, message = "GROQ_CONSENT_REQUIRED", "Groq voice consent was revoked. No transcript was used. Enable microphone and Send speech to Groq consent to resume, or use text."
        elif isinstance(exc, (TimeoutError, urllib.error.URLError, OSError)):
            error_code, message = "GROQ_NETWORK", "Groq could not be reached or timed out. Check your internet connection and retry, or use text."
        else:
            error_code, message = "GROQ_RESPONSE", "Groq returned an unreadable response. Try again, or use text."
        return STTResult(backend=self.backend, error=message, error_code=error_code)

    def check_connection(self) -> GroqConnectionResult:
        """Explicit key/model check only. No microphone access or audio upload."""
        if not self.api_key:
            return GroqConnectionResult(False, "Groq API key is missing. Save it in Settings → Voice & video first.")
        request = urllib.request.Request("https://api.groq.com/openai/v1/models", headers=self._headers(), method="GET")
        try:
            import json
            response = self.opener(request, timeout=self.timeout)
            try:
                data = json.loads(response.read())
            finally:
                response.close()
            models = {item.get('id') for item in data['data'] if isinstance(item, dict)}
            if self.model not in models:
                return GroqConnectionResult(False, "Groq accepted the key, but the configured speech model is unavailable for this account.")
            return GroqConnectionResult(True, f"Groq connection verified; {self.model} is available. No audio was sent. Start a new Video Chat after changing a key.")
        except Exception as exc:
            return GroqConnectionResult(False, self._failure(exc).error)

    def transcribe(self, audio: bytes, *, filename: str = "dictation.webm", media_type: Optional[str] = None) -> STTResult:
        if not self.api_key:
            return STTResult(backend=self.backend, error="Groq API key is missing. Add it in Settings → Voice & video → Groq speech-to-text, then test the connection. You can use text meanwhile.", error_code="GROQ_KEY_MISSING")
        if not audio:
            return STTResult(backend=self.backend, error="No audio was captured. Try speaking again.", error_code="NO_SPEECH")
        fields = {
            "model": self.model,
            "response_format": self.response_format,
            "temperature": "0",
            "prompt": "Casual spoken check-in in English or Hindi. Transcribe only the words that were said.",
        }
        if self.language:
            fields["language"] = self.language
        payload, content_type = _multipart(
            fields,
            filename,
            bytes(audio),
            media_type or mimetypes.guess_type(filename)[0] or "audio/webm",
        )
        request = urllib.request.Request(
            self.endpoint,
            data=payload,
            headers={**self._headers(), "Content-Type": content_type},
            method="POST",
        )
        try:
            response = self.opener(request, timeout=self.timeout)
            try:
                raw = response.read() if hasattr(response, "read") else response
            finally:
                close = getattr(response, "close", None)
                if callable(close):
                    close()
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            import json

            data = raw if isinstance(raw, dict) else json.loads(str(raw))
            if not isinstance(data, dict):
                raise ValueError("Invalid transcription response")
            text, confidence, language = finalize_transcript(data)
            if not text:
                return STTResult(backend=self.backend, error="I didn't catch clear words. Please try speaking again, or type instead.", error_code="NO_SPEECH")
            return STTResult(text=text, available=True, backend=self.backend, confidence=confidence, language=language)
        except Exception as exc:
            return self._failure(exc)


class SharedSTTAdapter:
    """Select Groq only with consent, otherwise use the existing local adapter."""

    def __init__(self, *, local: Any = None, groq: Optional[GroqWhisperAdapter] = None) -> None:
        self.local = local
        self.groq = groq or GroqWhisperAdapter()

    def transcribe(
        self,
        audio: Any,
        *,
        send_to_groq: bool = False,
        filename: str = "dictation.wav",
        sample_rate: int = 16000,
        media_type: Optional[str] = None,
    ) -> STTResult:
        if send_to_groq:
            return self.groq.transcribe(bytes(audio), filename=filename, media_type=media_type)
        if self.local is None:
            return STTResult(error="dictation is unavailable until a local Whisper model is configured")
        try:
            result = self.local.transcribe(audio, sample_rate=sample_rate)
            return STTResult(
                text=str(getattr(result, "text", "") or "").strip(),
                available=bool(getattr(result, "available", False)),
                backend=str(getattr(result, "backend", "local-whisper")),
                error=str(getattr(result, "error", "") or ""),
            )
        except Exception:
            return STTResult(error="local dictation was unavailable")


__all__ = [
    "ALLOWED_STT_HOSTS",
    "GROQ_TRANSCRIPTION_URL",
    "GroqWhisperAdapter",
    "STTResult",
    "SharedSTTAdapter",
]
