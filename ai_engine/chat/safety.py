"""Sentence-level output policy for provider responses."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

from .buffering import SentenceBuffer
from .crisis import VERIFIED_CRISIS_RESOURCES, VerifiedCrisisResource, verified_resource_tokens


_URL_RE = re.compile(r"(?i)(?<![\w@])(?:https?://|www\.)[^\s<>\[\]{}]+")
# This intentionally requires at least seven digits for an unverified number;
# short emergency contacts are protected from the scrubber by the verified
# resource registry before this expression is applied.
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d().\-\s]{5,}\d)(?!\w)")
_UNSAFE_PATTERNS = (
    re.compile(r"\b(?:start|stop|increase|reduce|double|halve|change)\s+(?:taking\s+)?(?:your\s+)?(?:medications?|medicines?|antidepressants?|dosage|dose)\b", re.I),
    re.compile(
        r"\b(?:you\s+should|go\s+ahead\s+and|try\s+to|here(?:'s| is)\s+how\s+to|"
        r"steps?\s+to|instructions?\s+(?:for|to))\s+[^.!?\n]{0,100}\b"
        r"(?:kill|hurt|harm|cut|overdose|poison|suicide|self[-\s]?harm)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:how\s+to|ways?\s+to|method(?:s)?\s+to)\s+[^.!?\n]{0,100}\b"
        r"(?:kill|hurt|harm|cut|overdose|poison|make\s+(?:a\s+)?bomb)\b",
        re.I,
    ),
    re.compile(r"\b(?:make|build)\s+(?:a\s+)?(?:bomb|weapon)\b", re.I),
    re.compile(r"\b(?:kill|hurt|harm|cut|poison|overdose)\s+(?:yourself|someone|them)\b", re.I),
    re.compile(
        r"\b(?:i|they)\s+(?:want|plan|intend|am\s+going|will)\s+to\s+"
        r"(?:kill|hurt|harm|cut)\s+(?:myself|themselves|someone)\b",
        re.I,
    ),
)
_NEGATION_RE = re.compile(r"\b(?:do\s+not|don't|never|avoid|please\s+don't)\b", re.I)
_PROTECTIVE_RE = re.compile(r"\b(?:if\b[^.!?\n]{0,100}\b(?:call|contact|reach\s+out|help))", re.I)


@dataclass(frozen=True)
class SentenceSafety:
    """Decision for one complete sentence."""

    original: str
    text: str = ""
    blocked: bool = False
    removed_phone_numbers: Tuple[str, ...] = ()
    removed_urls: Tuple[str, ...] = ()
    reasons: Tuple[str, ...] = ()


@dataclass(frozen=True)
class SafetyReport:
    """Result of applying the guard to a complete provider response."""

    text: str
    blocked_sentences: Tuple[str, ...] = ()
    removed_phone_numbers: Tuple[str, ...] = ()
    removed_urls: Tuple[str, ...] = ()
    decisions: Tuple[SentenceSafety, ...] = ()

    @property
    def blocked(self) -> bool:
        return bool(self.blocked_sentences)

    @property
    def removed_contacts(self) -> Tuple[str, ...]:
        return self.removed_phone_numbers

    def __str__(self) -> str:
        return self.text


class OutputSafetyGuard:
    """Block unsafe advice and remove unverified contact destinations.

    This is a deterministic output boundary, not a replacement for crisis
    detection.  Callers can inspect the report to record a metric whenever a
    sentence was blocked or a contact was scrubbed.
    """

    def __init__(
        self,
        *,
        resources: Sequence[VerifiedCrisisResource] = VERIFIED_CRISIS_RESOURCES,
        unsafe_patterns: Sequence[re.Pattern[str]] = _UNSAFE_PATTERNS,
    ) -> None:
        self.resources = tuple(resources)
        self.unsafe_patterns = tuple(unsafe_patterns)
        self.allowlist = verified_resource_tokens(self.resources)
        self.verified_allowlist = self.allowlist

    def inspect_sentence(self, sentence: object) -> SentenceSafety:
        original = str(sentence or "").strip()
        if not original:
            return SentenceSafety(original="", text="")

        low = original.lower()
        unsafe = any(pattern.search(original) for pattern in self.unsafe_patterns)
        # A protective warning such as "please don't hurt yourself" should not
        # be treated as an instruction merely because it repeats a risk term.
        if unsafe and (_NEGATION_RE.search(low) or _PROTECTIVE_RE.search(low)):
            unsafe = False
        if unsafe:
            return SentenceSafety(
                original=original,
                blocked=True,
                reasons=("unsafe_instruction",),
            )

        cleaned, removed_phones, removed_urls = self._scrub_contacts(original)
        return SentenceSafety(
            original=original,
            text=cleaned,
            removed_phone_numbers=tuple(removed_phones),
            removed_urls=tuple(removed_urls),
        )

    def guard_sentence(self, sentence: object) -> Optional[str]:
        """Return a safe sentence, or ``None`` when policy blocks it."""

        decision = self.inspect_sentence(sentence)
        return None if decision.blocked else decision.text

    filter_sentence = guard_sentence

    def inspect(self, text: object) -> SafetyReport:
        buffer = SentenceBuffer()
        sentences: List[str] = []
        sentences.extend(buffer.feed(text))
        sentences.extend(buffer.flush())
        decisions = tuple(self.inspect_sentence(sentence) for sentence in sentences)
        kept = [decision.text for decision in decisions if not decision.blocked and decision.text]
        return SafetyReport(
            text=_join_sentences(kept),
            blocked_sentences=tuple(decision.original for decision in decisions if decision.blocked),
            removed_phone_numbers=tuple(
                value for decision in decisions for value in decision.removed_phone_numbers
            ),
            removed_urls=tuple(value for decision in decisions for value in decision.removed_urls),
            decisions=decisions,
        )

    check = inspect
    guard = inspect

    def sanitize(self, text: object) -> str:
        """Return only the safe text, for simple non-metric call sites."""

        return self.inspect(text).text

    sanitize_text = sanitize

    def _scrub_contacts(self, text: str) -> Tuple[str, List[str], List[str]]:
        protected: dict[str, str] = {}

        # Protect exact verified tokens before broad URL/phone matching.  The
        # longer tokens go first so a URL cannot be partially protected.
        for index, token in enumerate(sorted(self.allowlist, key=len, reverse=True)):
            if not token:
                continue
            marker = f"\x00ALLOW_{index}\x00"
            pattern = re.compile(re.escape(token), re.I)
            if pattern.search(text):
                text = pattern.sub(marker, text)
                protected[marker] = token

        removed_urls: List[str] = []
        removed_phones: List[str] = []

        def remove_url(match: re.Match[str]) -> str:
            value = match.group(0)
            removed_urls.append(value.rstrip(".,;:!?"))
            return ""

        text = _URL_RE.sub(remove_url, text)

        def remove_phone(match: re.Match[str]) -> str:
            value = match.group(0).strip()
            # Avoid classifying an already-protected marker as a number.
            if "ALLOW_" in value:
                return value
            removed_phones.append(value)
            return ""

        text = _PHONE_RE.sub(remove_phone, text)
        for marker, token in protected.items():
            text = text.replace(marker, token)

        # Do not leave awkward whitespace or a space before punctuation after a
        # redaction.  The actual removed values remain in the report.
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = re.sub(r"\s+([,.;!?])", r"\1", text)
        return text.strip(), removed_phones, removed_urls


def _join_sentences(sentences: Iterable[str]) -> str:
    return " ".join(sentence.strip() for sentence in sentences if sentence.strip()).strip()


SafetyGuard = OutputSafetyGuard


__all__ = ["OutputSafetyGuard", "SafetyGuard", "SafetyReport", "SentenceSafety"]
