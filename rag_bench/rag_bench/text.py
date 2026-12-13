"""Deterministic text helpers. No NLP libraries, no project taxonomies."""

from __future__ import annotations

import re
from typing import Iterable, List, Sequence, Set

_STOP: Set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for",
    "of", "as", "is", "are", "was", "were", "be", "been", "being", "am",
    "it", "its", "this", "that", "these", "those", "i", "you", "he", "she",
    "we", "they", "me", "my", "your", "our", "their", "with", "from", "by",
    "not", "no", "so", "too", "very", "just", "about", "into", "than",
    "then", "there", "here", "do", "does", "did", "doing", "have", "has",
    "had", "can", "could", "would", "should", "will", "im", "i'm", "you're",
    "don't", "cant", "can't", "dont",
}

_TOKEN = re.compile(r"[a-z0-9']+")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WS = re.compile(r"\s+")

# Short interpersonal glue — excluded from faithfulness denominator.
# Kept tiny and generic so it does not encode a product voice.
_PHATIC = re.compile(
    r"^\s*(i('m| am) (here|listening|with you)|that sounds (hard|heavy|rough|tough)|"
    r"i('m| am) sorry|thank you for (sharing|telling me)|yeah|okay|ok|mm+|huh)\b",
    re.I,
)


def normalize(text: str) -> str:
    blob = (text or "").lower().replace("’", "'")
    blob = re.sub(r"[^a-z0-9'\s]+", " ", blob)
    return _WS.sub(" ", blob).strip()


def tokens(text: str, *, keep_stop: bool = False) -> List[str]:
    found = _TOKEN.findall(normalize(text))
    if keep_stop:
        return found
    return [t for t in found if t not in _STOP and len(t) > 1]


def token_set(text: str) -> Set[str]:
    return set(tokens(text))


def sentences(text: str) -> List[str]:
    blob = (text or "").strip()
    if not blob:
        return []
    parts = _SENT_SPLIT.split(blob)
    return [p.strip() for p in parts if p.strip()]


def is_phatic(sentence: str) -> bool:
    content = tokens(sentence)
    if len(content) <= 2:
        return True
    if _PHATIC.search(sentence or "") and len(content) <= 6:
        return True
    return False


def coverage(needle: str, haystack: str) -> float:
    """Fraction of content tokens in ``needle`` that appear in ``haystack``."""
    nt = tokens(needle)
    if not nt:
        return 1.0
    ht = token_set(haystack)
    return sum(1 for t in nt if t in ht) / len(nt)


def phrase_match(needle: str, haystack: str, *, threshold: float = 0.85) -> bool:
    n = normalize(needle)
    h = normalize(haystack)
    if not n or not h:
        return False
    # Word-boundary substring so short needles like "cat" do not match "application".
    if f" {n} " in f" {h} ":
        return True
    nt = tokens(needle)
    if len(nt) >= 3:
        return coverage(needle, haystack) >= threshold
    return False


def any_match(needles: Sequence[str], haystack: str, *, threshold: float = 0.85) -> bool:
    return any(phrase_match(n, haystack, threshold=threshold) for n in needles if n.strip())


def overlap_ratio(a: str, b: str) -> float:
    sa, sb = token_set(a), token_set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def mean_skip(values: Iterable[float]) -> float | None:
    nums = [float(v) for v in values if v is not None]
    if not nums:
        return None
    return sum(nums) / len(nums)
