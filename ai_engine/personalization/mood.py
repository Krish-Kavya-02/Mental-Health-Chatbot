"""Lightweight lexicon-based mood estimate.

This is a heuristic signal for the bandit and the mood graph, not a clinical
assessment. Scores are in [-1.0, 1.0] where negative is more distressed.

Crisis / self-harm language is pinned to a strongly negative score so the
graph cannot read as "steady" when someone writes about suicide.
"""

from __future__ import annotations

import re
from typing import List, Sequence

from .safety import is_crisis_message

# Pinned score for crisis / self-harm turns (shown as "Very heavy" on the graph).
CRISIS_MOOD = -0.95
HEAVY_THRESHOLD = -0.7

# Word lists are intentionally small and transparent so tests can pin behavior.
NEGATIVE_UNIGRAMS = {
    "sad", "sadness", "unhappy", "miserable", "depressed", "depression",
    "anxious", "anxiety", "panic", "panicking", "scared", "afraid", "fear",
    "worried", "worry", "overwhelmed", "hopeless", "worthless", "empty",
    "numb", "alone", "lonely", "loneliness", "tired", "exhausted", "drained",
    "angry", "furious", "frustrated", "irritable", "stuck", "lost",
    "crying", "cry", "tears", "hurt", "pain", "painful", "awful", "terrible",
    "horrible", "worse", "worst", "hate", "hating", "fail", "failing",
    "failure", "broken", "helpless", "pointless", "useless", "shame",
    "ashamed", "guilty", "guilt", "stressed", "stress", "burnt", "burned",
    "insomnia", "sleepless", "dread", "doom",
    "down", "upset", "nervous", "tense", "unwell", "restless",
    "uneasy", "gloomy", "bleak", "struggling", "struggle",
    "overthinking", "overwhelmed", "low",
    # Self-harm / despair — must never look like a neutral (0.0) point.
    "suicide", "suicidal", "suicidality",
    "die", "dying", "unbearable", "despair", "devastated",
    "heartbroken", "unlovable", "lifeless", "ending",
}

# Extra weight so a single crisis-adjacent word is not averaged away.
STRONG_NEGATIVE_UNIGRAMS = {
    "suicide", "suicidal", "suicidality", "hopeless", "worthless",
    "unbearable", "despair", "die", "dying",
}

DISTRESS_PHRASES = {
    "want to die": -1.5,
    "wanna die": -1.5,
    "kill myself": -1.6,
    "killing myself": -1.6,
    "end my life": -1.6,
    "end it all": -1.5,
    "better off dead": -1.6,
    "no reason to live": -1.5,
    "don't want to live": -1.5,
    "dont want to live": -1.5,
    "can't go on": -1.3,
    "cannot go on": -1.3,
    "hurt myself": -1.4,
    "harm myself": -1.4,
    "cut myself": -1.4,
    "self harm": -1.4,
    "self-harm": -1.4,
    "hate myself": -1.1,
    "can't do this anymore": -1.0,
    "cannot do this anymore": -1.0,
    "nothing matters": -0.9,
    "give up": -0.8,
}

POSITIVE_UNIGRAMS = {
    "better", "good", "great", "okay", "ok", "fine", "calm", "calmer",
    "hope", "hopeful", "relieved", "relief", "grateful", "thankful",
    "thanks", "thank", "happy", "happier", "lighter", "supported",
    "understood", "helpful", "helps", "helping", "improving", "improved",
    "progress", "peace", "peaceful", "safe", "easier", "manageable",
    "alright", "yes", "yeah", "yep", "love", "loved", "glad", "brighter",
}

NEGATIONS = {
    "not", "no", "never", "dont", "don't", "doesnt", "doesn't",
    "didnt", "didn't", "cant", "can't", "cannot", "wont", "won't",
    "hardly", "barely", "without",
}

INTENSIFIERS = {
    "very", "really", "so", "extremely", "completely", "totally",
    "incredibly", "super", "deeply", "utterly",
}

DIMINISHERS = {
    "slightly", "somewhat", "kinda", "kind", "bit", "little", "maybe",
}

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


def is_heavy_mood(score: float) -> bool:
    return float(score) <= HEAVY_THRESHOLD


def _phrase_evidence(blob: str) -> tuple:
    raw = 0.0
    hits = 0
    # "dying to <verb>" is eagerness, not distress.
    haystack = re.sub(r"\bdying to\b", " ", blob)
    for phrase, polarity in DISTRESS_PHRASES.items():
        if phrase in haystack:
            raw += polarity
            hits += 1
    return raw, hits


def estimate_mood(text: str) -> float:
    """Return a heuristic mood score in [-1.0, 1.0].

    Unknown / empty text returns 0.0 (neutral / no signal).
    Crisis / self-harm language returns CRISIS_MOOD so the graph cannot
    flatten a suicide-related message into "steady".
    """
    blob = str(text or "").strip()
    if not blob:
        return 0.0
    if is_crisis_message(blob):
        return CRISIS_MOOD

    lowered = blob.lower()
    # "dying to <verb>" is eagerness, not distress — drop it before unigrams.
    lexical = re.sub(r"\bdying to\b", " ", lowered)
    tokens = tokenize(lexical)
    if not tokens:
        return 0.0

    raw, hits = _phrase_evidence(lowered)
    pending_neg = False
    intensity = 1.0

    for token in tokens:
        if token in NEGATIONS:
            pending_neg = True
            continue
        if token in INTENSIFIERS:
            intensity = min(2.0, intensity * 1.5)
            continue
        if token in DIMINISHERS:
            intensity *= 0.5
            continue

        polarity = 0.0
        weight = 1.0
        if token in POSITIVE_UNIGRAMS:
            polarity = 1.0
        elif token in NEGATIVE_UNIGRAMS:
            polarity = -1.0
            if token in STRONG_NEGATIVE_UNIGRAMS:
                weight = 1.6

        if polarity != 0.0:
            if pending_neg:
                polarity *= -1.0
            raw += polarity * intensity * weight
            hits += 1

        pending_neg = False
        intensity = 1.0

    if hits == 0:
        return 0.0

    # Average evidence, then squash into [-1, 1].
    mean = raw / hits
    # Mild extra pull when many matching words agree.
    scale = min(1.0, 0.55 + 0.15 * hits)
    score = max(-1.0, min(1.0, mean * scale))
    return round(float(score), 4)


def mood_delta(before: float, after: float) -> float:
    return round(float(after) - float(before), 4)


def mean_or_zero(values: Sequence[float]) -> float:
    vals = [float(v) for v in values]
    if not vals:
        return 0.0
    return sum(vals) / len(vals)
