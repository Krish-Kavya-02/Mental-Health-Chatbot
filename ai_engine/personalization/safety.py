"""Crisis / self-harm detection and a fixed safety response.

Crisis turns MUST bypass personalization and experimentation.
This module is conservative: false positives are preferred over misses.
"""

from __future__ import annotations

import re
from typing import List, Pattern

# First-person / intent-oriented patterns. Kept here (not in the RAG prompt)
# so safety behavior does not depend on the LLM.
_CRISIS_PATTERNS: List[Pattern[str]] = [
    re.compile(r"\b(kill|killing|hurt|hurting|harm|harming|cut|cutting)\s+my\s*self\b", re.I),
    re.compile(r"\bself[-\s]?harm(?:ing)?\b", re.I),
    re.compile(r"\bsuicid(?:e|al|ing)\b", re.I),
    re.compile(r"\b(take|taking|end|ending)\s+(my\s+own\s+life|my\s+life|it\s+all)\b", re.I),
    re.compile(r"\b(want|wanna|going|gonna|plan(?:ning)?)\s+to\s+(die|kill myself|end it)\b", re.I),
    re.compile(r"\bdon'?t\s+want\s+to\s+(be\s+alive|live)\b", re.I),
    re.compile(r"\bi\s+wish\s+i\s+(were|was)\s+dead\b", re.I),
    re.compile(r"\bbetter\s+off\s+dead\b", re.I),
    re.compile(r"\bno\s+reason\s+to\s+live\b", re.I),
    re.compile(r"\b(can'?t|cannot)\s+go\s+on\b", re.I),
    re.compile(r"\boverdose\b", re.I),
    re.compile(r"\b(hang|hanging)\s+my\s*self\b", re.I),
]

SAFETY_REPLY = (
    "I'm really glad you told me. What you're describing sounds painfully heavy, "
    "and you don't have to carry it alone.\n\n"
    "If you are in immediate danger or thinking about ending your life, please "
    "reach out for help right now:\n"
    "- United States: call or text **988** (Suicide & Crisis Lifeline)\n"
    "- If you can, tell someone nearby or go to the nearest emergency department\n"
    "- International resources: https://www.iasp.info/suicidalthoughts/\n\n"
    "MindMate is a supportive chatbot, not a crisis service or a replacement "
    "for professional care. I can stay here and listen, but real-time human "
    "help is the safest next step.\n\n"
    "If you'd like to keep talking after you've reached out, I'm still with you."
)

SAFETY_WHY = (
    "This turn used MindMate's safety response instead of personalized "
    "experimentation. When a message may involve crisis or self-harm, "
    "MindMate skips strategy selection so the reply stays consistent and "
    "points to human help."
)


def is_crisis_message(text: str) -> bool:
    blob = (text or "").strip()
    if not blob:
        return False
    return any(pattern.search(blob) for pattern in _CRISIS_PATTERNS)
