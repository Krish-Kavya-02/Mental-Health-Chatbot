"""Reuse the local governor; add conservative Hindi/Hinglish intent coverage."""
import re
from ai_engine.personalization.safety import is_crisis_message

_MULTILINGUAL = tuple(re.compile(pattern,re.I) for pattern in (
    r'(?:आत्महत्या|खुदकुशी|ख़ुदकुशी|खुद\s*को\s*(?:मार|नुकसान)|अपनी\s*जान\s*(?:ले|दे))',
    r'(?:मरना\s*चाहत|जीना\s*नहीं\s*चाहत|जिंदा\s*नहीं\s*रहना)',
    r'\b(?:khud\s*ko|khudko|apne\s*aap\s*ko)\s+(?:maar|mar|nuksan|nuksaan)',
    r'\b(?:marna\s+chaht|jeena\s+nahi|jeena\s+nahin|zinda\s+nahi|apni\s+jaan\s+(?:le|de))',
))


def is_crisis_transcript(text: str) -> bool:
    return is_crisis_message(text) or any(pattern.search(text or '') for pattern in _MULTILINGUAL)
