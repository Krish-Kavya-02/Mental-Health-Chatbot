"""Response strategies used by the Adaptive Intervention Engine.

These are conversational styles, not clinical treatments. The engine
tracks which style is associated with estimated mood change for a user.
"""

from __future__ import annotations

from typing import Dict, List, Mapping

STRATEGY_IDS: List[str] = [
    "validation",
    "reframing",
    "grounding",
    "psychoeducation",
]

STRATEGIES: Dict[str, Dict[str, str]] = {
    "validation": {
        "id": "validation",
        "label": "Validation",
        "short": "Reflecting and normalizing what you feel",
        "why": (
            "MindMate chose a validating style: acknowledge what you shared, "
            "treat the feeling as understandable, and stay with it rather than "
            "trying to fix it right away."
        ),
        "instruction": (
            "Use VALIDATION as your primary strategy. "
            "Talk like a person sitting with them, not a therapist writing notes. "
            "First react to what they said so they feel met. Then reflect their "
            "experience in your own words as understandable and human. "
            "Do not rush to fix, reframe, teach, or problem-solve. "
            "Stay present with the emotion, then invite them to say more."
        ),
    },
    "reframing": {
        "id": "reframing",
        "label": "Reframing",
        "short": "Gently offering another way to look at the situation",
        "why": (
            "MindMate chose a gentle reframing style: keep your experience "
            "central, then offer one alternative perspective you can take or leave."
        ),
        "instruction": (
            "Use GENTLE REFRAMING as your primary strategy. "
            "Interact first — show you heard them — then offer one modest "
            "alternative perspective. Stay respectful — never argue, minimize, "
            "or tell them they are wrong. Frame it as an invitation "
            "('another way to look at this might be...') rather than a correction."
        ),
    },
    "grounding": {
        "id": "grounding",
        "label": "Grounding",
        "short": "Helping you come back to the present moment",
        "why": (
            "MindMate chose a grounding style: slow things down and suggest a "
            "simple present-moment or body-based anchor if that feels okay."
        ),
        "instruction": (
            "Use GROUNDING as your primary strategy. "
            "First meet them where they are, then offer one simple, optional "
            "present-moment practice (slow exhale, feel feet on the floor, "
            "name 3 things you can see). Keep it brief and non-demanding. "
            "Do not dump a long list of techniques. Invite, don't instruct."
        ),
    },
    "psychoeducation": {
        "id": "psychoeducation",
        "label": "Psychoeducation",
        "short": "Sharing a little context about what you might be feeling",
        "why": (
            "MindMate chose a psychoeducation style: name the emotion in plain "
            "language and share a short, non-diagnostic bit of context that "
            "might make the experience feel more understandable."
        ),
        "instruction": (
            "Use PSYCHOEDUCATION as your primary strategy. "
            "React like a person first. Then share one short, everyday-language "
            "bit of context about stress, emotions, or coping — not a lecture. "
            "Do not diagnose or cite scary statistics. "
            "Make it clear this is general information, not a clinical conclusion, "
            "and check whether it resonates."
        ),
    },
}

DEFAULT_STRATEGY = "validation"


def is_valid_strategy(strategy_id: str) -> bool:
    return strategy_id in STRATEGIES


def get_strategy(strategy_id: str) -> Mapping[str, str]:
    if strategy_id not in STRATEGIES:
        raise KeyError(f"Unknown strategy: {strategy_id}")
    return STRATEGIES[strategy_id]


def instruction_for(strategy_id: str) -> str:
    return str(get_strategy(strategy_id)["instruction"])


def label_for(strategy_id: str) -> str:
    if strategy_id not in STRATEGIES:
        return strategy_id.replace("_", " ").title()
    return STRATEGIES[strategy_id]["label"]


def why_for(strategy_id: str) -> str:
    if strategy_id not in STRATEGIES:
        return "MindMate used its default supportive style."
    return STRATEGIES[strategy_id]["why"]
