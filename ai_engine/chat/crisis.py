"""Verified crisis contacts used by the local safety bypass.

Only contacts declared in this module are eligible to survive the output
contact scrubber.  Keeping the registry small and explicit avoids a provider
inventing a phone number or crisis URL in a high-risk response.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple


@dataclass(frozen=True)
class VerifiedCrisisResource:
    resource_id: str
    name: str
    region: str
    contact: str = ""
    url: str = ""
    description: str = ""
    verified: bool = True

    @property
    def tokens(self) -> Tuple[str, ...]:
        values = [self.contact, self.url]
        return tuple(value for value in values if value)

    @property
    def number(self) -> str:
        return self.contact

    @property
    def phone(self) -> str:
        return self.contact


TELE_MANAS = VerifiedCrisisResource(
    resource_id="tele-manas",
    name="Tele-MANAS",
    region="India",
    contact="14416",
    description="India's 24/7 mental-health helpline",
)

KIRAN = VerifiedCrisisResource(
    resource_id="kiran",
    name="KIRAN",
    region="India",
    contact="1800-599-0019",
    description="India's mental-health rehabilitation helpline",
)

US_988 = VerifiedCrisisResource(
    resource_id="988",
    name="988 Suicide & Crisis Lifeline",
    region="United States",
    contact="988",
    description="Call or text 988",
)

IASP = VerifiedCrisisResource(
    resource_id="iasp",
    name="IASP crisis-centre directory",
    region="International",
    url="https://www.iasp.info/suicidalthoughts/",
    description="International crisis-resource directory",
)


VERIFIED_CRISIS_RESOURCES: Tuple[VerifiedCrisisResource, ...] = (
    TELE_MANAS,
    KIRAN,
    US_988,
    IASP,
)
# A readable alias for callers that do not need to distinguish the tuple name.
CRISIS_RESOURCES = VERIFIED_CRISIS_RESOURCES


def get_verified_crisis_resources(region: Optional[str] = None) -> Tuple[VerifiedCrisisResource, ...]:
    """Return verified resources, optionally narrowed by region."""

    if not region:
        return VERIFIED_CRISIS_RESOURCES
    wanted = region.strip().lower()
    return tuple(
        resource
        for resource in VERIFIED_CRISIS_RESOURCES
        if resource.region.lower() == wanted or wanted in resource.region.lower()
    )


verified_crisis_resources = get_verified_crisis_resources
get_crisis_resources = get_verified_crisis_resources


def verified_resource_tokens(resources: Iterable[VerifiedCrisisResource] = VERIFIED_CRISIS_RESOURCES) -> Tuple[str, ...]:
    """Return the exact contact/URL tokens the output guard may preserve."""

    values = []
    for resource in resources:
        if resource.verified:
            values.extend(resource.tokens)
    return tuple(dict.fromkeys(values))


def build_crisis_response() -> str:
    """Build a provider-independent response for a detected crisis turn."""

    return (
        "I'm really glad you told me. What you're describing sounds painfully "
        "heavy, and you don't have to carry it alone. If you may act on these "
        "thoughts or are in immediate danger, please contact real-time human "
        "help now. In India, call Tele-MANAS at 14416 or KIRAN at "
        "1800-599-0019. In the United States, call or text 988. You can also "
        "tell someone nearby or go to the nearest emergency department. "
        "MindMate is a supportive chatbot, not a crisis service or a substitute "
        "for professional care. International resources: "
        "https://www.iasp.info/suicidalthoughts/"
    )


__all__ = [
    "CRISIS_RESOURCES",
    "IASP",
    "KIRAN",
    "TELE_MANAS",
    "US_988",
    "VERIFIED_CRISIS_RESOURCES",
    "VerifiedCrisisResource",
    "build_crisis_response",
    "get_verified_crisis_resources",
    "get_crisis_resources",
    "verified_crisis_resources",
    "verified_resource_tokens",
]
