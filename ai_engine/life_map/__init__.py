"""Consent-gated Life Map support for MindMate.

The package deliberately keeps life memories separate from the chat prompt and
the existing Twin database tables.  It exposes small, testable boundaries for
extraction, persistence, statistical discovery, and UI integration.
"""

from .extractor import (
    LifeEventExtractor,
    OpenAICompatibleLifeEventClient,
    ProviderLifeEventClient,
    resolve_relative_date,
)
from .models import LifeEvent, PatternResult
from .service import LifeMapService
from .store import LifeMapStore

__all__ = [
    "LifeEvent",
    "LifeEventExtractor",
    "LifeMapService",
    "LifeMapStore",
    "OpenAICompatibleLifeEventClient",
    "ProviderLifeEventClient",
    "PatternResult",
    "resolve_relative_date",
]
