"""Top-level compatibility import for the deterministic fake provider."""

from .providers.fake import FakeLLMProvider, FakeProvider

__all__ = ["FakeLLMProvider", "FakeProvider"]
