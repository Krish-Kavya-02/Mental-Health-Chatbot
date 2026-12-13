"""Privacy-conscious fusion of text, history, feelings, and visual summaries."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence, Tuple

from .vision import VisualCueResult


@dataclass(frozen=True)
class FusedVideoContext:
    """The derived context passed to a responder; it contains no raw media."""

    transcript: str
    history: Tuple[Tuple[str, str], ...] = ()
    visual_cues: Mapping[str, float] = field(default_factory=dict)
    visual_uncertainty: Mapping[str, float] = field(default_factory=dict)
    user_feelings: str = ""
    question: str = ""
    safety_text: str = ""

    def as_prompt(self) -> str:
        return self.question


class ContextBuilder(Protocol):
    """Structural interface for context fusion implementations."""

    def fuse(self, transcript: str, **kwargs: Any) -> FusedVideoContext: ...


class ContextFusion:
    """Build a compact prompt while clearly labeling uncertain visual signals."""

    def fuse(
        self,
        transcript: str,
        *,
        history: Sequence[Tuple[str, str]] = (),
        visual: VisualCueResult | None = None,
        user_feelings: str = "",
    ) -> FusedVideoContext:
        text = str(transcript or "").strip()
        feelings = str(user_feelings or "").strip()
        cues = dict(visual.cues) if visual else {}
        uncertainty = dict(visual.uncertainty) if visual else {}
        visual_line = "No visual signal available; visual processing is non-diagnostic."
        if cues:
            visual_line = (
                "Approximate visual cues (uncertain/non-diagnostic): "
                + ", ".join(f"{key}={value:.2f}" for key, value in cues.items())
            )
        parts = [f"User transcript: {text or '[no transcript]'}"]
        if feelings:
            parts.append(f"User-described feelings: {feelings}")
        if history:
            recent = history[-6:]
            history_lines = "\n".join(f"User: {user}\nMindMate: {reply}" for user, reply in recent)
            parts.append(f"Recent conversation history:\n{history_lines}")
        parts.append(visual_line)
        parts.append("Do not infer diagnosis, identity, or intent from visual cues; ask the user when clarification is needed.")
        question = "\n".join(parts)
        safety_text = "\n".join(part for part in (text, feelings) if part).strip()
        return FusedVideoContext(
            transcript=text,
            history=tuple((str(user), str(reply)) for user, reply in history),
            visual_cues=cues,
            visual_uncertainty=uncertainty,
            user_feelings=feelings,
            question=question,
            safety_text=safety_text,
        )
