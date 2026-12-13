"""Orchestration boundary for local video-chat turns.

The service coordinates already-existing safety, Twin, and RAG callables while
keeping media adapters replaceable. It only retains derived text/metadata in a
turn result; callers must choose separately if they want to persist a result.
Safety detection is deterministic and runs before Twin/RAG generation so a
crisis turn cannot be personalized or routed through an experimental strategy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Protocol, Sequence, Tuple

from .context import ContextFusion, FusedVideoContext
from .speech import MiniLMSentimentAdapter, Pyttsx3TTSAdapter, SentimentResult, TranscriptionResult
from .types import ConsentState, SessionState
from .vision import VisualCueResult

try:
    from ai_engine.personalization.safety import SAFETY_REPLY, is_crisis_message
except Exception:  # pragma: no cover - allows isolated package copying
    SAFETY_REPLY = (
        "Please contact local emergency services or a crisis service if you are in immediate danger."
    )

    def is_crisis_message(text: str) -> bool:
        return False


@dataclass(frozen=True)
class VideoChatResponse:
    """Derived output for one turn; raw frame/audio data is intentionally absent."""

    text: str
    crisis_gated: bool
    context: FusedVideoContext
    transcription: TranscriptionResult
    sentiment: SentimentResult
    visual: VisualCueResult
    twin: Any = None
    rag_metadata: Mapping[str, Any] = field(default_factory=dict)
    speech_available: bool = False

    def as_dict(self) -> Dict[str, Any]:
        twin_payload = self.twin
        if hasattr(self.twin, "as_dict"):
            twin_payload = self.twin.as_dict()
        elif hasattr(self.twin, "to_meta"):
            twin_payload = self.twin.to_meta()
        return {
            "text": self.text,
            "crisis_gated": self.crisis_gated,
            "context": {
                "transcript": self.context.transcript,
                "history": list(self.context.history),
                "visual_cues": dict(self.context.visual_cues),
                "visual_uncertainty": dict(self.context.visual_uncertainty),
                "user_feelings": self.context.user_feelings,
            },
            "transcription": self.transcription.__dict__,
            "sentiment": self.sentiment.__dict__,
            "visual": self.visual.__dict__,
            "twin": twin_payload,
            "rag_metadata": dict(self.rag_metadata),
            "speech_available": self.speech_available,
        }


SafetyFn = Callable[[str], str]
TwinFn = Callable[..., Any]
RAGFn = Callable[..., Any]


class SafetyGate(Protocol):
    """Structural interface for a crisis-safe response provider."""

    def __call__(self, text: str) -> str: ...


class TwinCallable(Protocol):
    """Structural interface for an existing Twin turn callable."""

    def __call__(self, text: str, **kwargs: Any) -> Any: ...


class RAGCallable(Protocol):
    """Structural interface for an existing RAG response callable."""

    def __call__(self, question: str, history: Sequence[Tuple[str, str]], **kwargs: Any) -> Any: ...


class VideoChatService:
    """Consent-gated local orchestration for a video-chat conversation."""

    def __init__(
        self,
        *,
        session: Optional[SessionState] = None,
        consent: Optional[ConsentState] = None,
        fusion: Optional[ContextFusion] = None,
        transcription: Any = None,
        sentiment: Optional[MiniLMSentimentAdapter] = None,
        tts: Optional[Pyttsx3TTSAdapter] = None,
        safety_fn: Optional[SafetyFn] = None,
        twin_fn: Optional[TwinFn] = None,
        twin_complete_fn: Optional[Callable[[Any], None]] = None,
        rag_fn: Optional[RAGFn] = None,
    ) -> None:
        self.session = session or SessionState(consent=consent or ConsentState())
        if consent is not None:
            self.session.consent = consent
        self.fusion = fusion or ContextFusion()
        self.transcription = transcription
        self.sentiment = sentiment or MiniLMSentimentAdapter()
        self.tts = tts or Pyttsx3TTSAdapter()
        self.safety_fn = safety_fn or (lambda _text: SAFETY_REPLY)
        self.twin_fn = twin_fn
        self.twin_complete_fn = twin_complete_fn
        self.rag_fn = rag_fn
        self.vision: Any = None

    def start(self) -> None:
        """Start processing only after explicit consent was granted."""
        self.session.start()

    def stop(self) -> None:
        self.session.stop()

    def process_frame(self, frame: Any) -> VisualCueResult:
        """Process one transient frame and discard the frame reference."""
        self.session.record_frame()
        # Imported lazily so a service can be used with a fake extractor in tests.
        from .vision import FaceLandmarkExtractor

        result = getattr(self, "vision", None)
        if result is None:
            result = self.vision = FaceLandmarkExtractor()
        return result.extract(frame)

    def transcribe(self, audio: Any, *, sample_rate: int = 16000) -> TranscriptionResult:
        """Transcribe a transient audio payload and never store it."""
        self.session.record_audio_chunk()
        if self.transcription is None:
            return TranscriptionResult(error="no transcription adapter configured")
        return self.transcription.transcribe(audio, sample_rate=sample_rate)

    def respond(
        self,
        transcript: str,
        *,
        history: Sequence[Tuple[str, str]] = (),
        visual: Optional[VisualCueResult] = None,
        user_feelings: str = "",
        speak: bool = False,
    ) -> VideoChatResponse:
        """Fuse a turn and generate a safety-gated response through injected hooks."""
        self.session.consent.require_processing()
        context = self.fusion.fuse(
            transcript,
            history=history,
            visual=visual,
            user_feelings=user_feelings,
        )
        visual_result = visual or VisualCueResult(False, error="no visual result supplied")
        crisis = bool(is_crisis_message(context.safety_text))
        # A crisis turn must not enter the optional sentiment/personalization
        # path either. Keep a neutral derived value for the response schema.
        sentiment = (
            SentimentResult(available=False, backend="safety-override")
            if crisis
            else self.sentiment.analyze(context.safety_text)
        )
        twin_result = None
        rag_metadata: Dict[str, Any] = {}
        if crisis:
            text = self.safety_fn(context.safety_text)
        else:
            if self.twin_fn is not None:
                twin_result = self._call_twin(context)
            # AdaptiveInterventionEngine exposes ``strategy`` while other
            # callers may expose the Twin backend's ``preferred_strategy``.
            # Support both without coupling this service to either type.
            strategy = getattr(twin_result, "instruction", None)
            if not strategy:
                strategy = getattr(twin_result, "preferred_strategy", None)
            if strategy is None:
                strategy = getattr(twin_result, "strategy", None)
            text, rag_metadata = self._call_rag(context, context.history, strategy)
            if (
                twin_result is not None
                and self.twin_complete_fn is not None
                and str(text).strip()
                and not str(text).lstrip().lower().startswith("sorry, something went wrong")
            ):
                try:
                    self.twin_complete_fn(twin_result)
                except Exception:
                    # Personalization persistence must never break a reply.
                    pass
        speech_available = False
        if speak:
            speech = self.tts.speak(text)
            speech_available = speech.available
        return VideoChatResponse(
            text=str(text),
            crisis_gated=crisis,
            context=context,
            transcription=TranscriptionResult(text=context.transcript, available=bool(context.transcript), backend="provided"),
            sentiment=sentiment,
            visual=visual_result,
            twin=twin_result,
            rag_metadata=rag_metadata,
            speech_available=speech_available,
        )

    def _call_twin(self, context: FusedVideoContext) -> Any:
        # Feed the Twin the user's words plus an explicitly reported feeling,
        # but never uncertain visual geometry. The safety gate has already
        # checked this same derived text before this method is reached.
        twin_text = context.safety_text or context.transcript
        try:
            return self.twin_fn(twin_text, retrieval_hint=None)  # type: ignore[misc]
        except TypeError:
            return self.twin_fn(twin_text)  # type: ignore[misc]

    def _call_rag(
        self,
        context: FusedVideoContext,
        history: Sequence[Tuple[str, str]],
        strategy: Optional[str],
    ) -> Tuple[str, Dict[str, Any]]:
        if self.rag_fn is None:
            return "I’m here with you. What feels most important to talk through right now?", {}
        try:
            result = self.rag_fn(
                context.as_prompt(),
                history,
                strategy_instruction=strategy,
                retrieval_bundle=None,
            )
        except TypeError:
            try:
                result = self.rag_fn(context.as_prompt(), history, strategy_instruction=strategy)
            except TypeError:
                result = self.rag_fn(context.as_prompt(), history)
        if isinstance(result, Mapping):
            text = result.get(
                "reply",
                result.get("response", result.get("answer", result.get("text", ""))),
            )
            metadata = {
                str(key): value
                for key, value in result.items()
                if key not in {"reply", "response", "answer", "text"}
            }
            return str(text), metadata
        return str(result), {}


__all__ = ["VideoChatResponse", "VideoChatService"]
