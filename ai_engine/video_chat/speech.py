"""Lazy local speech adapters with explicit unavailable fallbacks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, Sequence


@dataclass(frozen=True)
class TranscriptionResult:
    text: str = ""
    language: Optional[str] = None
    segments: Sequence[Mapping[str, Any]] = field(default_factory=tuple)
    available: bool = False
    backend: str = "unavailable"
    error: str = ""


@dataclass(frozen=True)
class SpeechResult:
    spoken: bool
    available: bool
    backend: str = "noop"
    error: str = ""


class Transcriber(Protocol):
    """Structural interface for local speech-to-text adapters."""

    def transcribe(self, audio: Any, *, sample_rate: int = 16000) -> TranscriptionResult: ...


class SentimentAnalyzer(Protocol):
    """Structural interface for a text valence/arousal/stress adapter."""

    def analyze(self, text: str) -> "SentimentResult": ...


class SpeechSynthesizer(Protocol):
    """Structural interface for local text-to-speech adapters."""

    def speak(self, text: str, *, blocking: bool = True) -> SpeechResult: ...


class WhisperTranscriptionAdapter:
    """Use a locally available ``faster-whisper`` or ``whisper`` model.

Model loading is lazy and refuses a remote model reference by default,
    preventing an accidental network download. Audio is passed directly to the
    model and is not retained by this adapter.
    """

    def __init__(self, model_path: str = "", *, backend: str = "auto", local_only: bool = True) -> None:
        self.model_path = str(model_path)
        self.backend_preference = backend
        self.local_only = local_only
        self._model: Any = None
        self._backend = "unavailable"
        self._error = ""
        self._attempted = False

    @property
    def available(self) -> bool:
        self._load()
        return self._model is not None

    def _load(self) -> None:
        if self._attempted:
            return
        self._attempted = True
        if self.local_only and self.model_path and not Path(self.model_path).exists():
            self._error = "model_path does not point to an on-device model directory"
            return
        if self.local_only and not self.model_path:
            self._error = "an on-device Whisper model_path is required"
            return
        preferences = [self.backend_preference] if self.backend_preference != "auto" else ["faster-whisper", "whisper"]
        for name in preferences:
            try:
                if name in {"faster-whisper", "faster_whisper"}:
                    from faster_whisper import WhisperModel  # type: ignore

                    self._model = WhisperModel(self.model_path, device="cpu", compute_type="int8")
                    self._backend = "faster-whisper"
                    return
                if name == "whisper":
                    import whisper  # type: ignore

                    self._model = whisper.load_model(self.model_path)
                    self._backend = "whisper"
                    return
            except Exception as exc:  # pragma: no cover - optional packages
                self._error = f"{name} unavailable: {exc}"

    def transcribe(self, audio: Any, *, sample_rate: int = 16000) -> TranscriptionResult:
        self._load()
        if self._model is None:
            return TranscriptionResult(error=self._error or "Whisper is unavailable")
        try:
            if self._backend == "faster-whisper":
                segments, info = self._model.transcribe(audio)
                segment_rows = tuple(
                    {"start": float(item.start), "end": float(item.end), "text": str(item.text)}
                    for item in segments
                )
                return TranscriptionResult(
                    text=" ".join(str(row["text"]).strip() for row in segment_rows).strip(),
                    language=getattr(info, "language", None),
                    segments=segment_rows,
                    available=True,
                    backend=self._backend,
                )
            result = self._model.transcribe(audio, fp16=False)
            return TranscriptionResult(
                text=str(result.get("text", "")).strip(),
                language=result.get("language"),
                segments=tuple(result.get("segments", ()) or ()),
                available=True,
                backend=self._backend,
            )
        except Exception as exc:
            return TranscriptionResult(backend=self._backend, error=f"transcription failed: {exc}")


@dataclass(frozen=True)
class SentimentResult:
    sentiment: str = "neutral"
    valence: float = 0.0
    arousal: float = 0.0
    stress: float = 0.0
    uncertainty: float = 1.0
    emotion: str = "neutral"
    available: bool = False
    backend: str = "unavailable"
    error: str = ""


class MiniLMSentimentAdapter:
    """Optional local MiniLM sentiment adapter with existing perception fallback.

    Without a local transformers checkpoint, the repository's deterministic
    ``DeterministicPerception`` supplies transparent valence/stress estimates.
    That fallback is explicitly heuristic and non-diagnostic.
    """

    def __init__(self, model_path: str = "", *, use_existing_perception: bool = True) -> None:
        self.model_path = str(model_path)
        self.use_existing_perception = use_existing_perception
        self._pipeline: Any = None
        self._perception: Any = None
        self._error = ""
        self._attempted = False

    @property
    def available(self) -> bool:
        self._load()
        return self._pipeline is not None or self._perception is not None

    def _load(self) -> None:
        if self._attempted:
            return
        self._attempted = True
        if self.model_path and Path(self.model_path).exists():
            try:
                from transformers import pipeline  # type: ignore

                self._pipeline = pipeline(
                    "text-classification", model=self.model_path, tokenizer=self.model_path, local_files_only=True
                )
            except Exception as exc:  # pragma: no cover - optional package
                self._error = f"MiniLM unavailable: {exc}"
        if self.use_existing_perception:
            try:
                from ai_engine.personalization.perception import DeterministicPerception

                self._perception = DeterministicPerception()
            except Exception as exc:  # pragma: no cover
                self._error = self._error or f"existing perception unavailable: {exc}"

    def analyze(self, text: str) -> SentimentResult:
        self._load()
        blob = str(text or "").strip()
        if self._pipeline is not None:
            try:
                output = self._pipeline(blob, truncation=True)[0]
                label = str(output.get("label", "neutral")).lower()
                score = float(output.get("score", 0.0))
                valence = score if "pos" in label else -score if "neg" in label else 0.0
                return SentimentResult(label, valence, abs(valence), max(0.0, -valence), 1.0 - score, label, True, "minilm")
            except Exception as exc:  # pragma: no cover
                self._error = f"MiniLM inference failed: {exc}"
        if self._perception is not None:
            observation = self._perception.observe(blob)
            return SentimentResult(
                sentiment="positive" if observation.mood > 0.15 else "negative" if observation.mood < -0.15 else "neutral",
                valence=float(observation.mood),
                arousal=float(observation.stress),
                stress=float(observation.stress),
                uncertainty=float(observation.uncertainty_score),
                emotion=observation.emotion,
                available=True,
                backend="existing-perception",
            )
        return SentimentResult(error=self._error or "no local sentiment backend is available")


class Pyttsx3TTSAdapter:
    """Speak locally with pyttsx3 when installed; otherwise do nothing safely."""

    def __init__(self) -> None:
        self._engine: Any = None
        self._attempted = False
        self._error = ""

    def _load(self) -> None:
        if self._attempted:
            return
        self._attempted = True
        try:
            import pyttsx3  # type: ignore

            self._engine = pyttsx3.init()
        except Exception as exc:  # pragma: no cover - optional package/platform
            self._error = f"pyttsx3 unavailable: {exc}"

    @property
    def available(self) -> bool:
        self._load()
        return self._engine is not None

    def speak(self, text: str, *, blocking: bool = True) -> SpeechResult:
        self._load()
        if self._engine is None:
            return SpeechResult(False, False, error=self._error or "pyttsx3 is unavailable")
        try:
            self._engine.say(str(text))
            if blocking:
                self._engine.runAndWait()
            return SpeechResult(True, True, "pyttsx3")
        except Exception as exc:
            return SpeechResult(False, True, "pyttsx3", f"speech failed: {exc}")

    def close(self) -> None:
        self._engine = None
