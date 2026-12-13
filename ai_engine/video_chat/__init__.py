"""Local, privacy-first building blocks for MindMate video chat.

The package intentionally imports no media, speech, or ML framework at module
import time.  Optional integrations are loaded only when an adapter is used;
their unavailable fallbacks keep the rest of MindMate importable.
"""

from .context import ContextBuilder, ContextFusion, FusedVideoContext
from .sampling import AsyncFrameSampler, FrameSample, FrameSource
from .service import RAGCallable, SafetyGate, TwinCallable, VideoChatResponse, VideoChatService
from .speech import (
    MiniLMSentimentAdapter,
    Pyttsx3TTSAdapter,
    SentimentAnalyzer,
    SentimentResult,
    SpeechResult,
    SpeechSynthesizer,
    Transcriber,
    TranscriptionResult,
    WhisperTranscriptionAdapter,
)
from .types import ConsentState, SessionState
from .vision import FaceLandmarkExtractor, VisualCueExtractor, VisualCueResult

__all__ = [
    "AsyncFrameSampler",
    "ConsentState",
    "ContextBuilder",
    "ContextFusion",
    "FaceLandmarkExtractor",
    "FrameSample",
    "FrameSource",
    "FusedVideoContext",
    "MiniLMSentimentAdapter",
    "Pyttsx3TTSAdapter",
    "RAGCallable",
    "SafetyGate",
    "SessionState",
    "SentimentAnalyzer",
    "SentimentResult",
    "SpeechResult",
    "SpeechSynthesizer",
    "Transcriber",
    "TranscriptionResult",
    "TwinCallable",
    "VideoChatResponse",
    "VideoChatService",
    "VisualCueResult",
    "VisualCueExtractor",
    "WhisperTranscriptionAdapter",
]
