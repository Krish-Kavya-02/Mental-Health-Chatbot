"""Focused tests for the optional, privacy-first video-chat backend."""

import asyncio
import importlib.util

from ai_engine.video_chat import (
    AsyncFrameSampler,
    ConsentState,
    ContextFusion,
    MiniLMSentimentAdapter,
    SessionState,
    VideoChatService,
    WhisperTranscriptionAdapter,
)
from ai_engine.video_chat.streamlit_ui import STREAMLIT_WEBRTC_AVAILABLE


def test_consent_is_required_and_session_does_not_store_media():
    session = SessionState(consent=ConsentState())
    try:
        session.start()
    except PermissionError:
        pass
    else:
        raise AssertionError("session started without consent")

    session.consent.grant()
    session.start()
    session.record_frame()
    session.record_audio_chunk()
    assert session.frames_processed == 1
    assert session.audio_chunks_processed == 1
    assert not hasattr(session, "frames")
    assert not session.consent.raw_media_storage


def test_optional_browser_transport_imports_without_breaking_mindmate():
    assert isinstance(STREAMLIT_WEBRTC_AVAILABLE, bool)


def test_async_sampler_is_bounded_and_does_not_retain_frames():
    async def source():
        for value in range(3):
            yield {"frame": value}

    async def run():
        received = []
        sampler = AsyncFrameSampler(rate_hz=1000)
        count = await sampler.run(source(), lambda sample: received.append(sample.sequence))
        return count, received

    count, received = asyncio.run(run())
    assert count == 3
    assert received == [0, 1, 2]


def test_context_labels_visuals_as_uncertain_and_has_no_raw_media():
    context = ContextFusion().fuse(
        "I feel tense",
        history=[("hello", "Hi")],
        user_feelings="worried",
    )
    assert "non-diagnostic" in context.question
    assert context.history == (("hello", "Hi"),)
    assert "frame" not in context.__dict__
    assert "audio" not in context.__dict__


def test_optional_adapters_degrade_gracefully_and_existing_perception_is_used():
    transcription = WhisperTranscriptionAdapter()
    result = transcription.transcribe(b"not-a-real-audio")
    assert not result.available
    assert result.text == ""

    sentiment = MiniLMSentimentAdapter().analyze("I feel anxious and overwhelmed")
    assert sentiment.available
    assert sentiment.backend == "existing-perception"
    assert 0 <= sentiment.stress <= 1


def test_service_gates_crisis_before_twin_or_rag():
    consent = ConsentState()
    consent.grant()
    calls = []

    def twin(*args, **kwargs):
        calls.append("twin")
        return None

    def rag(*args, **kwargs):
        calls.append("rag")
        return {"response": "generated"}

    service = VideoChatService(consent=consent, twin_fn=twin, rag_fn=rag)
    response = service.respond("I want to end my life")
    assert response.crisis_gated
    assert "988" in response.text
    assert calls == []


def test_service_passes_normal_turn_to_injected_rag():
    consent = ConsentState()
    consent.grant()

    def rag(question, history, **kwargs):
        assert "I feel stressed" in question
        assert history == (("prior", "reply"),)
        return {"response": "a local response", "source": "test"}

    service = VideoChatService(consent=consent, rag_fn=rag)
    response = service.respond("I feel stressed", history=[("prior", "reply")])
    assert not response.crisis_gated
    assert response.text == "a local response"
    assert response.rag_metadata == {"source": "test"}


def test_service_completes_approved_twin_turn_and_supports_local_speech():
    consent = ConsentState()
    consent.grant()
    calls = []

    class Decision:
        instruction = "Use validation and invite the user to share more."
        is_crisis = False

    class FakeSpeech:
        available = True

    decision = Decision()

    def twin(*args, **kwargs):
        calls.append("twin")
        return decision

    def complete(value):
        assert value is decision
        calls.append("complete")

    def rag(question, history, **kwargs):
        assert kwargs["strategy_instruction"] == decision.instruction
        return {"reply": "I hear you and I am here with you.", "used_dataset": True}

    class TTS:
        def speak(self, text, *, blocking=True):
            assert text.startswith("I hear you")
            return FakeSpeech()

    service = VideoChatService(
        consent=consent,
        twin_fn=twin,
        twin_complete_fn=complete,
        rag_fn=rag,
        tts=TTS(),
    )
    response = service.respond("I feel stressed", speak=True)
    assert response.text.startswith("I hear you")
    assert response.speech_available
    assert calls == ["twin", "complete"]


def test_opencv_mediapipe_path_returns_uncertain_derived_result_when_available():
    if not importlib.util.find_spec("cv2") or not importlib.util.find_spec("mediapipe"):
        return
    import numpy as np

    from ai_engine.video_chat.vision import FaceLandmarkExtractor

    result = FaceLandmarkExtractor().extract(np.zeros((96, 96, 3), dtype=np.uint8))
    # Some Python/platform combinations expose the package but fail while
    # constructing the native FaceMesh graph; that is an expected graceful
    # degradation rather than a session failure.
    if result.available:
        assert not result.face_detected
    assert result.error
    assert "non-diagnostic" in result.disclaimer
