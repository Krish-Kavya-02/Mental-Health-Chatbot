"""Optional streamlit-webrtc bridge for MindMate's consent-gated video chat.

The bridge deliberately keeps media in transient processor memory only.  It
returns frames to the browser and exposes at most one audio chunk for an
explicit transcription request; no media is written to disk or session state.
"""

from __future__ import annotations

import time
from threading import Lock
from typing import Any, Optional, Tuple

try:  # pragma: no cover - availability depends on the host installation
    from streamlit_webrtc import AudioProcessorBase, VideoProcessorBase, WebRtcMode, webrtc_streamer

    STREAMLIT_WEBRTC_AVAILABLE = True
except Exception:  # pragma: no cover - the normal fallback when optional deps are absent
    AudioProcessorBase = object  # type: ignore[assignment,misc]
    VideoProcessorBase = object  # type: ignore[assignment,misc]
    WebRtcMode = None  # type: ignore[assignment,misc]
    webrtc_streamer = None  # type: ignore[assignment]
    STREAMLIT_WEBRTC_AVAILABLE = False


if STREAMLIT_WEBRTC_AVAILABLE:

    class _VideoProcessor(VideoProcessorBase):  # type: ignore[misc,valid-type]
        def __init__(self, service: Any, rate_hz: float = 2.0) -> None:
            self.service = service
            self.rate_hz = max(0.1, float(rate_hz))
            self._next_due = 0.0
            self._latest_visual: Any = None
            self._lock = Lock()

        def recv(self, frame: Any) -> Any:
            try:
                # The browser may deliver 30+ FPS. Face processing is sampled
                # asynchronously at a bounded rate so it never becomes the
                # bottleneck for audio or chat. The ndarray exists only for
                # this callback; the service keeps derived cues, never frames.
                now = time.monotonic()
                if now >= self._next_due:
                    self._next_due = now + (1.0 / self.rate_hz)
                    visual = self.service.process_frame(frame.to_ndarray(format="bgr24"))
                    with self._lock:
                        self._latest_visual = visual
            except Exception:
                pass
            return frame

        def take_latest_visual(self) -> Any:
            with self._lock:
                return self._latest_visual


    class _AudioProcessor(AudioProcessorBase):  # type: ignore[misc,valid-type]
        def __init__(self, capture: bool) -> None:
            self.capture = bool(capture)
            self._latest: Optional[Tuple[Any, int]] = None
            self._lock = Lock()

        def recv(self, frame: Any) -> Any:
            if self.capture:
                try:
                    # Keep one bounded, replaceable chunk for an explicit
                    # caption refresh. It is cleared immediately when read.
                    audio = frame.to_ndarray()
                    rate = int(getattr(frame, "sample_rate", 16000) or 16000)
                    with self._lock:
                        self._latest = (audio, rate)
                except Exception:
                    pass
            return frame

        def take_latest(self) -> Optional[Tuple[Any, int]]:
            with self._lock:
                value, self._latest = self._latest, None
                return value


else:

    class _VideoProcessor:  # pragma: no cover - placeholder for type checkers
        pass

    class _AudioProcessor:  # pragma: no cover - placeholder for type checkers
        pass


def render_media_stream(
    service: Any,
    *,
    camera_enabled: bool,
    muted: bool,
    transcription_enabled: bool,
    frame_rate_hz: float = 2.0,
    key: str,
) -> Any:
    """Render the optional browser media stream and return its context."""
    if not STREAMLIT_WEBRTC_AVAILABLE or webrtc_streamer is None:
        return None
    return webrtc_streamer(
        key=key,
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=lambda: _VideoProcessor(service, frame_rate_hz),
        audio_processor_factory=lambda: _AudioProcessor(transcription_enabled),
        media_stream_constraints={"video": bool(camera_enabled), "audio": not bool(muted)},
        async_processing=True,
    )


def latest_visual(context: Any) -> Any:
    """Read derived visual cues from the processor without retaining frames."""
    processor = getattr(context, "video_processor", None) if context is not None else None
    take = getattr(processor, "take_latest_visual", None)
    return take() if callable(take) else None


def transcribe_latest_audio(context: Any, service: Any) -> Any:
    """Transcribe and immediately release one pending audio chunk, if any."""
    processor = getattr(context, "audio_processor", None) if context is not None else None
    take = getattr(processor, "take_latest", None)
    sample = take() if callable(take) else None
    if not sample:
        return None
    audio, sample_rate = sample
    try:
        return service.transcribe(audio, sample_rate=sample_rate)
    finally:
        del audio


__all__ = [
    "STREAMLIT_WEBRTC_AVAILABLE",
    "latest_visual",
    "render_media_stream",
    "transcribe_latest_audio",
]
