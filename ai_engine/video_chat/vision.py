"""Optional OpenCV/MediaPipe face landmarks with deliberately non-diagnostic cues."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Protocol, Tuple


@dataclass(frozen=True)
class VisualCueResult:
    """Uncertain, momentary visual signals; never an emotion diagnosis."""

    face_detected: bool
    cues: Dict[str, float] = field(default_factory=dict)
    uncertainty: Dict[str, float] = field(default_factory=dict)
    landmark_count: int = 0
    available: bool = False
    error: str = ""
    disclaimer: str = (
        "Visual cues are approximate, non-diagnostic signals and must not be "
        "treated as a conclusion about emotion, health, or intent."
    )


class VisualCueExtractor(Protocol):
    """Structural interface for a component that derives visual cues."""

    def extract(self, frame: Any) -> VisualCueResult: ...


class FaceLandmarkExtractor:
    """Extract transient MediaPipe face landmarks when local packages exist.

    ``cv2`` and ``mediapipe`` are imported lazily. Frames are used only during
    ``extract`` and are not retained. Missing packages, malformed frames, and
    absent faces produce an uncertain result rather than raising at import time.
    """

    def __init__(self, *, min_detection_confidence: float = 0.5, max_num_faces: int = 1) -> None:
        self.min_detection_confidence = float(min_detection_confidence)
        self.max_num_faces = int(max_num_faces)
        self._mesh: Any = None
        self._available: Optional[bool] = None
        self._error = ""

    def _ensure_mesh(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            import mediapipe as mp  # type: ignore

            self._mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=self.max_num_faces,
                refine_landmarks=True,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_detection_confidence,
            )
            self._available = True
        except Exception as exc:  # pragma: no cover - depends on environment
            self._available = False
            self._error = f"MediaPipe unavailable: {exc}"
        return bool(self._available)

    def extract(self, frame: Any) -> VisualCueResult:
        """Return approximate normalized cues from one BGR/RGB image."""
        if not self._ensure_mesh():
            return VisualCueResult(False, available=False, error=self._error)
        try:
            image = frame
            try:
                import cv2  # type: ignore

                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            except Exception:
                # MediaPipe can still process an RGB-like array when OpenCV is
                # absent; callers are responsible for supplying the right order.
                pass
            result = self._mesh.process(image)
            faces = getattr(result, "multi_face_landmarks", None) or []
            if not faces:
                return VisualCueResult(False, available=True, error="no face detected")
            points = faces[0].landmark
            xy = [(float(point.x), float(point.y)) for point in points]
            cues = self._cues(xy)
            uncertainty = {name: 0.55 for name in cues}
            return VisualCueResult(True, cues, uncertainty, len(xy), True)
        except Exception as exc:  # pragma: no cover - depends on frame backend
            return VisualCueResult(False, available=True, error=f"landmark extraction failed: {exc}")

    @staticmethod
    def _cues(points: Tuple[Tuple[float, float], ...] | list[Tuple[float, float]]) -> Dict[str, float]:
        """Compute bounded geometry proxies, not facial emotion labels."""
        def distance(a: int, b: int) -> float:
            return math.hypot(points[a][0] - points[b][0], points[a][1] - points[b][1])

        def ratio(num: float, den: float) -> float:
            return max(0.0, min(1.0, num / max(den, 1e-6)))

        required = (13, 14, 61, 291, 33, 133, 159, 145, 362, 263, 386, 374, 105, 334)
        if len(points) <= max(required):
            return {}
        mouth_open = ratio(distance(13, 14), distance(61, 291))
        left_eye = ratio(distance(159, 145), distance(33, 133))
        right_eye = ratio(distance(386, 374), distance(362, 263))
        mouth_corner_balance = abs(points[61][1] - points[291][1])
        brow_height = ratio(abs(points[105][1] - points[334][1]), distance(33, 263))
        return {
            "mouth_open_proxy": round(mouth_open, 6),
            "eye_openness_proxy": round((left_eye + right_eye) / 2.0, 6),
            "mouth_balance_proxy": round(max(0.0, min(1.0, mouth_corner_balance * 5.0)), 6),
            "brow_height_proxy": round(brow_height, 6),
        }

    def close(self) -> None:
        if self._mesh is not None:
            close = getattr(self._mesh, "close", None)
            if callable(close):
                close()
        self._mesh = None
