"""Uncertain visible-cue estimates, not diagnoses or safety inputs."""
from __future__ import annotations
from dataclasses import dataclass, field
import io
import threading
import time
import numpy as np
from .config import VideoConfig

DISCLAIMER = ('These are rough estimates from visible facial cues. They can be wrong, vary across people, and are never a diagnosis. Your words and how you say you feel always matter more. Frames stay in memory and are never saved.')


def unclear(reason='Not enough signal'):
    return {'mood': 'Unclear', 'confidence': 0, 'values': dict.fromkeys(('Happiness', 'Attention', 'Stress', 'Engagement'), 0), 'reason': reason}


def map_blendshapes(shapes: dict[str, float], *, face_present=True, quality=.75, facing=1.0, speaking=False):
    if not face_present or quality < .6 or not shapes:
        return unclear()
    def mean(*keys):
        return float(np.clip(np.mean([shapes.get(key, 0) for key in keys]), 0, 1))
    happiness = mean('mouthSmileLeft', 'mouthSmileRight')
    stress = .65 * mean('browDownLeft', 'browDownRight') + .35 * mean('mouthPressLeft', 'mouthPressRight')
    attention = float(np.clip(facing, 0, 1))
    engagement = min(1.0, .35 + .45 * attention + (.12 if speaking else 0))
    mood = 'Happy' if happiness > .5 else 'Tense' if stress > .5 else 'Calm' if stress < .25 and attention > .65 else 'Neutral'
    return {'mood': mood, 'confidence': round(quality, 2), 'values': {name: round(value, 3) for name, value in zip(('Happiness', 'Attention', 'Stress', 'Engagement'), (happiness, attention, stress, engagement))}, 'reason': 'Estimated visible cues, not a diagnosis'}


@dataclass
class CueSmoother:
    previous: dict = field(default_factory=unclear)
    at: float = 0

    def update(self, signal: dict, now: float | None = None):
        now = time.monotonic() if now is None else now
        if signal['confidence'] < .6 or self.previous['confidence'] < .6:
            result = signal
        else:
            alpha = 1 - np.exp(-max(0, now - self.at) / 2.5)
            result = {**signal, 'values': {name: round(float(alpha * value + (1-alpha) * self.previous['values'][name]), 3) for name, value in signal['values'].items()}}
        self.previous, self.at = result, now
        return result


class LocalFaceAnalyzer:
    def __init__(self, config: VideoConfig):
        self.config = config
        self.model = None
        self.lock = threading.Lock()

    def analyze(self, jpeg: bytes, *, speaking=False):
        if not self.lock.acquire(blocking=False):
            return None  # Shed vision before consuming voice resources.
        try:
            if len(jpeg) > 120_000:
                return unclear('Frame too large')
            from PIL import Image
            with Image.open(io.BytesIO(jpeg)) as image:
                if image.width > 640 or image.height > 640 or image.width * image.height > 410_000:
                    return unclear('Frame dimensions too large')
                rgb = np.asarray(image.convert('RGB'))
            if float(rgb.mean()) < 28 or float(rgb.std()) < 8:
                return unclear('Not enough light or detail')
            import mediapipe as mp
            if self.model is None:
                if not self.config.face_path.is_file():
                    return unclear('Local face model unavailable')
                from mediapipe.tasks import python
                from mediapipe.tasks.python import vision
                options = vision.FaceLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(self.config.face_path)), num_faces=1, output_face_blendshapes=True, min_face_detection_confidence=.6, min_face_presence_confidence=.6)
                self.model = vision.FaceLandmarker.create_from_options(options)
            result = self.model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not result.face_landmarks or not result.face_blendshapes:
                return unclear()
            points = result.face_landmarks[0]
            mid = (points[33].x + points[263].x) / 2
            span = max(.01, abs(points[33].x - points[263].x))
            facing = float(np.clip(1 - abs(points[1].x - mid) / span * 1.6, 0, 1))
            quality = .75 if facing > .5 else .45
            shapes = {item.category_name: float(item.score) for item in result.face_blendshapes[0]}
            return map_blendshapes(shapes, quality=quality, facing=facing, speaking=speaking)
        except Exception:
            return unclear('Visual analysis unavailable; voice is unaffected')
        finally:
            self.lock.release()
