"""Groq-only STT, fast Luna cloud replies and local voice/video settings."""
from __future__ import annotations
from dataclasses import dataclass
import os
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / 'models' / 'video-chat'


def loopback_url(value: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme != 'http' or parsed.hostname not in {'127.0.0.1', 'localhost', '::1'} or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('Video model endpoints must be explicit HTTP loopback addresses')
    return value.rstrip('/')


def _flag(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(int(default))).lower() in {'1', 'true', 'yes', 'on'}


@dataclass(frozen=True)
class VideoConfig:
    port: int = 8503
    sample_rate: int = 16000
    silence_ms: int = 450
    min_speech_ms: int = 100
    echo_tail_ms: int = 600
    max_utterance_s: int = 20
    vision_fps: float = 2.0
    low_resource: bool = True
    language: str | None = None
    stt_provider: str = 'groq'
    groq_model: str = 'whisper-large-v3'
    groq_timeout: float = 15.0
    piper_path: Path = MODELS / 'piper' / 'en_US-lessac-medium.onnx'
    face_path: Path = MODELS / 'face_landmarker.task'
    avatar_path: Path = Path(__file__).parent / 'web' / 'avatar' / 'companion.svg'
    ollama_url: str = 'http://127.0.0.1:11434'
    ollama_model: str = 'phi3:3.8b'
    reply_model: str = 'gpt-6-luna'
    reasoning_effort: str = 'none'
    llm_timeout: float = 15.0
    experimental: bool = False
    data_dir: Path = ROOT / 'ai_engine' / 'data' / 'video-chat'

    def __post_init__(self):
        loopback_url(self.ollama_url)
        if self.reply_model != 'gpt-6-luna' or self.reasoning_effort != 'none':
            raise ValueError('Video fast replies require gpt-6-luna with reasoning effort none')
        if self.stt_provider != 'groq':
            raise ValueError('Video transcription uses Groq only; local STT is no longer supported')
        if not 300 <= self.echo_tail_ms <= 2000:
            raise ValueError('Speaker echo-clear delay must be between 300 and 2000 ms')
        if self.sample_rate != 16000:
            raise ValueError('Video audio transport requires mono 16 kHz PCM')
        if 'cloud' in self.ollama_model.lower() or '/' in self.ollama_model or '\\' in self.ollama_model:
            raise ValueError('Video Chat requires a locally installed model, never a cloud proxy model')
        if not 1024 <= self.port <= 65535 or not 0.1 <= self.vision_fps <= 3 or not 300 <= self.silence_ms <= 1500:
            raise ValueError('Invalid video transport or endpointing settings')
        if self.avatar_path.resolve() != ROOT.resolve() and ROOT.resolve() not in self.avatar_path.resolve().parents:
            raise ValueError('Avatar assets must live inside the repository')

    @classmethod
    def from_env(cls):
        try:
            import psutil
            memory = psutil.virtual_memory()
            low = memory.total < 10 * 1024**3 or memory.available < 2 * 1024**3
        except ImportError:
            low = True
        low = _flag('MINDMATE_VIDEO_LOW_RESOURCE', low)
        return cls(
            port=int(os.getenv('MINDMATE_VIDEO_PORT', '8503')),
            low_resource=low,
            language=os.getenv('MINDMATE_VIDEO_LANGUAGE') or None,
            # Ignore the retired provider/local-model env vars, including old
            # persisted local overrides. Chat's STT model is independent.
            stt_provider='groq',
            groq_model=os.getenv('MINDMATE_VIDEO_GROQ_MODEL') or 'whisper-large-v3',
            groq_timeout=min(20.0, max(1.0, float(os.getenv('MINDMATE_VIDEO_GROQ_TIMEOUT', '15')))),
            piper_path=Path(os.getenv('MINDMATE_PIPER_MODEL', str(MODELS / 'piper' / 'en_US-lessac-medium.onnx'))),
            face_path=Path(os.getenv('MINDMATE_FACE_MODEL', str(MODELS / 'face_landmarker.task'))),
            avatar_path=Path(os.getenv('MINDMATE_VIDEO_AVATAR', str(Path(__file__).parent / 'web' / 'avatar' / 'companion.svg'))),
            vision_fps=min(3.0, float(os.getenv('MINDMATE_VIDEO_FRAME_RATE', '1' if low else '2'))),
            silence_ms=int(os.getenv('MINDMATE_VIDEO_SILENCE_MS', '450')),
            echo_tail_ms=int(os.getenv('MINDMATE_VIDEO_ECHO_TAIL_MS', '600')),
            ollama_url=loopback_url(os.getenv('MINDMATE_VIDEO_OLLAMA_URL', 'http://127.0.0.1:11434')),
            ollama_model=os.getenv('MINDMATE_VIDEO_MODEL', 'phi3:3.8b'),
            llm_timeout=min(30.0, max(3.0, float(os.getenv('MINDMATE_VIDEO_LLM_TIMEOUT', '15')))),
            experimental=_flag('MINDMATE_VIDEO_EXPERIMENTAL_PERSONALIZATION'),
        )
