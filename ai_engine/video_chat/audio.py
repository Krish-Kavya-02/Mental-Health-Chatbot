"""Consent-bound Groq STT and local audio output. No runtime media files."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import io
import json
import re
import threading
import wave
import numpy as np
from .config import VideoConfig


@dataclass
class Endpoint:
    speech_started: bool = False
    ended: bool = False
    interrupt: bool = False
    pcm: bytes = b''
    endpoint_delay_ms: float = 0


class EnergyVAD:
    """Adaptive RMS endpointing, with stricter sustained speech during playback."""
    def __init__(self, config: VideoConfig):
        self.config = config
        self.noise = .0008
        self.reset()

    def reset(self):
        self.frames: list[bytes] = []
        self.prefix = deque(maxlen=20)  # 400 ms preserves soft word beginnings.
        self.speech_ms = self.silence_ms = self.duration_ms = self.barge_ms = self.onset_ms = 0.0
        self.peak_rms = 0.0
        self.active = False
        self.extend = False

    @property
    def buffered_pcm(self):
        return b''.join(self.frames)

    def feed(self, pcm: bytes, *, playback: bool = False) -> Endpoint:
        if not pcm or len(pcm) % 2 or len(pcm) > 6400:
            return Endpoint()
        samples = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768
        rms = float(np.sqrt(np.mean(samples * samples)))
        ms = 1000 * len(samples) / self.config.sample_rate
        # After a spoken reply, room/speaker energy often sits above the old
        # 0.0015 hangover. Compare against this utterance's peak so stopping
        # always endpoints instead of waiting for the 20s cap.
        if playback and not self.active:
            voiced = rms > max(.018, self.noise * 4)
        elif self.active:
            drop = max(self.noise * 2.4, min(self.peak_rms * .06, .018), .0028)
            voiced = rms >= drop
        else:
            voiced = rms > max(.0028, self.noise * 2.4)
        result = Endpoint()
        if not self.active:
            self.prefix.append(pcm)
            self.onset_ms = self.onset_ms + ms if voiced else 0
            if not voiced:
                self.noise = min(.02, .95 * self.noise + .05 * rms)
            # Debounce clicks, but don't discard quiet/short words such as yes.
            if self.onset_ms < (260 if playback else 60):
                return result
            result.interrupt = playback
            result.speech_started = True
            self.active = True
            self.frames = list(self.prefix)
            self.speech_ms = self.onset_ms
            self.peak_rms = rms
            self.duration_ms = sum(len(frame) for frame in self.frames) * 500 / self.config.sample_rate
        else:
            self.frames.append(pcm)
            self.duration_ms += ms
            self.peak_rms = max(self.peak_rms, rms)
            if voiced:
                self.speech_ms += ms
                self.silence_ms = 0
            else:
                self.silence_ms += ms
                self.noise = min(.02, .9 * self.noise + .1 * rms)
        if self.silence_ms >= self.config.silence_ms or self.duration_ms >= self.config.max_utterance_s * 1000:
            result.ended = True
            result.endpoint_delay_ms = self.silence_ms
            if self.speech_ms >= self.config.min_speech_ms:
                result.pcm = self.buffered_pcm
            self.reset()
        return result


@dataclass(frozen=True)
class ASRResult:
    text: str
    confidence: float | None
    language: str = ''
    backend: str = 'groq-whisper'


class SpeechUnavailable(RuntimeError):
    """Safe, actionable errors; never include provider bodies or credentials."""
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class ConsentSpeechRouter:
    """Groq-only transcription, with consent checked at upload and delivery.

    There is deliberately no local model, fallback, partial upload or retry.
    Keys are resolved anew each turn so Settings changes need no model restart.
    """
    def __init__(self, config: VideoConfig, *, groq_factory=None):
        self.config = config
        self.groq_factory = groq_factory
        self._http = None
        self._http_lock = threading.Lock()

    def _open_groq(self, request, *, allowed, timeout):
        import httpx
        import urllib.error
        # One STT worker uses a persistent connection instead of rebuilding
        # DNS/TLS on every utterance. No environment proxy, redirect or retry.
        with self._http_lock:
            if self._http is None:
                self._http = httpx.Client(trust_env=False, follow_redirects=False,
                    limits=httpx.Limits(max_connections=1, max_keepalive_connections=1, keepalive_expiry=90))
        if not allowed():
            raise SpeechUnavailable('GROQ_CONSENT_REQUIRED', 'Groq voice consent was revoked')
        try:
            response = self._http.request(request.method, request.full_url,
                headers=dict(request.header_items()), content=request.data, timeout=timeout)
        except httpx.HTTPError:
            raise urllib.error.URLError('Groq network request failed') from None
        if response.status_code >= 300:
            code = response.status_code
            response.close()
            raise urllib.error.HTTPError(request.full_url, code, 'Groq request rejected', {}, None)
        return response

    def close(self):
        if self._http is not None:
            self._http.close()
            self._http = None

    @property
    def configured(self):
        from ai_engine.chat.stt import groq_configured
        return groq_configured()

    def transcribe(self, pcm: bytes, *, allow_groq=lambda: False) -> ASRResult:
        def require_consent():
            if not allow_groq():
                raise SpeechUnavailable('GROQ_CONSENT_REQUIRED', 'Voice is paused. Enable Microphone in More → Privacy & consent and apply your choices, or use text.')
        require_consent()
        if not pcm or len(pcm) % 2 or len(pcm) > self.config.max_utterance_s * self.config.sample_rate * 2 + 6400:
            raise SpeechUnavailable('AUDIO_FRAME', 'The captured audio was empty or invalid. Try speaking again, or use text.')
        if _voiced_level(pcm) < 0.005:
            raise SpeechUnavailable('NO_SPEECH', "I didn't catch clear words. Please try speaking again, or type a check-in.")
        from ai_engine.chat.stt import GroqWhisperAdapter
        factory = self.groq_factory or GroqWhisperAdapter
        options = dict(model=self.config.groq_model, timeout=self.config.groq_timeout, response_format='verbose_json', language=self.config.language)
        if self.groq_factory is None:
            options['opener'] = lambda request, **kwargs: self._open_groq(request, allowed=allow_groq, **kwargs)
        groq = factory(**options)
        opener = groq.opener
        def consent_checked(request, **kwargs):
            require_consent()
            return opener(request, **kwargs)
        groq.opener = consent_checked
        audio = io.BytesIO()
        with wave.open(audio, 'wb') as wav:
            wav.setparams((1, 2, self.config.sample_rate, 0, 'NONE', 'not compressed'))
            wav.writeframes(prepare_speech_pcm(pcm))
        result = groq.transcribe(audio.getvalue(), filename='video-checkin.wav', media_type='audio/wav')
        require_consent()  # Discard in-flight results after revoke/disconnect/end.
        if not result.available:
            raise SpeechUnavailable(result.error_code or 'STT_UNAVAILABLE', result.error or 'Groq transcription is unavailable. Try again, or use text.')
        return ASRResult(result.text, result.confidence, result.language)


def _voiced_level(pcm: bytes) -> float:
    """Peak 200 ms RMS so trailing pause does not hide real words."""
    samples = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768
    if samples.size == 0:
        return 0.0
    window = min(3200, samples.size)
    if samples.size <= window:
        return float(np.sqrt(np.mean(samples * samples)))
    best = 0.0
    for index in range(0, samples.size - window + 1, 320):
        chunk = samples[index:index + window]
        best = max(best, float(np.sqrt(np.mean(chunk * chunk))))
    return best


def prepare_speech_pcm(pcm: bytes) -> bytes:
    """Gentle in-memory lift for quiet speech. No denoise, trim, or 8× distortion."""
    samples = np.frombuffer(pcm, dtype='<i2').astype(np.float32)
    peak = float(np.max(np.abs(samples))) if samples.size else 0
    rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0
    if peak < 80 or rms < 40 or rms >= 1200:
        return pcm
    gain = min(4.0, 1400 / rms, 28000 / peak)
    if gain <= 1.05:
        return pcm
    return np.clip(np.rint(samples * gain), -32768, 32767).astype('<i2').tobytes()


class LocalPiper:
    def __init__(self, config: VideoConfig):
        self.config = config
        self.voice = None
        self.lock = threading.Lock()

    def _load(self):
        if self.voice is not None:
            return
        path = self.config.piper_path
        if not path.is_file():
            raise RuntimeError('Local voice model is missing.')
        import onnxruntime as ort
        from piper import PiperVoice
        from piper.config import PiperConfig
        data = json.loads(path.with_suffix(path.suffix + '.json').read_text(encoding='utf-8'))
        if data.get('phoneme_type', 'espeak') != 'espeak':
            raise RuntimeError('Only fully local eSpeak Piper voices are enabled.')
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.voice = PiperVoice(ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider']), PiperConfig.from_dict(data), use_tashkeel=False)

    def prepare(self):
        with self.lock:
            self._load()

    def synthesize(self, text: str, rate: float = 1.0) -> bytes:
        with self.lock:
            self._load()
            from piper.config import SynthesisConfig
            output = io.BytesIO()
            with wave.open(output, 'wb') as wav:
                self.voice.synthesize_wav(spoken_text(text), wav, syn_config=SynthesisConfig(length_scale=1 / rate))
            return output.getvalue()


def spoken_text(text: str) -> str:
    text = re.sub(r'\[([^\]]+)\]\([^)]*\)', r'\1', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'(?m)^\s*(?:[-*#>]+|\d+[.)])\s*', '', text)
    text = re.sub(r'[`*_~]', '', text)
    text = re.sub(r'[\U0001F000-\U0001FAFF\u2600-\u27BF]', '', text)
    return re.sub(r'\s+', ' ', text).strip()
