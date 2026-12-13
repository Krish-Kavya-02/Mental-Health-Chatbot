"""Per-call orchestration: bounded media, continuous turns, safety and consent."""
from __future__ import annotations
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from contextlib import aclosing
import secrets
import time
from typing import Any
from .safety_bridge import is_crisis_transcript
from ai_engine.chat.crisis import build_crisis_response, VERIFIED_CRISIS_RESOURCES
from .audio import EnergyVAD, LocalPiper, ConsentSpeechRouter, SpeechUnavailable
from .config import VideoConfig
from .cues import CueSmoother, LocalFaceAnalyzer, unclear
from .dialogue import LocalDialogue, SafeSentences
from .luna import LunaDialogue
from .metrics import StateMachine, TurnMetrics
from .protocol import Consents, Control, pack_audio
from .storage import TwinBridge, VideoStore


class Adapters:
    """Bounded media workers; cloud reply I/O never holds the STT gate."""
    def __init__(self, config: VideoConfig, *, stt=None, tts=None, dialogue=None, vision=None):
        self.stt = stt or ConsentSpeechRouter(config)
        self.tts = tts or LocalPiper(config)
        self.dialogue = dialogue or LunaDialogue(config)
        self.warm_task = None
        self.vision = vision or LocalFaceAnalyzer(config)
        self.cpu = asyncio.Lock()
        self.stt_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='video-stt')
        self.tts_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='video-tts')
        self.vision_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='video-vision')
        self.vision_busy = False

    async def transcribe(self, pcm, *, allow_groq=lambda: False):
        async def exclusive():
            async with self.cpu:
                fn = (lambda: self.stt.transcribe(pcm, allow_groq=allow_groq)) if isinstance(self.stt, ConsentSpeechRouter) else (lambda: self.stt.transcribe(pcm))
                return await asyncio.get_running_loop().run_in_executor(self.stt_pool, fn)
        # Retain the single-worker gate until in-flight transcription exits.
        # Cancelled queued jobs recheck their capture revision before upload.
        task = asyncio.create_task(exclusive())
        task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
        return await asyncio.wait_for(asyncio.shield(task), 25)

    def warm_voice(self):
        if not hasattr(self.tts, 'prepare') or self.warm_task is not None:
            return
        async def warm():
            try:
                await asyncio.get_running_loop().run_in_executor(self.tts_pool, self.tts.prepare)
            except Exception:
                pass  # Normal speech fallback explains a missing local voice.
        self.warm_task = asyncio.create_task(warm())

    async def synthesize(self, text, rate):
        future = asyncio.get_running_loop().run_in_executor(self.tts_pool, self.tts.synthesize, text, rate)
        return await asyncio.wait_for(asyncio.shield(future), 15)

    async def analyze(self, jpeg, speaking=False):
        if self.vision_busy:
            return None
        self.vision_busy = True
        try:
            return await asyncio.get_running_loop().run_in_executor(self.vision_pool, lambda: self.vision.analyze(jpeg, speaking=speaking))
        finally:
            self.vision_busy = False

    async def aclose(self):
        if hasattr(self.dialogue, 'aclose'):
            await self.dialogue.aclose()
        self.close()

    def close(self):
        if hasattr(self.stt, 'close'):
            self.stt.close()
        if self.warm_task is not None:
            self.warm_task.cancel()
        for pool in (self.stt_pool, self.tts_pool, self.vision_pool):
            pool.shutdown(wait=False, cancel_futures=True)
        if hasattr(self.dialogue, 'pool'):
            self.dialogue.pool.shutdown(wait=False, cancel_futures=True)


class RealtimeSession:
    def __init__(self, config: VideoConfig, adapters: Adapters, store: VideoStore, *, twin=None, notes=None):
        self.config, self.adapters, self.store = config, adapters, store
        self.twin = twin or TwinBridge()
        self.notes = notes
        self.id, self.cap = secrets.token_urlsafe(18), secrets.token_urlsafe(32)
        self.created = self.touched = time.monotonic()
        self.started: float | None = None
        self.ended: float | None = None
        self.machine = StateMachine()
        self.consents = Consents()
        self.capture_revision = 0
        self.crisis = False
        self.muted = False
        self.rate = 1.0
        self.voice_mode = 'piper'
        self.next_seq = 0
        self.history: list[dict] = []
        self.rolling_summary = ''
        self.vad = EnergyVAD(config)
        self.voice = None
        self.vision_socket = None
        self.send_lock = asyncio.Lock()
        self.task: asyncio.Task | None = None
        self.turn_id = 0
        self.metrics: TurnMetrics | None = None
        self.generation_done = True
        self.pending_audio: dict[int, str] = {}
        self.spoken: dict[int, str] = {}
        self.playback = False
        self.echo_until = 0.0
        self.current_ai: dict | None = None
        self.signals = unclear()
        self.smoother = CueSmoother()
        self.cue_samples: list[dict] = []
        self.insight_at = 0
        self.saved_journal: set[int] = set()
        self.saved_twin: set[int] = set()
        self.last_error = ''
        self.provider = 'local support mode'

    async def emit(self, kind, **payload):
        self.touched = time.monotonic()
        if self.voice is None:
            return
        event = {'type': kind, 'session_id': self.id, 'turn_id': self.turn_id, 'payload': payload}
        try:
            async with self.send_lock:
                await self.voice.send_json(event)
        except Exception:
            pass  # Disconnect handling stops capture/generation separately.

    async def state(self, target):
        self.machine.move(target)
        if target in {'LISTENING', 'DEGRADED'}:
            self.vad.reset()
        await self.emit('state', state=target, crisis=self.crisis, provider=self.provider)

    async def error(self, code, message):
        self.last_error = code
        await self.emit('error', code=code, message=message, recoverable=True)

    def snapshot(self):
        return {'state': self.machine.state, 'consents': self.consents.model_dump(), 'history': self.history, 'crisis': self.crisis, 'elapsed': int((self.ended or time.monotonic()) - self.started) if self.started else 0, 'signals': self.signals if self.consents.analysis and not self.crisis else unclear(), 'provider': self.provider, 'resources': [{'name': item.name, 'region': item.region, 'contact': item.contact, 'url': item.url} for item in VERIFIED_CRISIS_RESOURCES] if self.crisis else [], 'version': 1}

    async def control(self, message: Control):
        self.touched = time.monotonic()
        kind = message.type
        if kind == 'ping':
            await self.emit('pong', state=self.machine.state)
        elif kind == 'session.start':
            if self.machine.state == 'ENDED':
                await self.error('SESSION_ENDED', 'This call has ended. Start a new private session to continue.')
                return
            if message.consents is not None:
                await self.update_consents(message.consents)
            self.rate, self.voice_mode = message.rate, message.voice
            if self.voice_mode == 'piper':
                self.adapters.warm_voice()
            if self.started is None:
                self.started = time.monotonic()
            if self.machine.state in {'IDLE', 'LISTENING', 'DEGRADED'}:
                await self.state('LISTENING' if self.voice_enabled else 'DEGRADED')
            if self.consents.microphone and not self.consents.voice_groq:
                await self.error('GROQ_CONSENT_REQUIRED', 'Voice is paused. Enable Microphone in More → Privacy & consent and apply your choices, or use text.')
            await self.emit('session.ready', **self.snapshot())
        elif kind == 'settings.update':
            self.rate, self.voice_mode = message.rate, message.voice
        elif kind == 'consent.update' and message.consents is not None:
            await self.update_consents(message.consents)
        elif kind == 'session.end':
            await self.end()
        elif kind == 'mute':
            if self.muted != message.muted:
                self.capture_revision += 1
            self.muted = message.muted
            self.vad.reset()
            await self.emit('mute', muted=self.muted)
        elif kind == 'interrupt':
            await self.interrupt()
        elif kind == 'text.submit':
            if self.started is None or self.machine.state == 'ENDED':
                await self.error('NOT_STARTED', 'Start a private session first; text-only is available without microphone access.')
                return
            text = message.text.strip()
            if text:
                await self.interrupt()
                self.launch_turn(text=text, confidence=1.0)
        elif kind == 'playback.started' and message.turn_id == self.turn_id and message.seq in self.pending_audio:
            self.playback = True
            if self.metrics:
                self.metrics.mark('first_audio_played_ms')
                await self.emit('metrics', **self.metrics.payload())
        elif kind == 'playback.ended' and message.turn_id == self.turn_id:
            text = self.pending_audio.pop(message.seq, None)
            if text is not None:
                self.hold_echo_tail()
                if message.played:
                    self.spoken[message.seq] = text
            if self.generation_done and not self.pending_audio:
                self.playback = False
                await self.state('LISTENING' if self.voice_enabled and not self.muted else 'DEGRADED')
        elif kind == 'device.error':
            self.vad.reset()
            await self.error(message.code or 'DEVICE_LOST', 'A device is unavailable. You can keep talking with the other controls or type in Live Conversation.')

    @property
    def voice_enabled(self):
        return self.consents.microphone and self.consents.voice_groq

    async def update_consents(self, values: Consents):
        previous = self.consents
        self.consents = values.checked()
        if (previous.microphone, previous.voice_groq) != (self.consents.microphone, self.consents.voice_groq):
            self.capture_revision += 1
        if previous.cloud_ai and not self.consents.cloud_ai and not self.crisis:
            await self.interrupt()
        if not self.voice_enabled:
            self.vad.reset()
            # An upload already in flight cannot be unsent. Discard pending
            # work and returned transcripts when consent is revoked.
            if self.machine.state in {'USER_SPEAKING', 'ENDPOINTING', 'TRANSCRIBING'}:
                await self.interrupt(change_state=False)
                await self.state('DEGRADED')
        if not self.consents.analysis or self.crisis:
            self.signals = unclear()
            self.cue_samples.clear()
        try:
            self.store.set_consent(self.consents)
        except Exception:
            await self.error('CONSENT_SAVE', 'Preferences could not be saved, but your choices apply to this call.')
        await self.emit('consent', **self.consents.model_dump())

    @property
    def echo_blocked(self):
        # Include queued/decoding speech, gaps between sentences and room echo.
        # Loud speaker leakage is not distinguishable from a user's barge-in
        # by RMS alone: never send it to STT or cancel a reply because of it.
        return self.playback or bool(self.pending_audio) or time.monotonic() < self.echo_until

    def hold_echo_tail(self):
        self.echo_until = max(self.echo_until, time.monotonic() + self.config.echo_tail_ms / 1000)
        self.vad.reset()

    async def audio(self, pcm: bytes):
        if self.started is None or self.machine.state == 'ENDED' or self.muted or not self.voice_enabled:
            return
        # Half-duplex: never transcribe or cancel an in-flight reply because of
        # leftover noise. Talk now / typed text still interrupt explicitly.
        if self.echo_blocked or (self.task is not None and not self.task.done()):
            self.vad.reset()
            return
        outcome = self.vad.feed(pcm)
        if outcome.speech_started:
            await self.state('USER_SPEAKING')
        if outcome.ended:
            await self.state('ENDPOINTING')
            if outcome.pcm:
                self.launch_turn(pcm=outcome.pcm, endpoint_delay_ms=outcome.endpoint_delay_ms)
            else:
                await self.state('LISTENING')

    def launch_turn(self, *, pcm=b'', text='', confidence=0, endpoint_delay_ms=0):
        self.turn_id += 1
        self.metrics = TurnMetrics(self.turn_id, start=time.perf_counter() - endpoint_delay_ms / 1000)
        self.next_seq = 0
        self.metrics.points['end_of_user_speech_ms'] = 0
        self.metrics.mark('endpoint_ready_ms')
        self.pending_audio.clear()
        self.spoken.clear()
        self.current_ai = None
        self.generation_done = False
        self.task = asyncio.create_task(self.turn(pcm, text, confidence))

    async def turn(self, pcm, text, confidence):
        try:
            if pcm:
                await self.state('TRANSCRIBING')
                try:
                    revision, turn_id = self.capture_revision, self.turn_id
                    result = await self.adapters.transcribe(pcm, allow_groq=lambda: revision == self.capture_revision and turn_id == self.turn_id and self.voice_enabled and not self.muted and self.voice is not None and self.machine.state != 'ENDED')
                    text, confidence = result.text, result.confidence
                    await self.emit('stt', provider=result.backend, model=self.config.groq_model if result.backend == 'groq-whisper' else '')
                except SpeechUnavailable as exc:
                    await self.error(exc.code, str(exc))
                    await self.state('DEGRADED')
                    return
                except Exception:
                    await self.error('STT_UNAVAILABLE', 'Groq transcription is unavailable. Try again, test the connection in Settings, or type in Live Conversation. No local transcription is used.')
                    await self.state('DEGRADED')
                    return
                finally:
                    pcm = b''
            if self.metrics:
                self.metrics.mark('stt_done_ms')
            if not text.strip():
                await self.error('NO_SPEECH', "I didn't catch clear words. Please try again, or type a check-in.")
                await self.state('LISTENING')
                return
            detected_crisis = is_crisis_transcript(text)
            uncertain = confidence is not None and confidence < .35
            # Hands-free: recognition always submits. Low confidence is labelled,
            # not stalled in a text box; the voice prompt can ask to clarify.
            await self.emit('transcript.final', text=text, confidence=round(confidence, 3) if confidence is not None else None, uncertain=uncertain, needs_review=False)
            recent = list(self.history)
            self.history.append({'role': 'user', 'text': text, 'turn_id': self.turn_id, 'confidence': confidence})
            self.crisis = self.crisis or detected_crisis
            await self.state('THINKING')
            if self.crisis:
                self.signals = unclear()
                self.cue_samples.clear()
                self.provider = 'local safety response'
                await self.emit('safety', crisis=True, text=build_crisis_response(), resources=[{'name': item.name, 'region': item.region, 'contact': item.contact, 'url': item.url} for item in VERIFIED_CRISIS_RESOURCES])
                safe = SafeSentences()
                for sentence in safe.feed(build_crisis_response(), final=True):
                    await self.speak(sentence)
            else:
                context = await self.adapters.dialogue.context(text, recent)
                if self.metrics:
                    self.metrics.mark('rag_done_ms')
                visual_hint = ''
                if not isinstance(self.adapters.dialogue, LunaDialogue) and self.consents.analysis and self.signals['confidence'] >= .65:
                    visual_hint = f"Low-confidence visual hint: user may look {self.signals['mood'].lower()}; do not state this as fact. Prefer asking; user-reported feelings take priority."
                twin_context = ''
                if not isinstance(self.adapters.dialogue, LunaDialogue) and self.consents.personalization and self.config.experimental:
                    try:
                        twin_context = self.twin.read()
                    except Exception:
                        pass
                safe = SafeSentences()
                delivered = 0
                try:
                    options = dict(history=recent, context=context, summary=self.rolling_summary, visual_hint=visual_hint, twin_context=twin_context)
                    limit = 2 if isinstance(self.adapters.dialogue, LunaDialogue) else 3
                    if isinstance(self.adapters.dialogue, LunaDialogue):
                        options['uncertain'] = uncertain
                        options['allow_cloud'] = lambda: self.consents.cloud_ai and not self.crisis and self.voice is not None and self.machine.state != 'ENDED'
                    # Network LLM work must not hold the STT worker gate.
                    async with asyncio.timeout(self.config.llm_timeout):
                        async with aclosing(self.adapters.dialogue.stream(text, **options)) as stream:
                            async for token in stream:
                                self.provider = getattr(self.adapters.dialogue, 'provider_label', self.config.ollama_model + ' · local')
                                if self.metrics:
                                    self.metrics.mark('llm_first_token_ms')
                                for sentence in safe.feed(token):
                                    await self.speak(sentence)
                                    delivered += 1
                                    if delivered >= limit:
                                        break
                                if safe.blocked or delivered >= limit:
                                    break
                        if delivered < limit and not safe.blocked:
                            for sentence in safe.feed('', final=True):
                                await self.speak(sentence)
                                delivered += 1
                                if delivered >= limit:
                                    break
                    if not delivered:
                        raise RuntimeError('Empty voice response')
                except (Exception, asyncio.TimeoutError):
                    if delivered == 0:
                        self.provider = 'local support mode'
                        await self.error('LOCAL_SUPPORT', 'Online replies are disconnected or temporarily unavailable. Check your saved ChatGPT connection in Settings. This spoken reply is rule-based local support.')
                        fallback = SafeSentences()
                        for sentence in fallback.feed(self.adapters.dialogue.fallback(text), final=True):
                            await self.speak(sentence)
                if time.monotonic() - self.insight_at >= 20:
                    self.insight_at = time.monotonic()
                    insight = SafeSentences()
                    tip = ' '.join(insight.feed(self.adapters.dialogue.insight(text), final=True))
                    await self.emit('insight', text=tip)
            if self.metrics:
                self.metrics.mark('generation_done_ms')
                await self.emit('metrics', **self.metrics.payload())
            await self.emit('ai.done', text=self.current_ai['text'] if self.current_ai else '', provider=self.provider)
            self.trim_history()
        except asyncio.CancelledError:
            raise
        except Exception:
            await self.error('TURN_FAILED', 'Something interrupted that response. You can try again or continue by typing.')
        finally:
            self.generation_done = True
            if not self.pending_audio and self.machine.state not in {'ENDED', 'USER_SPEAKING', 'ENDPOINTING'}:
                self.playback = False
                await self.state('LISTENING' if self.voice_enabled and not self.muted else 'DEGRADED')

    async def speak(self, sentence):
        if self.metrics:
            self.metrics.mark('first_sentence_ready_ms')
        self.next_seq += 1
        seq = self.next_seq
        if self.current_ai is None:
            self.current_ai = {'role': 'assistant', 'text': '', 'turn_id': self.turn_id}
            self.history.append(self.current_ai)
        self.current_ai['text'] = (self.current_ai['text'] + ' ' + sentence).strip()
        self.pending_audio[seq] = sentence
        self.vad.reset()  # Never carry playback/old pre-roll into a fresh turn.
        await self.emit('ai.text.delta', text=sentence, seq=seq)
        if self.voice_mode == 'browser':
            await self.emit('caption', text=sentence, seq=seq, format='local-browser-voice')
            await self.state('SPEAKING')
            self.playback = True
            asyncio.create_task(self.playback_watchdog(self.turn_id, seq))
            return
        try:
            wav = await self.adapters.synthesize(sentence, self.rate)
            if not wav or len(wav) > 4_000_000:
                raise RuntimeError('Invalid local voice output')
            if self.metrics:
                self.metrics.mark('first_tts_chunk_ms')
            await self.emit('caption', text=sentence, seq=seq, format='wav')
            await self.state('SPEAKING')
            self.playback = True
            if self.voice is not None:
                async with self.send_lock:
                    await self.voice.send_bytes(pack_audio(self.turn_id, seq, wav))
        except asyncio.CancelledError:
            raise
        except Exception:
            await self.emit('caption', text=sentence, seq=seq, format='local-browser-voice')
            await self.state('SPEAKING')
            self.playback = True
            await self.error('FALLBACK_VOICE', 'Piper is unavailable. Using a device-local browser voice if one exists; otherwise captions remain available.')
        # A client must acknowledge playback. The watchdog prevents a dropped
        # device or blocked AudioContext from leaving this call stuck forever.
        asyncio.create_task(self.playback_watchdog(self.turn_id, seq))

    async def playback_watchdog(self, turn_id, seq):
        await asyncio.sleep(12)
        if turn_id == self.turn_id and seq in self.pending_audio and self.machine.state != 'ENDED':
            self.pending_audio.pop(seq, None)
            self.hold_echo_tail()
            await self.error('PLAYBACK_TIMEOUT', 'Audio playback did not finish. Please use captions or check your speaker settings.')
            if self.generation_done and not self.pending_audio:
                self.playback = False
                await self.state('LISTENING' if self.voice_enabled else 'DEGRADED')

    async def interrupt(self, *, reset_vad=True, change_state=True):
        self.capture_revision += 1  # A cancelled queued utterance must never upload later.
        task, self.task = self.task, None
        if task and not task.done() and task is not asyncio.current_task():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        if self.current_ai and (self.playback or self.pending_audio):
            # Preserve only fully played, acknowledged sentences, never queued
            # or unheard text. Partial-word precision would require alignments.
            self.current_ai['text'] = ' '.join(self.spoken[key] for key in sorted(self.spoken)) + ' …'
            self.current_ai['interrupted'] = True
            await self.emit('ai.interrupted', text=self.current_ai['text'])
        had_audio = self.playback or bool(self.pending_audio)
        if had_audio:
            self.hold_echo_tail()
        self.pending_audio.clear()
        self.spoken.clear()
        self.playback = False
        self.generation_done = True
        if reset_vad:
            self.vad.reset()
        if had_audio or task:
            await self.emit('playback.clear', reason='interrupted')
        if change_state and self.machine.state not in {'IDLE', 'ENDED', 'LISTENING', 'DEGRADED'}:
            await self.state('LISTENING' if self.voice_enabled else 'DEGRADED')

    async def process_vision(self, jpeg):
        if not self.consents.camera or not self.consents.analysis or self.crisis or self.machine.state == 'ENDED':
            return None
        if self.config.low_resource and self.machine.state in {'THINKING', 'TRANSCRIBING'}:
            return None
        try:
            import psutil
            if psutil.virtual_memory().available < 500 * 1024**2 or psutil.cpu_percent() > 90:
                return None
        except ImportError:
            pass
        try:
            result = await self.adapters.analyze(jpeg, self.machine.state == 'USER_SPEAKING')
        except Exception:
            result = unclear('Visual analysis unavailable; voice is unaffected')
        # Consent can be revoked while a worker processes its in-memory frame.
        if result is None or not self.consents.analysis or self.crisis:
            return None
        self.signals = self.smoother.update(result)
        if self.signals['confidence'] >= .6:
            self.cue_samples.append(self.signals['values'])
            self.cue_samples = self.cue_samples[-120:]
        return self.signals

    def trim_history(self):
        if len(self.history) > 24:
            removed, self.history = self.history[:-24], self.history[-24:]
            self.rolling_summary = (self.rolling_summary + ' ' + ' '.join(item['text'][:160] for item in removed if item['role'] == 'user'))[-1000:]

    def summary(self):
        items = [{'id': index, 'text': item['text'][:350], 'confidence': item.get('confidence', 0)} for index, item in enumerate(self.history) if item['role'] == 'user'][-12:]
        eligible = self.consents.twin_learning and not self.crisis and sum((item['confidence'] or 0) >= .6 for item in items) >= 3 and self.twin.engine is not None
        return {'elapsed': int((self.ended or time.monotonic()) - self.started) if self.started else 0, 'items': items, 'crisis': self.crisis, 'twin_eligible': bool(eligible), 'transcript_saved': self.consents.save_transcript, 'transitions': self.machine.transitions, 'metrics': self.metrics.payload() if self.metrics else {}}

    async def end(self):
        if self.machine.state == 'ENDED':
            await self.emit('summary', **self.summary())
            return
        await self.interrupt(change_state=False)
        self.ended = time.monotonic()
        await self.state('ENDED')
        if self.consents.save_transcript:
            try:
                self.store.save_transcript(self.id, self.history)
            except Exception:
                await self.error('TRANSCRIPT_SAVE', 'The transcript could not be saved. You can still review or explicitly save selected summary items.')
        await self.emit('summary', **self.summary())

    def save_selection(self, journal: list[int], twin: list[int]):
        if self.machine.state != 'ENDED':
            raise ValueError('End the session before reviewing and saving its summary.')
        summary = self.summary()
        items = {item['id']: item for item in summary['items']}
        selected = set(journal) | set(twin)
        if any(index not in items for index in selected):
            raise ValueError('Unknown summary item')
        result = {'journal': [], 'twin': []}
        if twin and (not summary['twin_eligible'] or any((items[index]['confidence'] or 0) < .6 for index in twin)):
            raise ValueError('Twin learning requires explicit consent, three confident turns, and no crisis in this session.')
        if journal:
            if self.notes is None:
                raise ValueError('Journal storage is unavailable.')
            for index in sorted(set(journal) - self.saved_journal):
                note = self.notes.create('Video check-in', items[index]['text'])
                self.saved_journal.add(index)
                result['journal'].append(note.id)
        if twin:
            if not summary['twin_eligible'] or any((items[index]['confidence'] or 0) < .6 for index in twin):
                raise ValueError('Twin learning requires explicit consent, three confident turns, and no crisis in this session.')
            fresh = sorted(set(twin) - self.saved_twin)
            if fresh:
                cues = {}
                if self.consents.analysis and self.cue_samples:
                    cues = {key: round(sum(row[key] for row in self.cue_samples) / len(self.cue_samples), 2) for key in self.cue_samples[0]}
                event_id = self.twin.save(self.id, '\n'.join(items[index]['text'] for index in fresh), cues)
                self.saved_twin.update(fresh)
                result['twin'].append(event_id)
        return result
