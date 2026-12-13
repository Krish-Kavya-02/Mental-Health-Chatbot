"""Speaker feedback must never become a new STT/LLM turn (no live services)."""
import asyncio
from dataclasses import replace
import time

import pytest

from ai_engine.video_chat.config import VideoConfig
from ai_engine.video_chat.protocol import Control
from tests.test_video_realtime import run_session, tone


def test_second_utterance_sends_after_the_reply_finishes(tmp_path):
    async def scenario(session, registry):
        session.launch_turn(text='First check-in.', confidence=1)
        await asyncio.wait_for(session.task, 3)
        turn = session.turn_id
        for seq in list(session.pending_audio):
            await session.control(Control(type='playback.ended', turn_id=turn, seq=seq))
        session.echo_until = 0
        for _ in range(20):
            await session.audio(tone())
        for _ in range(25):
            await session.audio(bytes(640))
        await asyncio.wait_for(session.task, 3)
        assert registry.adapters.stt.calls == 1
        assert len([row for row in session.history if row['role']=='user']) == 2
        assert any(event['type']=='ai.done' and event['turn_id']==session.turn_id for event in session.voice.events)
    run_session(tmp_path, scenario)


def test_noise_during_thinking_does_not_cancel_or_skip_the_reply(tmp_path):
    async def scenario(session, registry):
        session.launch_turn(text='A synthetic check-in.', confidence=1)
        for _ in range(40):
            await session.audio(tone(amplitude=.6))
        await asyncio.wait_for(session.task, 3)
        assert not session.current_ai.get('interrupted')
        assert session.current_ai['text'] and registry.adapters.dialogue.calls == 1
        assert registry.adapters.stt.calls == 0
        assert any(event['type']=='ai.done' for event in session.voice.events)
    run_session(tmp_path, scenario)


@pytest.mark.parametrize('phase', ['queued', 'playing', 'echo-tail'])
def test_even_loud_speaker_leakage_is_discarded_before_vad_or_stt(tmp_path, phase):
    async def scenario(session, registry):
        if phase == 'queued':
            session.pending_audio[1] = 'Synthetic assistant speech awaiting playback.'
        elif phase == 'playing':
            session.playback = True
        else:
            session.hold_echo_tail()
        calls = registry.adapters.stt.calls
        for _ in range(80):
            await session.audio(tone(amplitude=.8))
        for _ in range(30):
            await session.audio(bytes(640))
        assert session.echo_blocked
        assert registry.adapters.stt.calls == calls
        assert session.turn_id == 0 and session.task is None and not session.history
        assert not session.vad.active and not session.vad.frames and not session.vad.prefix
    run_session(tmp_path, scenario)


@pytest.mark.parametrize('mode', ['piper', 'browser'])
def test_full_reply_and_echo_tail_never_loop_then_fresh_speech_resumes(tmp_path, mode):
    async def scenario(session, registry):
        session.voice_mode = mode
        session.launch_turn(text='A synthetic check-in.', confidence=1)
        await session.task
        turn = session.turn_id
        calls = registry.adapters.stt.calls
        assert session.pending_audio and session.playback
        # Reflected output cannot cancel playback or invent another user turn.
        for _ in range(70):
            await session.audio(tone(amplitude=.6))
        assert session.turn_id == turn and not session.current_ai.get('interrupted')
        for seq in list(session.pending_audio):
            await session.control(Control(type='playback.ended', turn_id=turn, seq=seq))
        assert not session.pending_audio and not session.playback and session.echo_blocked
        assert .4 < session.echo_until - time.monotonic() <= .61
        for _ in range(30):
            await session.audio(tone(amplitude=.3))
        for _ in range(30):
            await session.audio(bytes(640))
        assert registry.adapters.stt.calls == calls and session.turn_id == turn
        # Simulate the monotonic deadline elapsing; no real speech/network used.
        session.echo_until = time.monotonic() - .001
        for _ in range(25):
            await session.audio(tone(amplitude=.015))
        for _ in range(30):
            await session.audio(bytes(640))
        await asyncio.wait_for(session.task, 3)
        assert registry.adapters.stt.calls == calls + 1
        assert session.turn_id == turn + 1
        assert len([row for row in session.history if row['role'] == 'user']) == 2
    run_session(tmp_path, scenario)


def test_stale_or_partial_playback_ack_does_not_reopen_capture(tmp_path):
    async def scenario(session, registry):
        session.turn_id = 4
        session.pending_audio = {1: 'First sentence.', 2: 'Second sentence.'}
        session.playback = True
        await session.control(Control(type='playback.ended', turn_id=3, seq=2))
        assert len(session.pending_audio) == 2
        await session.control(Control(type='playback.ended', turn_id=4, seq=1))
        assert session.echo_blocked and session.pending_audio == {2: 'Second sentence.'}
        await session.control(Control(type='playback.ended', turn_id=4, seq=999))
        assert session.echo_blocked and session.playback
        await session.control(Control(type='playback.ended', turn_id=4, seq=2, played=False))
        assert not session.playback and not session.pending_audio and session.echo_blocked
    run_session(tmp_path, scenario)


@pytest.mark.parametrize('delay', [0, 299, 2001])
def test_echo_delay_cannot_be_disabled_or_unbounded(delay):
    with pytest.raises(ValueError):
        replace(VideoConfig(), echo_tail_ms=delay)


def test_echo_delay_is_configurable_for_reverberant_rooms(monkeypatch):
    monkeypatch.setenv('MINDMATE_VIDEO_ECHO_TAIL_MS', '1000')
    assert VideoConfig.from_env().echo_tail_ms == 1000
