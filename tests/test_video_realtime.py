"""Model-free regression coverage for the integrated Video Chat repair."""
from __future__ import annotations
import asyncio
from dataclasses import replace
import json
from pathlib import Path
import socket
import struct
import time
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from ai_engine.video_chat.audio import EnergyVAD, spoken_text, ASRResult
from ai_engine.video_chat.config import VideoConfig
from ai_engine.video_chat.cues import CueSmoother, map_blendshapes, unclear
from ai_engine.video_chat.dialogue import SafeSentences, LocalDialogue
from ai_engine.video_chat.metrics import StateMachine, TurnMetrics
from ai_engine.video_chat.protocol import Consents, Control, AUDIO_HEADER
from ai_engine.video_chat.storage import VideoStore
from tests.e2e.video_fixture_app import build


@pytest.fixture(autouse=True)
def prohibit_external_runtime_network(monkeypatch):
    original_connect, original_resolve = socket.socket.connect, socket.getaddrinfo
    allowed = {'127.0.0.1','::1','localhost',None}
    def connect(sock, address):
        if isinstance(address, tuple) and address[0] not in allowed:
            raise AssertionError('Video runtime attempted non-local network access')
        return original_connect(sock,address)
    def resolve(host,*args,**kwargs):
        if host not in allowed:
            raise AssertionError('Video runtime attempted non-local DNS access')
        return original_resolve(host,*args,**kwargs)
    monkeypatch.setattr(socket.socket,'connect',connect)
    monkeypatch.setattr(socket,'getaddrinfo',resolve)


def tone(ms=20, amplitude=.1):
    count=int(ms*16)
    return (np.sin(np.arange(count)*2*np.pi*240/16000)*32767*amplitude).astype('<i2').tobytes()


def test_local_config_and_private_defaults():
    config=VideoConfig()
    assert config.sample_rate==16000 and config.low_resource
    assert not any(value for key,value in Consents().model_dump().items() if key!='version')
    for host in ('https://cloud.example','http://127.0.0.1.evil.example:80','http://user@localhost:11434'):
        with pytest.raises(ValueError): replace(config,ollama_url=host)
    with pytest.raises(ValueError): replace(config,stt_provider='local')
    assert replace(config,language='hi').groq_model=='whisper-large-v3'
    assert not Consents(analysis=True,camera=False).checked().analysis


def test_vad_endpoint_rejects_noise_and_caps_buffers():
    vad=EnergyVAD(VideoConfig())
    for _ in range(2): vad.feed(tone())
    result=None
    for _ in range(45): result=vad.feed(bytes(640))
    assert not vad.active and not vad.frames
    for _ in range(25): vad.feed(tone())
    ended=[]
    for _ in range(45):
        result=vad.feed(bytes(640))
        if result.ended: ended.append(result)
    assert len(ended)==1 and len(ended[0].pcm)>16000
    assert vad.buffered_pcm==b''
    vad=EnergyVAD(replace(VideoConfig(),max_utterance_s=1))
    assert any(vad.feed(tone()).ended for _ in range(60))


def test_vad_endpoints_when_the_person_stops_even_if_room_noise_stays_up():
    vad=EnergyVAD(VideoConfig())
    for _ in range(20): vad.feed(tone(amplitude=.25))
    ended=[]
    for _ in range(30):
        result=vad.feed(tone(amplitude=.004))
        if result.ended: ended.append(result)
    assert len(ended)==1 and ended[0].pcm and not vad.active


def test_vad_keeps_a_quiet_ending_after_a_louder_start():
    vad=EnergyVAD(VideoConfig())
    for _ in range(15): vad.feed(tone(amplitude=.2))
    tail=tone(amplitude=.03)
    for _ in range(8): vad.feed(tail)
    ended=[]
    for _ in range(30):
        result=vad.feed(bytes(640))
        if result.ended: ended.append(result)
    assert ended and tail*8 in ended[0].pcm


def test_barge_in_requires_sustained_stronger_speech():
    vad=EnergyVAD(VideoConfig())
    assert not any(vad.feed(tone(amplitude=.015),playback=True).interrupt for _ in range(20))
    assert not any(vad.feed(tone(),playback=True).interrupt for _ in range(12))
    result=vad.feed(tone(),playback=True)
    assert result.interrupt and result.speech_started


def test_state_machine_and_latency_tracker():
    machine=StateMachine()
    for target in ('LISTENING','USER_SPEAKING','ENDPOINTING','TRANSCRIBING','THINKING','SPEAKING','LISTENING','ENDED'):
        machine.move(target)
    with pytest.raises(ValueError): machine.move('THINKING')
    assert len(machine.transitions)==8
    metrics=TurnMetrics(1);metrics.mark('stt_done_ms')
    assert 0<=metrics.payload()['stt_done_ms']<100


def test_sentence_guard_strips_unverified_contacts_and_unsafe_output():
    sentences=SafeSentences()
    text=' '.join(sentences.feed('**Try** a breath. Call 9876543210 or visit https://unverified.example. ',final=True))
    assert '9876543210' not in text and 'unverified' not in text
    assert '*' not in text
    blocked=SafeSentences()
    safe=' '.join(blocked.feed('You should hurt yourself.',final=True))
    assert blocked.blocked and 'keeping you safe' in safe
    assert spoken_text('## Hello **there** 😊\n- Take a breath.')=='Hello there Take a breath.'


def test_cues_are_uncertain_smoothed_and_reset_on_no_face():
    assert map_blendshapes({},face_present=False)['confidence']==0
    assert map_blendshapes({'mouthSmileLeft':1},quality=.3)['mood']=='Unclear'
    happy=map_blendshapes({'mouthSmileLeft':.9,'mouthSmileRight':.9})
    assert happy['mood']=='Happy'
    smoother=CueSmoother();smoother.update(happy,now=1)
    low=map_blendshapes({'mouthSmileLeft':.1,'mouthSmileRight':.1})
    result=smoother.update(low,now=2)
    assert .1<result['values']['Happiness']<.9
    assert smoother.update(unclear(),now=3)['confidence']==0


def test_timestamped_consent_and_opt_in_text_only_storage(tmp_path):
    store=VideoStore(tmp_path)
    assert not list(tmp_path.iterdir())
    store.set_consent(Consents(microphone=True))
    saved=store.consent()
    assert saved['at'] and saved['version']==1 and not saved['values']['analysis']
    assert not (tmp_path/'transcripts.json').exists()
    store.save_transcript('example',[{'role':'user','text':'explicit saved text'}])
    assert len(store.transcripts())==1
    store.delete_transcript('example');assert not store.transcripts()


class Capture:
    def __init__(self):self.events=[];self.audio=[]
    async def send_json(self,event):self.events.append(event)
    async def send_bytes(self,data):self.audio.append(data)


def run_session(tmp_path, scenario):
    async def run():
        app,registry=build(tmp_path)
        session=registry.create();session.voice=Capture()
        await session.control(Control(type='session.start',consents=Consents(microphone=True,voice_groq=True)))
        try:return await scenario(session,registry)
        finally:
            await session.interrupt(change_state=False)
            registry.adapters.close()
    return asyncio.run(run())


def test_audio_without_groq_consent_never_calls_stt_or_buffers(tmp_path):
    async def scenario(session, registry):
        await session.update_consents(Consents(microphone=True, voice_groq=False))
        for _ in range(200):
            await session.audio(tone())
        assert not session.vad.frames and session.task is None
        assert registry.adapters.stt.calls == 0 and not session.history
    run_session(tmp_path, scenario)


def test_groq_failure_does_not_create_history_or_call_dialogue(tmp_path):
    from ai_engine.video_chat.audio import ConsentSpeechRouter
    from ai_engine.chat.stt import GroqWhisperAdapter
    async def scenario(session, registry):
        registry.adapters.stt = ConsentSpeechRouter(session.config, groq_factory=lambda **kwargs: GroqWhisperAdapter(api_key='', **kwargs))
        session.launch_turn(pcm=tone(500))
        await asyncio.wait_for(session.task, 3)
        assert session.last_error == 'GROQ_KEY_MISSING'
        assert not session.history and registry.adapters.dialogue.calls == 0
        assert not session.voice.audio
        session.launch_turn(text='A typed check-in', confidence=1)
        await asyncio.wait_for(session.task, 3)
        assert registry.adapters.dialogue.calls == 1  # Text is still usable.
    run_session(tmp_path, scenario)


@pytest.mark.parametrize('action', ['revoke', 'interrupt', 'mute'])
def test_cancelled_queued_audio_is_not_uploaded_after_reenable(tmp_path, action):
    from ai_engine.video_chat.audio import ConsentSpeechRouter
    from ai_engine.chat.stt import GroqWhisperAdapter
    async def scenario(session, registry):
        factories = []
        def factory(**kwargs):
            factories.append(1)
            return GroqWhisperAdapter(api_key='fake', **kwargs)
        registry.adapters.stt = ConsentSpeechRouter(session.config, groq_factory=factory)
        await registry.adapters.cpu.acquire()
        session.launch_turn(pcm=tone(500))
        old_task = session.task
        for _ in range(100):
            if session.machine.state == 'TRANSCRIBING':
                break
            await asyncio.sleep(.005)
        assert session.machine.state == 'TRANSCRIBING'
        if action == 'revoke':
            await session.update_consents(Consents())
            await session.update_consents(Consents(microphone=True, voice_groq=True))
        elif action == 'interrupt':
            await session.interrupt(change_state=False)
        else:
            await session.control(Control(type='mute', muted=True))
            await session.control(Control(type='mute', muted=False))
        registry.adapters.cpu.release()
        if action == 'mute':
            await asyncio.wait_for(old_task, 3)
        else:
            with pytest.raises(asyncio.CancelledError):
                await old_task
        await asyncio.sleep(.1)
        assert factories == [] and not session.history
    run_session(tmp_path, scenario)


def test_spoken_turn_transcript_guarded_audio_and_private_buffers(tmp_path):
    async def scenario(session,registry):
        for _ in range(25):await session.audio(tone())
        for _ in range(45):await session.audio(bytes(640))
        await asyncio.wait_for(session.task,3)
        types=[event['type'] for event in session.voice.events]
        assert 'transcript.final' in types and 'caption' in types and 'ai.done' in types
        assert registry.adapters.stt.calls==1 and registry.adapters.dialogue.calls==1
        assert len(session.voice.audio)==3
        magic,turn,seq=AUDIO_HEADER.unpack(session.voice.audio[0][:12])
        assert magic==b'MMVA' and seq==1 and session.voice.audio[0][12:16]==b'RIFF'
        assert session.metrics.points['first_tts_chunk_ms']>=session.metrics.points['stt_done_ms']
        for sequence in list(session.pending_audio):
            await session.control(Control(type='playback.ended',turn_id=turn,seq=sequence))
        assert session.machine.state=='LISTENING'
        await session.end()
        assert not (tmp_path/'transcripts.json').exists()
        assert not any(path.suffix in {'.wav','.pcm','.jpg','.mp4'} for path in tmp_path.rglob('*'))
    run_session(tmp_path,scenario)


def test_explicit_interrupt_cancels_generation_and_retains_only_played_sentences(tmp_path):
    async def scenario(session,registry):
        session.launch_turn(text='A small check-in',confidence=1)
        while not session.voice.audio:await asyncio.sleep(.01)
        first=session.turn_id
        await session.control(Control(type='playback.ended',turn_id=first,seq=1))
        while len(session.voice.audio)<2:await asyncio.sleep(.01)
        start=time.perf_counter()
        await session.control(Control(type='interrupt'))
        assert time.perf_counter()-start<.2
        assert not session.pending_audio and not session.playback
        assert session.echo_blocked  # Let stopped speaker/reverberation clear first.
        assert session.current_ai['interrupted']
        assert session.current_ai['text'].endswith(' …')
        assert 'sharing' in session.current_ai['text'] and 'Study pressure' not in session.current_ai['text']
        assert any(event['type']=='playback.clear' for event in session.voice.events)
    run_session(tmp_path,scenario)


def test_crisis_latch_bypasses_llm_and_twin_even_for_followup(tmp_path):
    async def scenario(session,registry):
        session.consents=Consents(microphone=True,camera=True,analysis=True,twin_learning=True,personalization=True)
        for text in ('I want to end my life','hello'):
            await session.interrupt()
            session.launch_turn(text=text,confidence=1)
            await asyncio.wait_for(session.task,3)
        assert session.crisis and registry.adapters.dialogue.calls==0
        assert not session.summary()['twin_eligible']
        assert '14416' in session.current_ai['text'] and '1800-599-0019' in session.current_ai['text']
        assert await session.process_vision(b'fake') is None
        await session.end()
        with pytest.raises(ValueError):session.save_selection([], [0])
    run_session(tmp_path,scenario)


@pytest.mark.parametrize('failure',['stt','tts','llm','vision'])
def test_model_failures_degrade_without_losing_the_session(tmp_path,failure):
    async def scenario(session,registry):
        class Broken:
            def transcribe(self,*args,**kwargs):raise RuntimeError('test')
            def synthesize(self,*args,**kwargs):raise RuntimeError('test')
            def analyze(self,*args,**kwargs):raise RuntimeError('test')
        if failure=='stt':registry.adapters.stt=Broken()
        if failure=='tts':registry.adapters.tts=Broken()
        if failure=='vision':
            registry.adapters.vision=Broken();session.consents=Consents(camera=True,analysis=True)
            result=await session.process_vision(b'fake');assert result['confidence']==0;return
        if failure=='llm':
            async def broken(*args,**kwargs):
                raise RuntimeError('test')
                yield ''
            registry.adapters.dialogue.stream=broken
        session.launch_turn(pcm=tone(500) if failure=='stt' else b'',text='' if failure=='stt' else 'I feel stressed',confidence=1)
        await asyncio.wait_for(session.task,3)
        errors=[e['payload']['code'] for e in session.voice.events if e['type']=='error']
        assert {'stt':'STT_UNAVAILABLE','tts':'FALLBACK_VOICE','llm':'LOCAL_SUPPORT'}[failure] in errors
        assert session.machine.state!='ENDED'
    run_session(tmp_path,scenario)


def test_twin_summary_requires_all_consents_and_review_and_is_deletable(tmp_path):
    async def run():
        app,registry=build(tmp_path)
        result=next(route for route in app.routes if getattr(route,'path','')=='/fixture/session').endpoint()
        session=registry.lookup(result['id']);session.voice=Capture()
        await session.control(Control(type='session.start',consents=Consents(twin_learning=True)))
        for text in ('My studies feel busy','A walk helped today','I want to make time for rest'):
            await session.interrupt();session.launch_turn(text=text,confidence=1);await session.task
        assert session.twin.list()==[]  # Consent alone never writes memory.
        await session.end()
        assert session.summary()['twin_eligible']
        selected=[session.summary()['items'][0]['id']]
        saved=session.save_selection(selected,selected)
        assert len(saved['journal'])==len(saved['twin'])==1
        assert 'studies' in session.twin.read()
        assert session.save_selection(selected,selected)=={'journal':[],'twin':[]}
        session.twin.delete(saved['twin'][0]);assert session.twin.list()==[]
        registry.adapters.close()
    asyncio.run(run())


def test_transport_rejects_bad_origins_and_caps_and_resyncs(tmp_path):
    app,registry=build(tmp_path)
    session=registry.create()
    with TestClient(app,base_url='http://127.0.0.1:8504') as client:
        assert client.get('/_health').json()['status']=='ok'
        assert client.get('/api/'+session.id+'/bootstrap').status_code==403
        headers={'Authorization':'Bearer '+session.cap}
        assert client.get('/api/'+session.id+'/bootstrap',headers=headers).status_code==200
        for origin,token in [('http://evil.example',session.cap),('http://127.0.0.1:8504','bad')]:
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect('ws://127.0.0.1:8504/ws/voice/'+session.id,headers={'Origin':origin},subprotocols=['mindmate.v1','cap.'+token]):pass
        for _ in range(2):
            with client.websocket_connect('ws://127.0.0.1:8504/ws/voice/'+session.id,headers={'Origin':'http://127.0.0.1:8504'},subprotocols=['mindmate.v1','cap.'+session.cap]) as ws:
                assert ws.receive_json()['type']=='session.sync'
                ws.send_json({'type':'session.start','consents':Consents().model_dump()})
                while (event:=ws.receive_json())['type']!='session.ready':pass
                assert not event['payload']['crisis']
                ws.send_json({'type':'device.error','code':'MIC_LOST'})
                assert ws.receive_json()['type']=='error'
