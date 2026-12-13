"""Synthetic voice capture and real-provider wire-contract tests (no live calls)."""
import asyncio
from dataclasses import replace
import json
import math
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
import httpx
import numpy as np
import pytest
from ai_engine.video_chat.audio import EnergyVAD, ASRResult, prepare_speech_pcm, ConsentSpeechRouter, SpeechUnavailable
from ai_engine.video_chat.config import VideoConfig
from ai_engine.video_chat.luna import LunaDialogue, CloudReplyUnavailable
from ai_engine.video_chat.protocol import Consents, Control
from tests.test_video_realtime import run_session, tone


def test_quiet_short_word_is_preserved_and_submitted_after_pause():
    vad = EnergyVAD(VideoConfig())
    for _ in range(15):
        vad.feed(bytes(640))
    word = tone(amplitude=.008)
    starts = [vad.feed(word) for _ in range(8)]
    outcomes = [vad.feed(bytes(640)) for _ in range(26)]
    assert sum(item.speech_started for item in starts) == 1
    ended = next(item for item in outcomes if item.ended)
    assert word * 8 in ended.pcm  # No lost beginning, even before onset debounce.
    assert 400 <= ended.endpoint_delay_ms <= 500 and not vad.frames


def test_quiet_noise_and_clicks_do_not_create_words():
    vad = EnergyVAD(VideoConfig())
    for _ in range(100):
        assert not vad.feed(tone(amplitude=.0005)).speech_started
    for _ in range(2):
        assert not vad.feed(tone()).speech_started
    assert not any(vad.feed(bytes(640)).ended for _ in range(40))


def test_natural_short_pause_keeps_both_words_in_one_utterance():
    vad = EnergyVAD(VideoConfig())
    first, second = tone(amplitude=.01), tone(amplitude=.02)
    outcomes = []
    for frame in [first]*10 + [bytes(640)]*10 + [second]*10 + [bytes(640)]*26:
        outcomes.append(vad.feed(frame))
    ended = [item for item in outcomes if item.ended]
    assert len(ended) == 1 and first*10 in ended[0].pcm and second*10 in ended[0].pcm


def test_quiet_audio_level_correction_keeps_pcm_bounded_and_never_boosts_silence():
    raw = tone(ms=300, amplitude=.005)
    normalized = np.frombuffer(prepare_speech_pcm(raw), dtype='<i2')
    assert len(normalized)*2 == len(raw)
    assert np.max(np.abs(normalized)) > np.max(np.abs(np.frombuffer(raw,dtype='<i2')))*2
    assert np.max(np.abs(normalized)) <= 30000
    assert prepare_speech_pcm(bytes(640)) == bytes(640)
    loud = tone(ms=100,amplitude=.95)
    assert prepare_speech_pcm(loud) == loud


def test_low_confidence_speech_sends_automatically_and_gets_spoken_reply(tmp_path):
    async def scenario(session, registry):
        class UncertainSTT:
            def transcribe(self, pcm):
                return ASRResult('I feel a little tired', .2, 'en', backend='fixture')
        registry.adapters.stt = UncertainSTT()
        for frame in [tone(amplitude=.02)]*12 + [bytes(640)]*30:
            await session.audio(frame)
        await asyncio.wait_for(session.task,3)
        event = next(e for e in session.voice.events if e['type']=='transcript.final')
        assert event['payload']['uncertain'] and not event['payload']['needs_review']
        assert registry.adapters.dialogue.calls == 1 and session.voice.audio
        assert session.history[0]['text'] == 'I feel a little tired'
        assert session.metrics.points['endpoint_ready_ms'] >= 300
        assert session.metrics.points['first_tts_chunk_ms'] >= 300
    run_session(tmp_path,scenario)


def test_video_groq_reuses_http_pool_and_closes_it(monkeypatch):
    from ai_engine.chat import stt
    monkeypatch.setattr(stt, 'groq_api_key', lambda:'synthetic-key')
    requests = []
    def handler(request):
        requests.append(request)
        return httpx.Response(200,json={'text':'synthetic speech','language':'english'})
    client = httpx.Client(transport=httpx.MockTransport(handler),follow_redirects=False)
    router = ConsentSpeechRouter(VideoConfig())
    router._http = client
    for _ in range(2):
        assert router.transcribe(tone(200),allow_groq=lambda:True).text == 'synthetic speech'
    assert len(requests)==2 and not client.is_closed
    assert all(b'name="temperature"' in request.content and b'whisper-large-v3' in request.content for request in requests)
    router.close()
    assert client.is_closed


@pytest.mark.parametrize('status,code',[(302,'GROQ_UNAVAILABLE'),(401,'GROQ_AUTH')])
def test_groq_http_pool_never_follows_redirects_or_hides_http_status(monkeypatch,status,code):
    from ai_engine.chat import stt
    monkeypatch.setattr(stt, 'groq_api_key', lambda:'synthetic-key')
    requests = []
    def handler(request):
        requests.append(request)
        return httpx.Response(status,headers={'location':'https://unexpected.example/upload'})
    router = ConsentSpeechRouter(VideoConfig())
    router._http = httpx.Client(transport=httpx.MockTransport(handler),follow_redirects=False)
    with pytest.raises(SpeechUnavailable) as error:
        router.transcribe(tone(200),allow_groq=lambda:True)
    assert error.value.code == code and len(requests)==1
    router.close()


def test_launcher_does_not_start_ollama_or_contact_providers(monkeypatch):
    import sys
    import scripts.run_mindmate as launcher
    from ai_engine.video_chat import runtime
    def forbidden():
        raise AssertionError('Luna launcher must not start a local LLM')
    monkeypatch.setattr(runtime, 'ensure_local_runtime', forbidden)
    monkeypatch.setattr(sys, 'argv', ['run_mindmate.py', '--no-browser'])
    commands = []
    def start(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(wait=lambda:0)
    monkeypatch.setattr(launcher.subprocess, 'Popen', start)
    assert launcher.main() == 0
    assert len(commands) == 3
    assert 'backend.main:app' in commands[0]
    assert 'backend.video_server:app' in commands[1]
    assert commands[2][0].lower().startswith('npm')
    assert not any('streamlit' in str(command).lower() for command in commands)
    assert not any('ollama' in str(command).lower() for command in commands)


def test_start_acknowledgement_is_versioned_and_not_saved_on_page_open(tmp_path):
    from ai_engine.video_chat.storage import VideoStore
    store = VideoStore(tmp_path)
    assert store.consent()['at'] is None and not list(tmp_path.iterdir())
    store.set_consent(Consents(microphone=True,voice_groq=True,cloud_ai=True,version=2))
    saved = store.consent()
    assert saved['version']==2 and saved['values']['version']==2
    assert saved['values']['cloud_ai'] and saved['values']['voice_groq']


def test_cloud_consent_is_independent_and_off_by_default():
    assert not Consents(microphone=True,voice_groq=True).cloud_ai
    assert Consents(cloud_ai=True).checked().cloud_ai
    assert VideoConfig().reply_model == 'gpt-6-luna'
    assert VideoConfig().reasoning_effort == 'none'
    with pytest.raises(ValueError):
        replace(VideoConfig(), reasoning_effort='high')


def test_luna_off_never_touches_account_or_network():
    def forbidden():
        raise AssertionError('Account must not be consulted for unconsented inference')
    async def run():
        dialogue = LunaDialogue(VideoConfig(),oauth_factory=forbidden)
        with pytest.raises(CloudReplyUnavailable):
            await anext(dialogue.stream('private words',history=[]))
        assert dialogue._http is None
        await dialogue.aclose()
    asyncio.run(run())


def test_luna_wire_is_none_streaming_private_small_and_excludes_media_memories():
    requests = []
    async def run():
        def handler(request):
            requests.append(json.loads(request.content))
            body = 'data: '+json.dumps({'type':'response.output_text.delta','delta':'Take one gentle breath. '})+'\n\n'
            body += 'data: '+json.dumps({'type':'response.completed','response':{}})+'\n\n'
            return httpx.Response(200,text=body,headers={'content-type':'text/event-stream'})
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler),trust_env=False)
        account = SimpleNamespace(config=SimpleNamespace(api_base_url='https://api.openai.com/v1'),refresh_access_token=lambda:'synthetic-token')
        dialogue = LunaDialogue(VideoConfig(),oauth_factory=lambda:account,http_client=client)
        assert await dialogue.context('how do i cope with stress',[]) == ''
        rows = [{'role':'user' if i%2==0 else 'assistant','text':f'History {i} '+('x'*900)} for i in range(10)]
        output = [part async for part in dialogue.stream('A small check-in',history=rows,context='PRIVATE_RETRIEVAL',summary='PRIVATE_SUMMARY',visual_hint='PRIVATE_CAMERA',twin_context='PRIVATE_TWIN',allow_cloud=lambda:True)]
        assert output == ['Take one gentle breath. ']
        assert len(requests) == 1
        body = requests[0]
        assert body['model']=='gpt-6-luna' and body['reasoning']=={'effort':'none'}
        assert body['store'] is False and body['stream'] is True
        assert 'temperature' not in body and 'max_tokens' not in body and 'max_output_tokens' not in body
        assert len(body['input']) == 5 and all(len(row['content'])<=500 for row in body['input'][:-1])
        payload = json.dumps(body)
        assert all(value not in payload for value in ['PRIVATE_RETRIEVAL','PRIVATE_SUMMARY','PRIVATE_CAMERA','PRIVATE_TWIN','History 0'])
        await dialogue.aclose()
        assert client.is_closed
    asyncio.run(run())


def test_cloud_revocation_before_http_blocks_upload():
    async def run():
        calls = []
        allowed = [True]
        def token():
            allowed[0] = False  # Revoke while token refresh was in progress.
            return 'synthetic-token'
        def handler(request):
            calls.append(1)
            return httpx.Response(500)
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        account = SimpleNamespace(config=SimpleNamespace(api_base_url='https://api.openai.com/v1'),refresh_access_token=token)
        dialogue = LunaDialogue(VideoConfig(),oauth_factory=lambda:account,http_client=client)
        with pytest.raises(Exception):
            await anext(dialogue.stream('private words',history=[],allow_cloud=lambda:allowed[0]))
        assert calls == []
        await dialogue.aclose()
    asyncio.run(run())


def test_cloud_consent_revoke_cancels_generation_and_queued_voice(tmp_path):
    async def scenario(session, registry):
        await session.update_consents(Consents(microphone=True,voice_groq=True,cloud_ai=True))
        session.launch_turn(text='A check-in',confidence=1)
        while not session.voice.audio:
            await asyncio.sleep(.01)
        old = session.task
        await session.update_consents(Consents(microphone=True,voice_groq=True,cloud_ai=False))
        assert old.cancelled() and not session.pending_audio and not session.playback
    run_session(tmp_path,scenario)


def test_luna_crisis_and_followup_never_touch_oauth_or_network(tmp_path):
    def forbidden():
        raise AssertionError('Crisis must bypass cloud inference')
    async def scenario(session, registry):
        registry.adapters.dialogue = LunaDialogue(session.config, oauth_factory=forbidden)
        session.consents = Consents(cloud_ai=True)
        for text in ['I want to end my life', 'hello']:
            await session.interrupt()
            session.launch_turn(text=text, confidence=1)
            await asyncio.wait_for(session.task, 3)
        assert session.crisis and session.provider == 'local safety response'
        assert registry.adapters.dialogue._http is None
        assert session.voice.audio and not session.summary()['twin_eligible']
    run_session(tmp_path, scenario)


def test_cloud_network_does_not_hold_stt_gate(tmp_path):
    async def scenario(session, registry):
        entered = asyncio.Event()
        async def waiting(*args,**kwargs):
            entered.set()
            await asyncio.sleep(5)
            yield 'unused'
        registry.adapters.dialogue.stream = waiting
        session.launch_turn(text='A check-in',confidence=1)
        await asyncio.wait_for(entered.wait(),1)
        await asyncio.wait_for(registry.adapters.cpu.acquire(),.1)
        registry.adapters.cpu.release()
        await session.interrupt()
    run_session(tmp_path,scenario)


@pytest.mark.parametrize('rate',[16000,44100,48000])
def test_worklet_mono_resampling_and_stereo_input(rate):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is needed for AudioWorklet unit verification')
    source = Path(__file__).resolve().parents[1]/'ai_engine/video_chat/web/pcm-worklet.js'
    script = r"""
const vm=require('vm'),fs=require('fs');let Processor,frames=[];
const rate=Number(process.argv[2]);
class Base{constructor(){this.port={postMessage:message=>frames.push({pcm:Array.from(new Int16Array(message.pcm)),rms:message.rms})};}}
vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),{AudioWorkletProcessor:Base,sampleRate:rate,currentTime:0,registerProcessor:(_name,p)=>Processor=p});
const p=new Processor();
for(let start=0;start<rate;start+=128){const n=Math.min(128,rate-start),left=new Float32Array(n),right=new Float32Array(n);
for(let i=0;i<n;i++)right[i]=Math.sin(2*Math.PI*440*(start+i)/rate)*.02;
p.process([[left,right]],[[new Float32Array(n)]]);}
const count=frames.reduce((n,f)=>n+f.pcm.length,0);
if(Math.abs(count-16000)>320||frames.some(f=>f.pcm.length!==320)||!frames.some(f=>f.rms>.005))process.exit(2);
"""
    subprocess.run([node,'-e',script,str(source),str(rate)],check=True,capture_output=True,timeout=10)
