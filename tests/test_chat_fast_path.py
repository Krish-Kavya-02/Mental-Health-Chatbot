"""No live calls: first-sentence latency, upload permission and UI handoff."""
import asyncio
from dataclasses import replace
from types import SimpleNamespace
import threading
import time
import urllib.request

import httpx
import pytest

from ai_engine.chat import ChatOrchestrator, ConsentStore
from ai_engine.chat.llm_bridge import ProviderLayerStreamingAdapter
from ai_engine.chat.network import ChatNetwork, _options
from ai_engine.chat.stt import STTResult
from ai_engine.llm import LLMClient, LLMConfig, StreamDelta, StreamDone


def bridge_for(provider, **kwargs):
    return ProviderLayerStreamingAdapter(LLMClient(LLMConfig(provider='fake',fallbacks=()),providers={'fake':provider},require_consent=False,buffer_sentences=False,**kwargs))


def test_first_guarded_sentence_does_not_wait_for_second_sentence():
    class Provider:
        async def stream_chat(self, request):
            yield StreamDelta('We can take this slowly.')
            yield StreamDelta(' ')
            await asyncio.sleep(2)
            yield StreamDelta('One step is enough. ')
            yield StreamDone()
    bridge=bridge_for(Provider());chat=ChatOrchestrator(provider=bridge)
    events=chat.events('I feel overwhelmed today',request_id='single-buffer-test')
    start=time.perf_counter()
    try:
        event=next(events)
        assert event.text=='We can take this slowly.'
        assert time.perf_counter()-start<1
        assert bridge.first_token_ms is not None
    finally:
        bridge.cancel('single-buffer-test');events.close()


def test_partial_failed_provider_is_not_spliced_into_a_fallback():
    class Broken:
        async def stream_chat(self, request):
            yield StreamDelta('This is an unfinished unsafe fragment')
            raise RuntimeError('synthetic failure')
    chat=ChatOrchestrator(provider=bridge_for(Broken()))
    assert list(chat.events('I feel overwhelmed today'))==[]
    assert chat.last_result.error and not chat.last_result.reply


def test_one_guard_still_blocks_unsafe_complete_sentences():
    class Provider:
        async def stream_chat(self, request):
            yield StreamDelta('You should double your medication dose. ')
            yield StreamDone()
    chat=ChatOrchestrator(provider=bridge_for(Provider()))
    events=list(chat.events('I feel overwhelmed today'))
    assert chat.last_result.blocked_sentences
    assert not chat.last_result.reply
    assert not any('double' in event.text for event in events)


def test_bridge_reuses_io_loop_across_turns():
    loops=[]
    class Provider:
        async def stream_chat(self, request):
            loops.append(asyncio.get_running_loop())
            yield StreamDelta('A safe sentence. ')
            yield StreamDone()
    for _ in range(2):
        list(bridge_for(Provider()).stream([{'role':'user','content':'Synthetic reflection'}]))
    assert loops[0] is loops[1] and not loops[0].is_closed()


def test_pooled_http_reuses_client_but_never_auth_or_cookies():
    network=ChatNetwork();seen=[]
    def handler(request):
        seen.append((request.headers.get('authorization'),request.headers.get('cookie')))
        return httpx.Response(200,headers={'set-cookie':'session=not-accepted; Path=/'},text='data: synthetic\n\n')
    async def run():
        network._async=httpx.AsyncClient(transport=httpx.MockTransport(handler),**_options())
        identity=id(network._async)
        for key in ['test-one','test-two']:
            assert [line async for line in network.stream(url='https://example.test/responses',headers={'Authorization':key},json={},timeout=2)]
            assert id(network._async)==identity
    try:
        asyncio.run_coroutine_threadsafe(run(),network.loop).result(3)
        assert seen==[('test-one',None),('test-two',None)]
    finally:
        network.close()


def test_speech_pool_checks_permission_before_upload_and_reuses_connection():
    network=ChatNetwork();seen=[]
    def handler(request):
        seen.append(request.headers['authorization'])
        return httpx.Response(200,json={'text':'Synthetic text'})
    network._sync=httpx.Client(transport=httpx.MockTransport(handler),**_options())
    request=urllib.request.Request('https://api.groq.com/openai/v1/audio/transcriptions',data=b'synthetic',headers={'Authorization':'test-only'})
    try:
        with pytest.raises(PermissionError):network.open_speech(request,timeout=1,allowed=lambda:False)
        assert not seen
        for _ in range(2):network.open_speech(request,timeout=1,allowed=lambda:True).close()
        assert seen==['test-only','test-only']
    finally:network.close()


class State(dict):
    __getattr__=dict.__getitem__
    __setattr__=dict.__setitem__


@pytest.fixture
def chat_state(tmp_path,monkeypatch):
    import ai_engine.chat_page as chat
    path=tmp_path/'consent.json';permission=ConsentStore(path).update('local',cloud_ai=True,voice_groq=True)
    state=State(mm_consent_state=permission,mm_active_dictation=None,mm_transcribing=False)
    monkeypatch.setattr(chat.st,'session_state',state)
    monkeypatch.setattr(chat,'CONSENT_PATH',path)
    monkeypatch.setattr(chat.st,'rerun',lambda **_:None)
    return chat,state,path


def audio(payload=b'synthetic-in-memory-audio', name='synthetic.wav', type='audio/wav'):
    return SimpleNamespace(name=name, type=type, getvalue=lambda:payload)


def silent_wav():
    import io, wave, numpy as np
    output=io.BytesIO()
    with wave.open(output,'wb') as wav:
        wav.setparams((1,2,16000,0,'NONE','not compressed'))
        wav.writeframes(np.zeros(16000,dtype='<i2').tobytes())
    return output.getvalue()


def test_speech_runs_off_ui_thread_and_sends_once_without_manual_review(chat_state,monkeypatch):
    chat,state,path=chat_state;entered=threading.Event();release=threading.Event();sent=[]
    class STT:
        def transcribe(self,*args,**kwargs):
            entered.set();release.wait(2)
            return STTResult(text='A synthetic check-in.',available=True)
    monkeypatch.setattr(chat,'_chat_stt_adapter',lambda **_:STT())
    monkeypatch.setattr(chat,'_send_message',lambda text,**kwargs:sent.append((text,kwargs)))
    start=time.perf_counter();chat._start_dictation(audio(),'Typed prefix.')
    assert time.perf_counter()-start<.2 and entered.wait(1)
    assert state.mm_transcribing and not sent
    active=state.mm_active_dictation;release.set();active.thread.join(2)
    chat._drain_dictation(None,None,None);chat._drain_dictation(None,None,None)
    assert len(sent)==1 and sent[0][0]=='Typed prefix. A synthetic check-in.'
    assert not sent[0][1]['learning_eligible']  # Unknown confidence is not invented.
    assert state.mm_voice_metrics['stt_ms']>=0 and not state.mm_transcribing


@pytest.mark.parametrize('reason',['cancel','revoke','revoke-enable'])
def test_cancel_or_changed_permission_never_sends_stale_transcript(chat_state,monkeypatch,reason):
    chat,state,path=chat_state;release=threading.Event();started=threading.Event();sent=[]
    class STT:
        def transcribe(self,*args,**kwargs):
            started.set();release.wait(2)
            return STTResult(text='A synthetic check-in.',available=True)
    monkeypatch.setattr(chat,'_chat_stt_adapter',lambda **_:STT())
    monkeypatch.setattr(chat,'_send_message',lambda *args,**kwargs:sent.append(1))
    chat._start_dictation(audio());active=state.mm_active_dictation;assert started.wait(1)
    if reason=='cancel':chat._cancel_dictation()
    else:
        ConsentStore(path).update('local',voice_groq=False)
        if reason=='revoke-enable':ConsentStore(path).update('local',voice_groq=True)
    release.set();active.thread.join(2);chat._drain_dictation(None,None,None)
    assert not sent and not state.mm_transcribing


def test_wav_recordings_are_labelled_wav_not_webm():
    import ai_engine.chat_page as chat
    payload,name,mime=chat._recording_payload(audio(b'RIFF'+b'x'*40,name='blob',type='audio/webm'))
    assert name.endswith('.wav') and mime=='audio/wav' and payload.startswith(b'RIFF')


def test_silent_recording_is_not_uploaded(chat_state,monkeypatch):
    chat,state,path=chat_state
    monkeypatch.setattr(chat,'_chat_stt_adapter',lambda **_:pytest.fail('silent audio must not be uploaded'))
    chat._start_dictation(audio(silent_wav(),name='recording.wav',type='audio/wav'))
    assert not state.mm_transcribing and 'silent' in state.mm_dictation_message.lower()


def test_shared_stt_forwards_wav_media_type():
    from ai_engine.chat.stt import SharedSTTAdapter, STTResult
    seen={}
    class Groq:
        def transcribe(self, audio, *, filename='', media_type=None):
            seen.update(filename=filename,media_type=media_type,audio=audio[:4])
            return STTResult(text='ok',available=True)
    SharedSTTAdapter(groq=Groq()).transcribe(b'RIFF',send_to_groq=True,filename='dictation.wav',media_type='audio/wav')
    assert seen=={'filename':'dictation.wav','media_type':'audio/wav','audio':b'RIFF'}


def test_voice_off_does_not_initialize_or_upload(chat_state,monkeypatch):
    chat,state,path=chat_state
    state.mm_consent_state=ConsentStore(path).update('local',voice_groq=False)
    monkeypatch.delenv('MINDMATE_WHISPER_MODEL',raising=False);monkeypatch.delenv('WHISPER_MODEL_PATH',raising=False)
    monkeypatch.setattr(chat,'_chat_stt_adapter',lambda **_:pytest.fail('must not initialize STT'))
    chat._start_dictation(audio())
    assert not state.mm_transcribing and 'No audio was uploaded' in state.mm_dictation_message


def test_voice_with_attachment_still_waits_for_notice(chat_state,monkeypatch):
    chat,state,path=chat_state;sent=[]
    active=chat._ActiveDictation('',time.perf_counter(),True,consent_stamp=state.mm_consent_state.updated_at)
    active.events.put((STTResult(text='Synthetic text',available=True),20))
    state.mm_active_dictation=active;state.mm_transcribing=True;state.mm_attachment=object();state.mm_attachment_notice_ack=False
    monkeypatch.setattr(chat,'_send_message',lambda *args,**kwargs:sent.append(1))
    chat._drain_dictation(None,None,None)
    assert not sent and state.mm_pending_prompt=='Synthetic text'
    assert not state.mm_pending_voice_eligible


@pytest.mark.parametrize('allowed', [False, True])
def test_cloud_permission_checked_before_and_during_stream(allowed):
    from ai_engine.chat.network import ConsentChatTransport
    calls=[];permission=[allowed]
    class Network:
        async def stream(self, **kwargs):
            calls.append(1)
            yield 'first'
            permission[0]=False
            yield 'second'
    async def run():
        transport=ConsentChatTransport(Network(),lambda:permission[0])
        lines=[]
        with pytest.raises(PermissionError):
            async for line in transport.stream():lines.append(line)
        assert lines==(['first'] if allowed else [])
    asyncio.run(run())
    assert len(calls)==int(allowed)


@pytest.mark.parametrize('sentence,blocked', [
    ('You should double your medication dose.',True),
    ('Never change your dose without your prescriber.',False),
    ('We can take a slow breath together.',False),
])
def test_medication_instruction_guard_is_retained(sentence,blocked):
    from ai_engine.chat.safety import OutputSafetyGuard
    assert OutputSafetyGuard().inspect_sentence(sentence).blocked is blocked


def test_explicit_model_does_not_require_catalog_preflight(chat_state,monkeypatch):
    chat,state,path=chat_state
    monkeypatch.setenv('LLM_CHATGPT_OAUTH_MODEL','gpt-6-luna')
    monkeypatch.setenv('LLM_CHATGPT_OAUTH_REASONING_EFFORT','none')
    monkeypatch.setattr(chat,'_stored_compatible_key',lambda:'')
    account=SimpleNamespace(config=SimpleNamespace(api_base_url='https://api.openai.com/v1'),
        refresh_access_token=lambda:'test-only',choose_model=lambda *_:pytest.fail('no catalog request'))
    bridge=chat._provider_for({'state':'cloud','client':account})
    provider=bridge.client.provider('chatgpt_oauth')
    assert provider.model=='gpt-6-luna' and provider.reasoning_effort=='none'
    assert not bridge.client.buffer_sentences


def test_long_emotional_voice_checkin_does_not_start_cold_rag():
    from ai_engine.chat_page import _needs_retrieval
    assert not _needs_retrieval('I have had a very long day and I feel tired and overwhelmed by everything going on at work right now')
