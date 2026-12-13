"""Groq-only Video STT. All HTTP/key responses are synthetic, not live Groq."""
import io
import json
import math
from dataclasses import replace
import urllib.error
import wave
import pytest
from ai_engine.chat import stt
from ai_engine.video_chat.audio import ConsentSpeechRouter, SpeechUnavailable
from ai_engine.video_chat.config import VideoConfig
from ai_engine.video_chat.protocol import Consents
from tests.test_video_realtime import tone

SPEECH = tone(200)


def make_router(response=None, *, failure=None, key='fake-groq-test-key', on_upload=None):
    requests = []
    def opener(request, **kwargs):
        requests.append(request)
        if on_upload:
            on_upload()
        if failure:
            raise failure
        data = response if response is not None else {'text':'test words','language':'hindi','segments':[{'avg_logprob':-.2,'no_speech_prob':.02}]}
        return io.BytesIO(json.dumps(data).encode())
    def factory(**kwargs):
        return stt.GroqWhisperAdapter(api_key=key, opener=opener, **kwargs)
    return ConsentSpeechRouter(VideoConfig(), groq_factory=factory), requests


def test_groq_only_but_off_without_explicit_consent():
    assert VideoConfig().stt_provider == 'groq'
    assert not Consents(microphone=True).voice_groq
    assert not Consents(microphone=False,voice_groq=True).checked().voice_groq
    router, requests = make_router()
    with pytest.raises(SpeechUnavailable) as error:
        router.transcribe(bytes(640))
    assert error.value.code == 'GROQ_CONSENT_REQUIRED' and requests == []
    assert not hasattr(router, 'local')


def test_groq_receives_valid_in_memory_wav_and_accuracy_model():
    router, requests = make_router()
    result = router.transcribe(SPEECH, allow_groq=lambda:True)
    assert result.backend == 'groq-whisper' and result.language == 'hindi'
    assert result.confidence == pytest.approx(math.exp(-.2))
    assert len(requests) == 1
    request = requests[0]
    assert request.full_url == stt.GROQ_TRANSCRIPTION_URL
    assert request.get_header('User-agent').startswith('MindMate/')
    assert b'whisper-large-v3' in request.data and b'verbose_json' in request.data
    assert b'filename="video-checkin.wav"' in request.data
    offset = request.data.index(b'RIFF'); end = request.data.index(b'\r\n--', offset)
    with wave.open(io.BytesIO(request.data[offset:end])) as wav:
        assert wav.getframerate() == 16000 and wav.getnchannels() == 1 and wav.getsampwidth() == 2
        assert wav.getnframes() > 0
    assert b'name="language"' not in request.data  # Auto-detect multilingual speech.


def test_missing_key_never_uploads_or_falls_back_even_with_environment_key(monkeypatch):
    monkeypatch.setenv('GROQ_API_KEY', 'do-not-use-real-environment')
    router, requests = make_router(key='')
    with pytest.raises(SpeechUnavailable) as error:
        router.transcribe(SPEECH, allow_groq=lambda:True)
    assert requests == [] and error.value.code == 'GROQ_KEY_MISSING'
    assert 'Settings' in str(error.value) and 'do-not-use' not in str(error.value)


@pytest.mark.parametrize('status,code', [(401,'GROQ_AUTH'), (403,'GROQ_FORBIDDEN'), (429,'GROQ_RATE_LIMIT'), (400,'GROQ_REQUEST'), (404,'GROQ_REQUEST'), (413,'GROQ_REQUEST'), (422,'GROQ_REQUEST'), (500,'GROQ_UNAVAILABLE'), (503,'GROQ_UNAVAILABLE')])
def test_http_failures_are_actionable_never_retried_or_leaked(status, code):
    body = io.BytesIO(b'sensitive provider body with fake-secret')
    failure = urllib.error.HTTPError(stt.GROQ_TRANSCRIPTION_URL, status, 'fake-secret', {}, body)
    router, requests = make_router(failure=failure)
    with pytest.raises(SpeechUnavailable) as error:
        router.transcribe(SPEECH, allow_groq=lambda:True)
    assert error.value.code == code and len(requests) == 1
    assert 'fake-secret' not in str(error.value) and body.closed
    assert not hasattr(router, 'local')


@pytest.mark.parametrize('failure', [urllib.error.URLError('fake-secret'), TimeoutError('fake-secret')])
def test_network_failure_is_specific_and_does_not_leak(failure):
    router, requests = make_router(failure=failure)
    with pytest.raises(SpeechUnavailable) as error:
        router.transcribe(SPEECH, allow_groq=lambda:True)
    assert error.value.code == 'GROQ_NETWORK' and len(requests) == 1
    assert 'fake-secret' not in str(error.value)


def test_revocation_is_rechecked_immediately_before_upload():
    router, requests = make_router()
    checks = []
    def allowed():
        checks.append(1)
        return len(checks) == 1
    with pytest.raises(SpeechUnavailable) as error:
        router.transcribe(SPEECH, allow_groq=allowed)
    assert not requests and error.value.code == 'GROQ_CONSENT_REQUIRED'


def test_revocation_while_http_is_in_flight_discards_transcript():
    allowed = [True]
    router, requests = make_router(on_upload=lambda:allowed.__setitem__(0, False))
    with pytest.raises(SpeechUnavailable) as error:
        router.transcribe(SPEECH, allow_groq=lambda:allowed[0])
    assert len(requests) == 1 and error.value.code == 'GROQ_CONSENT_REQUIRED'


def test_unknown_groq_confidence_is_not_fabricated():
    router, _ = make_router({'text':'clear words','language':'english'})
    result = router.transcribe(SPEECH, allow_groq=lambda:True)
    assert result.confidence is None and result.backend == 'groq-whisper'


@pytest.mark.parametrize('response', [{}, {'text':''}, {'text':'silence hallucination','segments':[{'avg_logprob':-.1,'no_speech_prob':.99}]}])
def test_empty_or_silent_response_is_not_a_user_turn(response):
    router, requests = make_router(response)
    with pytest.raises(SpeechUnavailable) as error:
        router.transcribe(SPEECH, allow_groq=lambda:True)
    assert error.value.code == 'NO_SPEECH' and len(requests) == 1


@pytest.mark.parametrize('text', [
    'Thank you. Thank you for watching.',
    'Thanks for watching.',
    'Please subscribe',
    'Thank you. Thank you.',
    'Thank you again',
    'Thank you again.',
    'Thanks again',
    'Thank you so much',
    'Thank you',
])
def test_whisper_outro_hallucinations_are_not_user_turns(text):
    router, requests = make_router({'text':text,'language':'en','segments':[{'text':text,'avg_logprob':-.05,'no_speech_prob':.1}]})
    with pytest.raises(SpeechUnavailable) as error:
        router.transcribe(SPEECH, allow_groq=lambda:True)
    assert error.value.code == 'NO_SPEECH' and len(requests) == 1
    assert 'watching' not in str(error.value).lower() and text not in str(error.value)


def test_real_speech_is_kept_when_whisper_appends_an_outro():
    router, _ = make_router({'text':'I have been feeling stressed. Thank you for watching.',
        'segments':[{'text':'I have been feeling stressed.','avg_logprob':-.1,'no_speech_prob':.05},
                    {'text':'Thank you for watching.','avg_logprob':-.2,'no_speech_prob':.2}]})
    result = router.transcribe(SPEECH, allow_groq=lambda:True)
    assert result.text == 'I have been feeling stressed.' and 'watching' not in result.text


def test_thank_you_again_appended_to_real_speech_is_stripped():
    router, _ = make_router({'text':'I have been feeling stressed. Thank you again.',
        'segments':[{'text':'I have been feeling stressed.','avg_logprob':-.1,'no_speech_prob':.05},
                    {'text':'Thank you again.','avg_logprob':-.2,'no_speech_prob':.2}]})
    assert router.transcribe(SPEECH, allow_groq=lambda:True).text == 'I have been feeling stressed.'


def test_thanks_inside_a_real_sentence_is_kept():
    router, _ = make_router({'text':'I wanted to say thank you for sitting with me today.',
        'segments':[{'text':'I wanted to say thank you for sitting with me today.','avg_logprob':-.1,'no_speech_prob':.05}]})
    assert 'sitting with me' in router.transcribe(SPEECH, allow_groq=lambda:True).text


def test_near_silent_audio_is_not_uploaded_to_groq():
    router, requests = make_router()
    with pytest.raises(SpeechUnavailable) as error:
        router.transcribe(bytes(3200), allow_groq=lambda:True)
    assert error.value.code == 'NO_SPEECH' and requests == []


@pytest.mark.parametrize('pcm', [b'', b'1', bytes(16000*2*21)], ids=['empty','odd-bytes','oversized'])
def test_invalid_audio_never_uploads(pcm):
    router, requests = make_router()
    with pytest.raises(SpeechUnavailable) as error:
        router.transcribe(pcm, allow_groq=lambda:True)
    assert error.value.code == 'AUDIO_FRAME' and requests == []


def test_retired_local_override_cannot_enable_local_stt(monkeypatch):
    monkeypatch.setenv('MINDMATE_VIDEO_STT_PROVIDER', 'local')
    monkeypatch.setenv('MINDMATE_WHISPER_MODEL', 'old-local-whisper')
    monkeypatch.setenv('GROQ_STT_MODEL', 'whisper-large-v3-turbo')
    monkeypatch.delenv('MINDMATE_VIDEO_GROQ_MODEL', raising=False)
    config = VideoConfig.from_env()
    assert config.stt_provider == 'groq' and config.groq_model == 'whisper-large-v3'
    assert not hasattr(config, 'whisper_path')
    with pytest.raises(ValueError):
        replace(config, stt_provider='local')


@pytest.mark.parametrize('endpoint',['http://api.groq.com/openai/v1/audio/transcriptions','https://api.groq.com:444/transcribe','https://user:pass@api.groq.com/transcribe','https://api.groq.com.evil.example/transcribe'])
def test_groq_disallows_untrusted_destinations(endpoint):
    with pytest.raises(ValueError):
        stt.GroqWhisperAdapter(api_key='fake', endpoint=endpoint)


def test_redirect_cannot_forward_audio_or_key_to_another_host():
    guard = stt._GroqRedirectGuard()
    with pytest.raises(ValueError):
        guard.redirect_request(None, None, 307, 'redirect', {}, 'https://unexpected.example/upload')


def test_connection_check_is_explicit_get_without_audio():
    requests = []
    response = io.BytesIO(json.dumps({'data':[{'id':'whisper-large-v3'}]}).encode())
    def opener(request, **kwargs):
        requests.append(request)
        return response
    adapter = stt.GroqWhisperAdapter(api_key='fake', model='whisper-large-v3', opener=opener)
    assert requests == []
    result = adapter.check_connection()
    assert result.ok and 'No audio was sent' in result.message
    assert response.closed and len(requests) == 1
    assert requests[0].method == 'GET' and requests[0].data is None
    assert requests[0].full_url == 'https://api.groq.com/openai/v1/models'


def test_connection_check_rejects_missing_key_without_request():
    requests = []
    adapter = stt.GroqWhisperAdapter(api_key='', opener=lambda *args, **kwargs: requests.append(args))
    assert not adapter.check_connection().ok and requests == []


def test_connection_check_rejects_missing_model():
    adapter = stt.GroqWhisperAdapter(api_key='fake', opener=lambda *args, **kwargs: io.BytesIO(b'{"data":[]}'))
    assert not adapter.check_connection().ok


def test_connection_check_surfaces_auth_failure_safely():
    def opener(*args, **kwargs):
        raise urllib.error.HTTPError(stt.GROQ_TRANSCRIPTION_URL, 401, 'fake-secret', {}, io.BytesIO(b'fake-secret'))
    result = stt.GroqWhisperAdapter(api_key='fake', opener=opener).check_connection()
    assert not result.ok and 'API key' in result.message and 'fake-secret' not in result.message


def test_explicit_setup_never_downloads_whisper(tmp_path, monkeypatch):
    import sys
    import scripts.setup_video_chat as setup
    models = tmp_path / 'models'
    downloads = []
    def fake_download(url, target):
        downloads.append((url, target))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b'synthetic setup artifact')
    monkeypatch.setattr(setup, 'ROOT', tmp_path)
    monkeypatch.setattr(setup, 'MODELS', models)
    monkeypatch.setattr(setup, 'download', fake_download)
    monkeypatch.setattr(sys, 'argv', ['setup_video_chat.py', '--download'])
    setup.main()
    assert len(downloads) == 4  # Three Piper assets and one face model.
    assert all('whisper' not in url.lower() and 'whisper' not in str(path.relative_to(models)).lower() for url, path in downloads)
    assert (models / 'download-manifest.json').is_file()


def test_settings_connection_test_never_runs_on_view_and_never_prefills(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from ai_engine.chat import groq_settings
    calls = []
    monkeypatch.setattr(groq_settings, 'groq_configured', lambda:True)
    class FakeAdapter:
        def __init__(self, **kwargs):
            pass
        def check_connection(self):
            calls.append(1)
            return stt.GroqConnectionResult(True, 'Synthetic connection verified; no audio was sent.')
    monkeypatch.setattr(groq_settings, 'GroqWhisperAdapter', FakeAdapter)
    app = AppTest.from_string('from ai_engine.chat.groq_settings import render_groq_settings\nrender_groq_settings(as_expander=False)').run()
    assert not app.exception and not calls
    assert app.text_input[0].value == ''
    next(button for button in app.button if button.label == 'Test Groq connection').click().run()
    assert not app.exception and calls == [1]
    assert 'Synthetic connection verified' in app.success[0].value
