from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import asyncio
import threading
import time

import pytest

from ai_engine.llm import ChatRequest, LLMClient, LLMConfig, StreamDelta
from ai_engine.llm.providers.chatgpt_oauth import ChatGPTOAuthProvider
from ai_engine.chat.llm_bridge import ProviderLayerStreamingAdapter
from ai_engine.chat.providers import CancelledError
from ai_engine.chat_page import _needs_retrieval, _bounded_retriever


def test_gpt6_luna_none_effort_reaches_responses_body():
    config = LLMConfig.from_env({'LLM_CHATGPT_OAUTH_MODEL':'gpt-6-luna', 'LLM_CHATGPT_OAUTH_REASONING_EFFORT':'none'})
    provider = ChatGPTOAuthProvider.from_settings(config.provider_settings('chatgpt_oauth'))
    body = provider._body(ChatRequest(current_text='A test reflection.'), stream=True)
    assert body['model'] == 'gpt-6-luna'
    assert body['reasoning'] == {'effort':'none'}
    assert body['store'] is False and body['stream'] is True
    assert 'temperature' not in body and 'max_output_tokens' not in body


def test_unconfigured_reasoning_remains_provider_default():
    provider = ChatGPTOAuthProvider(model='account-visible-model')
    assert 'reasoning' not in provider._body(ChatRequest(current_text='A test reflection.'), stream=True)
    with pytest.raises(ValueError):
        ChatGPTOAuthProvider(reasoning_effort='make-it-fast')


def test_short_emotional_checkins_skip_cold_retrieval():
    assert not _needs_retrieval('hello, I am a bit sad today')
    assert not _needs_retrieval('I feel overwhelmed with work today')
    assert _needs_retrieval('What coping strategies might help?')
    assert _needs_retrieval('How can I work through these thoughts?')


def test_slow_optional_retrieval_cannot_hold_up_first_reply(monkeypatch):
    import ai_engine.chat_page as chat
    def slow(*args):
        time.sleep(.9)
        return SimpleNamespace(examples=[])
    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(chat, '_RETRIEVAL_WORKER', executor)
        retrieve = _bounded_retriever(SimpleNamespace(retrieve=slow))
        start = time.perf_counter()
        assert retrieve('A longer reflection') is None
        assert time.perf_counter()-start < .75


def test_retrieval_snippets_and_history_are_bounded(monkeypatch):
    import ai_engine.chat_page as chat
    seen = []
    def raw(text, history):
        seen.extend(history)
        return SimpleNamespace(examples=[SimpleNamespace(text='x'*5000)]*10)
    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(chat, '_RETRIEVAL_WORKER', executor)
        snippets = _bounded_retriever(SimpleNamespace(retrieve=raw))('A reflection', [('user words','reply words')])
    assert len(snippets) == 4 and all(len(item) == 600 for item in snippets)
    assert seen == [('user','user words'),('assistant','reply words')]


def test_bridge_stop_cancels_the_owning_event_loop_and_request_id():
    ready, cancelled = threading.Event(), threading.Event()
    class SlowProvider:
        async def stream_chat(self, request):
            try:
                yield StreamDelta('First safe sentence.', provider='fake', model='test-model')
                ready.set()
                await asyncio.sleep(10)
            finally:
                cancelled.set()
    client = LLMClient(LLMConfig(provider='fake', fallbacks=()), providers={'fake':SlowProvider()}, require_consent=False, cloud_allowed=True)
    bridge = ProviderLayerStreamingAdapter(client)
    def consume():
        try:
            list(bridge.stream([{'role':'user','content':'A test reflection'}], request_id='test-stop-id'))
        except CancelledError:
            pass
    worker = threading.Thread(target=consume, daemon=True)
    worker.start()
    assert ready.wait(3)
    start = time.perf_counter()
    bridge.cancel('test-stop-id')
    worker.join(2)
    assert not worker.is_alive()
    assert cancelled.is_set()
    assert time.perf_counter()-start < 2
    assert bridge.last_model == 'test-model'
