"""Explicitly opt-in OAuth latency smoke test; prints metadata, never content.

Runs one tiny non-personal request against the real configured OAuth provider,
with no fallback provider. Use only after signing in and granting cloud consent.
"""
import argparse
import asyncio
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv
load_dotenv(ROOT / 'ai_engine/.env')
from ai_engine.chat.consent import ConsentStore
from ai_engine.llm import ChatRequest, LLMConfig, StreamDelta, StreamDone
from ai_engine.llm.oauth import ChatGPTOAuthClient
from ai_engine.llm.providers.chatgpt_oauth import ChatGPTOAuthProvider


async def verify():
    if not ConsentStore(ROOT/'ai_engine/data/consent.json').get('local').cloud_ai:
        raise RuntimeError('Cloud reply consent is required')
    prefs = LLMConfig.from_env().provider_settings('chatgpt_oauth')
    client = ChatGPTOAuthClient()
    provider = ChatGPTOAuthProvider(
        base_url=client.config.api_base_url,
        model_resolver=lambda: client.choose_model(prefs.model),
        token_provider=client.refresh_access_token,
        reasoning_effort=prefs.reasoning_effort,
        timeout=20,
    )
    start = time.perf_counter()
    first = None
    chars = 0
    model = None
    completed = False
    async with asyncio.timeout(30):
        async for event in provider.stream_chat(ChatRequest(
            messages=({'role':'system','content':'You are a supportive companion. Reply in one short sentence, no diagnosis or medical claims.'},
                      {'role':'user','content':'Please offer one simple calming thought.'}),
            consent_granted=True,
        )):
            if isinstance(event, StreamDelta) and event.delta:
                first = first or time.perf_counter()
                chars += len(event.delta)
                model = event.model
            elif isinstance(event, StreamDone) and event.finish_reason == 'stop':
                completed = True
    assert completed and chars, 'No completed real provider output'
    print('live_provider=chatgpt_oauth')
    print('model=' + str(model))
    print('reasoning_effort=' + str(prefs.reasoning_effort))
    print('first_text_ms=' + str(round((first-start)*1000)))
    print('total_ms=' + str(round((time.perf_counter()-start)*1000)))
    print('completed=true; fallback=false; message_content_logged=false')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--live', action='store_true', help='Send one tiny real OAuth request (may use plan allowance)')
    if not parser.parse_args().live:
        parser.error('This is a real provider call. Pass --live explicitly.')
    try:
        asyncio.run(verify())
    except Exception as error:
        # Do not expose transport payloads or token-bearing error strings.
        print('live_smoke_failed=' + type(error).__name__)
        sys.exit(1)
