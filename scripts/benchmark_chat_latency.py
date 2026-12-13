"""Opt-in synthetic Chat timing. No user messages, audio files or secrets logged."""
from __future__ import annotations
import argparse
import asyncio
import io
import json
from pathlib import Path
import sys
import time
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def benchmark(args):
    from dotenv import load_dotenv
    load_dotenv(ROOT/'ai_engine/.env')
    from ai_engine.chat.stt import SharedSTTAdapter
    from ai_engine.chat.llm_bridge import ProviderLayerStreamingAdapter
    from ai_engine.chat.orchestration import ChatOrchestrator
    from ai_engine.llm import LLMClient, LLMConfig
    from ai_engine.llm.oauth import ChatGPTOAuthClient
    from ai_engine.llm.providers.chatgpt_oauth import ChatGPTOAuthProvider
    from ai_engine.video_chat.config import VideoConfig
    from ai_engine.video_chat.audio import LocalPiper
    # Synthetic, nonpersonal speech, generated only in memory. Explicit flags
    # authorize these test uploads independently of the real user's settings.
    wav = LocalPiper(VideoConfig()).synthesize('Please offer a simple calming thought.')
    with wave.open(io.BytesIO(wav)) as source:
        import numpy as np
        from scipy.signal import resample_poly
        rate=source.getframerate();samples=np.frombuffer(source.readframes(source.getnframes()),dtype='<i2')
        pcm=resample_poly(samples.astype(np.float32),16000,rate).astype('<i2').tobytes()
    output=io.BytesIO()
    with wave.open(output,'wb') as dest:
        dest.setparams((1,2,16000,0,'NONE','not compressed'));dest.writeframes(pcm)
    audio=output.getvalue()
    account=ChatGPTOAuthClient();config=LLMConfig.from_env();prefs=config.provider_settings('chatgpt_oauth')
    rows=[]
    for index in range(args.runs):
        if args.mode=='after':
            from ai_engine.chat.network import chat_transport, chat_stt_adapter
            adapter=chat_stt_adapter()
            transport=chat_transport()
        else:
            adapter=SharedSTTAdapter();transport=None
        start=time.perf_counter()
        result=adapter.transcribe(audio,send_to_groq=True,filename='synthetic.wav')
        stt_ms=(time.perf_counter()-start)*1000
        if not result.text:raise RuntimeError('SYNTHETIC_STT_FAILED')
        provider=ChatGPTOAuthProvider(base_url=account.config.api_base_url,
            model=prefs.model if args.mode=='after' else '',
            model_resolver=lambda:account.choose_model(prefs.model),token_provider=account.refresh_access_token,
            reasoning_effort=prefs.reasoning_effort,transport=transport,timeout=20)
        options={'buffer_sentences':False} if args.mode=='after' else {}
        # Explicitly no alternate provider: an unavailable real request is not a speed success.
        from dataclasses import replace
        client=LLMClient(replace(config,provider='chatgpt_oauth',fallbacks=()),providers={'chatgpt_oauth':provider},require_consent=False,cloud_allowed=True,**options)
        bridge=ProviderLayerStreamingAdapter(client)
        orchestrator=ChatOrchestrator(provider=bridge,system_prompt='You are a supportive companion, not a therapist. Start with a short sentence under ten words, then one or two concise sentences. Never diagnose or invent resources.')
        first=None
        for event in orchestrator.events(result.text):
            if event.text and first is None:first=time.perf_counter()
        total=(time.perf_counter()-start)*1000
        if orchestrator.last_result.error or not first or bridge.fallback_used or bridge.last_provider!='chatgpt_oauth':
            raise RuntimeError('SYNTHETIC_REPLY_FAILED')
        rows.append({'run':index+1,'stt_ms':round(stt_ms,2),'first_safe_sentence_from_audio_ms':round((first-start)*1000,2),
                     'reply_first_safe_sentence_ms':round((first-start)*1000-stt_ms,2),'total_ms':round(total,2),
                     'provider_first_token_ms':getattr(bridge,'first_token_ms',None),'model':bridge.last_model,
                     'reasoning_effort':prefs.reasoning_effort,'stt_model':adapter.groq.model,'fallback':bridge.fallback_used})
        print(json.dumps(rows[-1]),flush=True)
    report={'mode':args.mode,'runs':rows,'scope':'Real synthetic 16 kHz speech → Groq → Chat orchestrator/safety → Luna. No browser upload/rerun, real microphone or physical device timing. Explicit test upload permission; real user voice consent is not changed.','content_logged':False}
    target=ROOT/f'artifacts/chat/FAST_CHAT_{args.mode.upper()}.json'
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live',action='store_true',required=True)
    parser.add_argument('--allow-groq',action='store_true',required=True)
    parser.add_argument('--allow-luna',action='store_true',required=True)
    parser.add_argument('--mode',choices=['before','after'],required=True)
    parser.add_argument('--runs',type=int,choices=range(1,4),default=2)
    try:benchmark(parser.parse_args())
    except Exception as exc:
        print('benchmark_failed='+type(exc).__name__,flush=True)
        raise SystemExit(1)
