"""Explicit real Groq + Luna + Piper test using synthetic, nonpersonal speech.

python scripts/benchmark_video_luna.py --live --allow-groq --allow-luna --runs 2
No physical mic/speaker test. No audio, transcripts, credentials or replies logged.
"""
from __future__ import annotations
import argparse
import asyncio
import io
import json
from pathlib import Path
import sys
import time
import tempfile
import wave
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


async def benchmark(runs):
    import numpy as np
    from scipy.signal import resample_poly
    from ai_engine.chat.stt import groq_configured
    from ai_engine.video_chat.audio import LocalPiper
    from ai_engine.video_chat.config import VideoConfig
    from ai_engine.video_chat.protocol import Consents, Control
    from ai_engine.video_chat.realtime import Adapters, RealtimeSession
    from ai_engine.video_chat.storage import VideoStore
    config = VideoConfig.from_env()
    if not groq_configured():
        raise RuntimeError('GROQ_KEY_MISSING')
    tts = LocalPiper(config)
    phrase = 'I have been feeling a little stressed with my studies.'
    started = time.perf_counter()
    wav = await asyncio.to_thread(tts.synthesize, phrase)
    prepare_ms = round((time.perf_counter()-started)*1000, 2)
    with wave.open(io.BytesIO(wav)) as source:
        rate = source.getframerate()
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype='<i2').astype(np.float32)
    pcm = resample_poly(samples,16000,rate).astype('<i2').tobytes()
    adapters = Adapters(config, tts=tts)
    rows = []
    class Capture:
        audio_bytes = 0
        async def send_json(self, event):
            pass
        async def send_bytes(self, data):
            self.audio_bytes += len(data)
    try:
        with tempfile.TemporaryDirectory(prefix='mindmate-luna-live-') as directory:
            for index in range(runs):
                session = RealtimeSession(config, adapters, VideoStore(Path(directory)))
                capture = Capture();session.voice = capture
                await session.control(Control(type='session.start', voice='piper', consents=Consents(microphone=True,voice_groq=True,cloud_ai=True)))
                session.launch_turn(pcm=pcm, endpoint_delay_ms=config.silence_ms)
                await asyncio.wait_for(session.task, 45)
                user = next((row for row in session.history if row['role']=='user'), {})
                row = {'run':index+1, **session.metrics.payload(), 'provider':session.provider,
                       'model':config.reply_model, 'reasoning_effort':config.reasoning_effort,
                       'stt_model':config.groq_model, 'stt_confidence':user.get('confidence'),
                       'input_nonempty':bool(user.get('text')), 'audio_bytes':capture.audio_bytes,
                       'error_code':session.last_error, 'physical_playback_ms':None}
                rows.append(row)
                print(json.dumps(row), flush=True)
                await session.end()
    finally:
        await adapters.aclose()
    values = [row['first_tts_chunk_ms'] for row in rows if row.get('first_tts_chunk_ms') and not row['error_code']]
    report = {'runs':rows, 'source_piper_prepare_ms':prepare_ms,
              'successful_runs':len(values), 'first_server_audio_p50_ms':float(np.median(values)) if values else None,
              'under_one_second_observed':bool(values) and all(value<1000 for value in values),
              'scope':'Real Groq STT, saved Luna OAuth/none and local Piper; synthetic speech only. Piper warmed by input preparation. Endpoint pause is simulated at the configured duration and INCLUDED. No physical playback measurement or accuracy claim.',
              'content_logged':False}
    out = ROOT/'artifacts/video-chat/LUNA_VOICE_BENCHMARK.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2), encoding='utf-8')
    if len(values) != runs:
        raise RuntimeError('LIVE_PIPELINE_NOT_COMPLETED')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live',action='store_true',required=True)
    parser.add_argument('--allow-groq',action='store_true',required=True,help='Authorize synthetic speech upload to Groq')
    parser.add_argument('--allow-luna',action='store_true',required=True,help='Authorize synthetic recognized text and plan usage with Luna')
    parser.add_argument('--runs',type=int,default=2,choices=range(1,4))
    args = parser.parse_args()
    from dotenv import load_dotenv
    load_dotenv(ROOT/'ai_engine/.env')
    try:
        asyncio.run(benchmark(args.runs))
    except Exception as exc:
        print('live_test_failed='+type(exc).__name__,flush=True)  # No provider bodies/secrets.
        raise SystemExit(1)


if __name__=='__main__':
    main()
