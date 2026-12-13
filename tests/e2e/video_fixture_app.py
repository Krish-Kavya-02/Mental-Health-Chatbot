"""Disposable local-only test host. Never imported by the production entry point."""
from __future__ import annotations
import asyncio
from dataclasses import replace
import io
import os
from pathlib import Path
from types import SimpleNamespace
import wave
import numpy as np
from ai_engine.chat.notes import LocalNotesStore
from ai_engine.personalization.store import PersonalizationStore
from ai_engine.video_chat.audio import ASRResult
from ai_engine.video_chat.config import VideoConfig
from ai_engine.video_chat.dialogue import LocalDialogue
from ai_engine.video_chat.realtime import Adapters
from ai_engine.video_chat.router import Registry, create_app
from ai_engine.video_chat.storage import TwinBridge


class FakeSTT:
    configured = True  # Synthetic key availability; no real Groq requests.
    calls = 0
    def transcribe(self, pcm):
        self.calls += 1
        return ASRResult('I have been feeling a bit stressed with my studies.', .94, 'en', backend='fixture')


class FakeTTS:
    def synthesize(self, text, rate=1):
        output = io.BytesIO()
        with wave.open(output, 'wb') as wav:
            wav.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
            samples = np.arange(36000) / 24000
            wav.writeframes((np.sin(2*np.pi*220*samples)*1800).astype('<i2').tobytes())
        return output.getvalue()


class FakeDialogue(LocalDialogue):
    configured = True
    provider_label = 'Synthetic voice fixture'
    def __init__(self, config):
        super().__init__(config)
        self.calls = 0
        self.cancelled = 0
    async def context(self, text, history):
        return ''
    async def stream(self, text, **kwargs):
        self.calls += 1
        try:
            for token in ("I'm glad you're sharing this with me. ", 'Study pressure can feel overwhelming. ', "Would you like to tell me more about what's been on your mind?"):
                await asyncio.sleep(.08)
                yield token
        finally:
            self.cancelled += 1


class FakeVision:
    def analyze(self, jpeg, **kwargs):
        return {'mood':'Calm','confidence':.75,'values':{'Happiness':.61,'Attention':.52,'Stress':.13,'Engagement':.48},'reason':'Fake test-only visual cues'}


def build(folder: Path, port=8504):
    config = replace(VideoConfig(), port=port, data_dir=folder, low_resource=False)
    adapters = Adapters(config, stt=FakeSTT(), tts=FakeTTS(), dialogue=FakeDialogue(config), vision=FakeVision())
    registry = Registry(config, adapters)
    app = create_app(config, registry=registry, allow_fixtures=True)
    notes = LocalNotesStore(folder / 'notes.sqlite3')
    store = PersonalizationStore(str(folder / 'twin.sqlite3'))
    store.ensure_user('fixture')
    engine = SimpleNamespace(store=store, user_id='fixture')
    @app.post('/fixture/session')
    def new_session():
        session = registry.create(twin=TwinBridge(engine), notes=notes)
        return {'id':session.id, 'cap':session.cap}
    @app.get('/fixture/stats/{sid}')
    def stats(sid: str):
        session=registry.lookup(sid)
        return {'state':session.machine.state,'crisis':session.crisis,'consents':session.consents.model_dump(),'llm_calls':getattr(adapters.dialogue,'calls',0),'stt_calls':getattr(adapters.stt,'calls',0),'turn_id':session.turn_id,'echo_blocked':session.echo_blocked,'metrics':session.metrics.payload() if session.metrics else {}}
    return app, registry


if __name__ == '__main__':
    import argparse
    import uvicorn
    parser=argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8504)
    args=parser.parse_args()
    app, _registry=build(args.data,args.port)
    uvicorn.run(app,host='127.0.0.1',port=args.port,access_log=False,log_level='warning',ws_max_size=128000,ws_max_queue=2)
