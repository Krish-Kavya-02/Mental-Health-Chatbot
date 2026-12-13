"""Loopback-only integrated FastAPI transport, with per-session capabilities."""
from __future__ import annotations
import asyncio
from contextlib import asynccontextmanager
import hmac
import json
import os
from pathlib import Path
import threading
import time
from urllib.parse import urlparse
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware
from .config import VideoConfig
from .protocol import Control, SaveSelection
from .realtime import Adapters, RealtimeSession
from .storage import VideoStore

WEB = Path(__file__).parent / 'web'


class Registry:
    def __init__(self, config, adapters=None):
        self.config = config
        self.adapters = adapters or Adapters(config)
        self.store = VideoStore(config.data_dir)
        self.sessions: dict[str, RealtimeSession] = {}
        self.lock = threading.RLock()

    def create(self, *, twin=None, notes=None):
        with self.lock:
            now = time.monotonic()
            expired = [sid for sid, item in self.sessions.items() if item.voice is None and now - item.touched > 1800]
            for sid in expired:
                self.sessions.pop(sid, None)
            if len(self.sessions) >= 16:
                raise RuntimeError('Too many private calls are open. Close an older Video Chat tab and retry.')
            session = RealtimeSession(self.config, self.adapters, self.store, twin=twin, notes=notes)
            self.sessions[session.id] = session
            return session

    def lookup(self, sid):
        with self.lock:
            return self.sessions.get(sid)


def valid_origin(origin: str | None, port: int):
    if not origin:
        return False
    parsed = urlparse(origin)
    allowed_ports = {port, 3000, 8501, 8504}
    configured = os.getenv('MINDMATE_WEB_ORIGIN', '')
    if configured:
        configured_port = urlparse(configured).port
        if configured_port:
            allowed_ports.add(configured_port)
    return parsed.scheme == 'http' and parsed.hostname in {'127.0.0.1', 'localhost', '::1'} and parsed.port in allowed_ports and parsed.path in {'', '/'}


def create_app(config: VideoConfig | None = None, *, registry=None, allow_fixtures=False):
    config = config or VideoConfig.from_env()
    registry = registry or Registry(config)

    @asynccontextmanager
    async def lifespan(app):
        yield
        for session in list(registry.sessions.values()):
            await session.interrupt(change_state=False)
        await registry.adapters.aclose()

    app = FastAPI(title='MindMate local video transport', docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.registry = registry
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=['localhost', '127.0.0.1', '[::1]'])
    app.mount('/assets', StaticFiles(directory=WEB), name='video-assets')

    @app.middleware('http')
    async def security(request, call_next):
        response = await call_next(request)
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Cache-Control'] = 'no-store' if request.url.path.startswith(('/api/', '/ui')) else 'public, max-age=3600'
        frame_origins = {'http://localhost:3000', 'http://127.0.0.1:3000', 'http://localhost:8501', 'http://127.0.0.1:8501', 'http://localhost:8504', 'http://127.0.0.1:8504'}
        configured_origin = os.getenv('MINDMATE_WEB_ORIGIN')
        if configured_origin:
            frame_origins.add(configured_origin.rstrip('/'))
        response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; connect-src 'self' ws://127.0.0.1:* ws://localhost:*; frame-ancestors " + ' '.join(sorted(frame_origins)) + "; object-src 'none'; base-uri 'none'"
        response.headers['Permissions-Policy'] = 'camera=(self), microphone=(self), fullscreen=(self)'
        return response

    @app.get('/_health')
    def health():
        return {'status': 'ok', 'version': 1}

    @app.get('/ui')
    def ui():
        origin = os.getenv('MINDMATE_WEB_ORIGIN', 'http://localhost:3000').rstrip('/')
        markup = (WEB / 'index.html').read_text(encoding='utf-8')
        routes = {
            'home': '/',
            'chat': '/chat',
            'video-chat': '/video',
            'journal': '/journal',
            'insights': '/insights',
            'twin': '/twin',
            'settings': '/settings',
        }
        for slug, path in routes.items():
            markup = markup.replace(f'http://localhost:8501/?nav={slug}', f'{origin}{path}')
        return HTMLResponse(markup)

    @app.get('/avatar')
    def avatar():
        path = config.avatar_path
        if not path.is_file():
            path = WEB / 'avatar' / 'companion.svg'
        return FileResponse(path)

    def authorized(request: Request, sid):
        session = registry.lookup(sid)
        token = request.headers.get('authorization', '').removeprefix('Bearer ')
        origin = request.headers.get('origin')
        if origin and not valid_origin(origin, config.port):
            raise HTTPException(403, 'Untrusted origin')
        if session is None or not token or not hmac.compare_digest(token, session.cap):
            raise HTTPException(403, 'Private session authorization required')
        return session

    @app.get('/api/{sid}/bootstrap')
    def bootstrap(sid: str, request: Request):
        session = authorized(request, sid)
        try:
            saved = registry.store.consent()
        except Exception:
            saved = {'values': session.consents.model_dump(), 'at': None}
        fixture = request.query_params.get('fixture', '') if allow_fixtures else ''
        from ai_engine.chat.stt import groq_configured
        return {'session_id': sid, 'snapshot': session.snapshot(), 'preferences': saved, 'vision_fps': config.vision_fps, 'low_resource': config.low_resource, 'fixture': fixture, 'app_origin': os.getenv('MINDMATE_WEB_ORIGIN', 'http://localhost:3000'), 'experimental': config.experimental, 'stt_provider': config.stt_provider, 'groq_model': config.groq_model, 'groq_configured': bool(registry.adapters.stt.configured) if hasattr(registry.adapters.stt, 'configured') else groq_configured(), 'reply_model': config.reply_model, 'reasoning_effort': config.reasoning_effort, 'reply_configured': bool(getattr(registry.adapters.dialogue, 'configured', False)), 'silence_ms': config.silence_ms, 'echo_tail_ms': config.echo_tail_ms}

    @app.post('/api/{sid}/save')
    def save(sid: str, request: Request, values: SaveSelection):
        session = authorized(request, sid)
        try:
            return session.save_selection(values.journal, values.twin)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(400, str(exc))
        except Exception:
            raise HTTPException(503, 'The selection could not be saved. Your call remains available for review.')

    @app.get('/api/{sid}/saved')
    def saved(sid: str, request: Request):
        session = authorized(request, sid)
        try:
            notes = [item.as_dict() for item in session.notes.list(limit=200) if item.title == 'Video check-in'] if session.notes else []
            return {'transcripts': registry.store.transcripts(), 'twin': session.twin.list(), 'journal': notes}
        except Exception:
            raise HTTPException(503, 'Saved check-ins are temporarily unavailable.')

    @app.delete('/api/{sid}/saved/{kind}/{item_id}')
    def delete(sid: str, kind: str, item_id: str, request: Request):
        session = authorized(request, sid)
        try:
            if kind == 'transcript':
                registry.store.delete_transcript(item_id)
            elif kind == 'twin':
                session.twin.delete(int(item_id))
            elif kind == 'journal' and session.notes:
                note = session.notes.get(int(item_id))
                if note is None or note.title != 'Video check-in':
                    raise ValueError('Unknown saved check-in')
                session.notes.delete(int(item_id))
            else:
                raise ValueError('Unknown saved item')
        except (ValueError, TypeError):
            raise HTTPException(400, 'Unknown saved check-in')
        return {'deleted': True}

    async def ws_authorize(ws, sid):
        session = registry.lookup(sid)
        protocols = ws.headers.get('sec-websocket-protocol', '').split(',')
        token = next((value.strip()[4:] for value in protocols if value.strip().startswith('cap.')), '')
        if session is None or not valid_origin(ws.headers.get('origin'), config.port) or not token or not hmac.compare_digest(token, session.cap):
            await ws.close(code=1008)
            return None
        await ws.accept(subprotocol='mindmate.v1')
        return session

    @app.websocket('/ws/voice/{sid}')
    async def voice(ws: WebSocket, sid: str):
        session = await ws_authorize(ws, sid)
        if session is None:
            return
        previous = session.voice
        if previous is not None:
            await session.interrupt(change_state=False)
            try:
                await previous.close(code=4001)
            except Exception:
                pass
        session.voice = ws
        await session.emit('session.sync', **session.snapshot())
        try:
            async with asyncio.timeout(7200):
                while True:
                    packet = await ws.receive()
                    if packet['type'] == 'websocket.disconnect':
                        break
                    if packet.get('bytes') is not None:
                        data = packet['bytes']
                        if len(data) > 6400 or len(data) % 2:
                            await session.error('AUDIO_FRAME', 'An invalid audio frame was ignored.')
                            continue
                        await session.audio(data)
                    elif packet.get('text') is not None:
                        if len(packet['text']) > 20_000:
                            await ws.close(code=1009)
                            break
                        try:
                            control = Control.model_validate_json(packet['text'])
                        except ValidationError:
                            await session.error('CONTROL_FORMAT', 'An unsupported control was ignored.')
                            continue
                        await session.control(control)
        except (WebSocketDisconnect, RuntimeError, asyncio.TimeoutError):
            pass
        finally:
            if session.voice is ws:
                await session.interrupt(change_state=False)
                session.voice = None
                if session.machine.state not in {'IDLE', 'ENDED', 'DEGRADED', 'LISTENING'}:
                    session.machine.move('DEGRADED')

    @app.websocket('/ws/vision/{sid}')
    async def vision(ws: WebSocket, sid: str):
        session = await ws_authorize(ws, sid)
        if session is None:
            return
        old = session.vision_socket
        if old:
            try:
                await old.close(code=4001)
            except Exception:
                pass
        session.vision_socket = ws
        last = 0.0
        pending = None
        async def process(jpeg):
            result = await session.process_vision(jpeg)
            if result is not None and session.consents.analysis and not session.crisis:
                try:
                    await ws.send_json({'type': 'signals', 'session_id': sid, 'turn_id': session.turn_id, 'payload': result})
                except Exception:
                    pass
        try:
            while True:
                packet = await ws.receive()
                if packet['type'] == 'websocket.disconnect':
                    break
                jpeg = packet.get('bytes')
                if not jpeg or len(jpeg) > 120_000 or time.monotonic() - last < 1 / config.vision_fps or (pending is not None and not pending.done()):
                    continue
                last = time.monotonic()
                pending = asyncio.create_task(process(jpeg))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            if pending is not None:
                pending.cancel()
            if session.vision_socket is ws:
                session.vision_socket = None
        # Voice is deliberately untouched by all vision failures.

    return app
