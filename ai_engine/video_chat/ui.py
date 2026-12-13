"""The existing Streamlit Video Chat route hosts the realtime media feature."""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import socket
import threading
import time
import streamlit as st
from .config import VideoConfig
from .router import Registry, create_app
from .storage import TwinBridge


@st.cache_resource(show_spinner=False)
def backend():
    import uvicorn
    config = VideoConfig.from_env()
    # Video replies use saved Luna OAuth; never launch/load Ollama here.
    # Do not take over another app's port. Each backend owns its registry and
    # capability keys, so an unrelated local service can never impersonate it.
    for port in (config.port, config.port + 2, config.port + 3):
        probe = socket.socket()
        try:
            probe.bind(('127.0.0.1', port))
            config = replace(config, port=port)
            break
        except OSError:
            continue
        finally:
            probe.close()
    else:
        raise RuntimeError('No private video transport port is available.')
    registry = Registry(config)
    app = create_app(config, registry=registry)
    server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=config.port, log_level='warning', access_log=False, ws_max_size=128_000, ws_max_queue=2, timeout_keep_alive=10))
    thread = threading.Thread(target=server.run, name='mindmate-local-video', daemon=True)
    thread.start()
    for _ in range(80):
        if server.started:
            return registry, server
        if not thread.is_alive():
            break
        time.sleep(.1)
    raise RuntimeError('The local media transport did not start. Text Chat remains available.')


def render_video_page(*, engine=None):
    try:
        from ai_engine.chat.notes import LocalNotesStore
        registry, _server = backend()
        session = st.session_state.get('mm_realtime_video')
        if session is None or registry.lookup(session.id) is None or session.machine.state == 'ENDED':
            notes = LocalNotesStore(Path(__file__).resolve().parents[1] / 'data' / 'chat_notes.sqlite3')
            session = registry.create(twin=TwinBridge(engine), notes=notes)
            st.session_state.mm_realtime_video = session
        # The capability is in the URL fragment: never sent in HTTP access logs
        # or Referer headers, and never placed in Streamlit query parameters.
        url = f'http://localhost:{registry.config.port}/ui?session_id={session.id}#cap={session.cap}'
        with st.container(key='mm_video_page'):
            st.iframe(url, height=1000, tab_index=0)
    except Exception:
        st.error('The private Video Chat service could not start. Refresh the page or restart MindMate. Your text Chat and other pages are still available.')
        st.caption('Setup: python -m pip install -r ai_engine/requirements.txt')


def render_saved_checkins(engine=None):
    """Reviewed saves are reachable from the existing Journal and My Twin."""
    from ai_engine.chat.notes import LocalNotesStore
    path = Path(__file__).resolve().parents[1] / 'data' / 'chat_notes.sqlite3'
    with st.expander('Saved video check-ins', expanded=False):
        if path.exists():
            with LocalNotesStore(path) as notes:
                saved = [note for note in notes.list(limit=200) if note.title == 'Video check-in']
                for note in saved:
                    st.write(note.body)
                    if st.button('Delete journal check-in', key=f'video-note-delete-{note.id}'):
                        notes.delete(note.id)
                        st.rerun()
                if not saved:
                    st.caption('No video summary has been saved to your journal.')
        bridge = TwinBridge(engine)
        for event in bridge.list():
            st.caption('User-reviewed Twin memory · not a clinical conclusion')
            st.write(event['payload'].get('summary', ''))
            if st.button('Delete Twin check-in', key=f'video-twin-delete-{event["id"]}'):
                bridge.delete(event['id'])
                st.rerun()
