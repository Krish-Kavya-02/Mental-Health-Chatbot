"""Explicit, reviewable text persistence. Runtime never persists raw media."""
from __future__ import annotations
import json
from pathlib import Path
import threading
from .protocol import Consents, timestamp


class VideoStore:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.lock = threading.RLock()

    def _read(self, name, default):
        path = self.folder / name
        if not path.exists():
            return default
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            # Do not overwrite unreadable user data silently.
            raise RuntimeError('Saved video preferences could not be read. The call can continue without saving.')

    def _write(self, name, data):
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / name
        temp = path.with_suffix('.tmp')
        try:
            temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)

    def consent(self):
        with self.lock:
            return self._read('consent.json', {'values': Consents().model_dump(), 'at': None})

    def set_consent(self, values: Consents):
        with self.lock:
            self._write('consent.json', {'values': values.model_dump(), 'at': timestamp(), 'version': values.version})

    def save_transcript(self, sid: str, messages: list[dict]):
        with self.lock:
            data = self._read('transcripts.json', [])
            data = [item for item in data if item['id'] != sid]
            data.append({'id': sid, 'at': timestamp(), 'messages': messages})
            self._write('transcripts.json', data[-50:])

    def transcripts(self):
        with self.lock:
            return self._read('transcripts.json', [])

    def delete_transcript(self, sid: str):
        with self.lock:
            self._write('transcripts.json', [item for item in self._read('transcripts.json', []) if item['id'] != sid])


class TwinBridge:
    """Read/write only reviewed summary events; never begin an experimental turn.

    Numeric strategy rewards are not inferred from a video call. Existing Twin
    memory can use these user-reviewed summaries as optional context. They can
    be individually deleted without pretending to reverse unrelated learning.
    """
    def __init__(self, engine=None):
        self.engine = engine

    def list(self):
        if self.engine is None:
            return []
        return self.engine.store.load_twin_events(self.engine.user_id, limit=None, event_type='video_summary')

    def read(self):
        return '\n'.join(str(item['payload'].get('summary', ''))[:400] for item in self.list()[-3:])

    def save(self, sid: str, summary: str, cues: dict | None = None):
        if self.engine is None:
            raise RuntimeError('The Digital Twin is unavailable. You can save the summary to your journal instead.')
        return self.engine.store.record_twin_event(self.engine.user_id, 'video_summary', {'source_session': sid, 'summary': summary, 'cue_summary': cues or {}, 'consent_version': 1})

    def delete(self, event_id: int):
        if self.engine is None:
            return False
        return self.engine.store.delete_video_summary(self.engine.user_id, event_id)
