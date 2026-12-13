"""Local application services shared by FastAPI and isolated tests."""
from __future__ import annotations

import os
import threading
from pathlib import Path


class AppServices:
    def __init__(self, root: Path):
        from ai_engine.chat.consent import ConsentStore
        from ai_engine.chat.notes import LocalNotesStore
        from backend.chat_runtime import HistoryStore
        from backend.local_settings import LocalSettingsStore

        self.data_dir = Path(root)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.consent = ConsentStore(self.data_dir / "consent.json")
        self.notes = LocalNotesStore(self.data_dir / "chat_notes.sqlite3")
        self.history = HistoryStore(self.data_dir / "chat_history.json")
        self.settings = LocalSettingsStore(self.data_dir / "provider_settings.json")
        self._life_map = None
        self._engine = None
        self._life_lock = threading.Lock()
        self._engine_lock = threading.Lock()
        self._oauth = None
        self._oauth_lock = threading.Lock()

    def consent_state(self):
        from ai_engine.chat.consent import ConsentState
        try:
            return self.consent.get("local")
        except Exception:
            return ConsentState(user_id="local")

    def life_map(self):
        with self._life_lock:
            if self._life_map is None:
                from ai_engine.life_map.service import LifeMapService
                self._life_map = LifeMapService(str(self.data_dir / "life_map.db"), user_id="local")
            return self._life_map

    def engine(self):
        with self._engine_lock:
            if self._engine is None:
                try:
                    from ai_engine.personalization.runtime import open_local_engine
                    self._engine = open_local_engine(str(self.data_dir / "personalization.db"), async_updates=False)
                except Exception:
                    self._engine = None
            return self._engine

    def oauth(self):
        with self._oauth_lock:
            if self._oauth is None:
                from ai_engine.llm.oauth import ChatGPTOAuthClient
                self._oauth = ChatGPTOAuthClient()
            return self._oauth

    def oauth_status(self):
        try:
            return self.oauth().status()
        except Exception:
            return {"provider": "chatgpt", "connected": False, "plan_access": False, "account": None}

    def install_legacy_aliases(self):
        """Temporary compatibility for existing tests of provider functions."""
        import backend.main as app
        app._consent = self.consent
        app._notes = self.notes
        app._life_map = self._life_map
        app._engine = self._engine
        app._oauth = self._oauth
