"""Local SQLite CRUD for user-authored notes."""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional


@dataclass(frozen=True)
class Note:
    id: int
    title: str
    body: str
    created_at: str
    updated_at: str

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "title": self.title,
            "body": self.body,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    to_dict = as_dict


class LocalNotesStore:
    """A deliberately small, local-only note database."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(self.path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        self._connection.commit()

    def create(self, title: str, body: str = "") -> Note:
        now = _now()
        with self._lock:
            cursor = self._connection.execute(
                "INSERT INTO notes(title, body, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (str(title or "").strip(), str(body or ""), now, now),
            )
            self._connection.commit()
            return self.get(int(cursor.lastrowid))  # type: ignore[return-value]

    add = create
    create_note = create

    def get(self, note_id: int) -> Optional[Note]:
        with self._lock:
            row = self._connection.execute("SELECT * FROM notes WHERE id = ?", (int(note_id),)).fetchone()
        return _note(row)

    get_note = get

    def list(self, *, limit: int = 100, query: Optional[str] = None) -> List[Note]:
        limit = max(1, min(int(limit), 1000))
        with self._lock:
            if query:
                needle = f"%{query}%"
                rows = self._connection.execute(
                    "SELECT * FROM notes WHERE title LIKE ? OR body LIKE ? "
                    "ORDER BY updated_at DESC, id DESC LIMIT ?",
                    (needle, needle, limit),
                ).fetchall()
            else:
                rows = self._connection.execute(
                    "SELECT * FROM notes ORDER BY updated_at DESC, id DESC LIMIT ?", (limit,)
                ).fetchall()
        return [item for item in (_note(row) for row in rows) if item is not None]

    def list_by_title(self, title: str) -> List[Note]:
        """Filter reviewed video saves in SQL, not after a general-notes limit."""
        with self._lock:
            rows = self._connection.execute('SELECT * FROM notes WHERE title=? ORDER BY updated_at DESC,id DESC',(title,)).fetchall()
        return [note for row in rows if (note := _note(row)) is not None]

    all = list
    list_notes = list

    def update(
        self,
        note_id: int,
        title: Optional[str] = None,
        body: Optional[str] = None,
    ) -> Optional[Note]:
        current = self.get(note_id)
        if current is None:
            return None
        next_title = current.title if title is None else str(title).strip()
        next_body = current.body if body is None else str(body)
        with self._lock:
            self._connection.execute(
                "UPDATE notes SET title = ?, body = ?, updated_at = ? WHERE id = ?",
                (next_title, next_body, _now(), int(note_id)),
            )
            self._connection.commit()
        return self.get(note_id)

    edit = update
    update_note = update

    def delete(self, note_id: int) -> bool:
        with self._lock:
            cursor = self._connection.execute("DELETE FROM notes WHERE id = ?", (int(note_id),))
            self._connection.commit()
            return cursor.rowcount > 0

    def delete_if_unchanged(self, note_id: int, *, title: str, updated_at: str) -> bool:
        with self._lock:
            cursor = self._connection.execute('DELETE FROM notes WHERE id=? AND title=? AND updated_at=?',(int(note_id),title,updated_at))
            self._connection.commit()
            return cursor.rowcount > 0

    remove = delete
    delete_note = delete

    def clear(self) -> None:
        with self._lock:
            self._connection.execute("DELETE FROM notes")
            self._connection.commit()

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> "LocalNotesStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


NotesStore = LocalNotesStore
NoteStore = LocalNotesStore


def _note(row: Optional[sqlite3.Row]) -> Optional[Note]:
    if row is None:
        return None
    return Note(
        id=int(row["id"]),
        title=str(row["title"]),
        body=str(row["body"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


__all__ = ["LocalNotesStore", "Note", "NoteStore", "NotesStore"]
