"""SQLite persistence for consented Life Map records."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional, Sequence

from .models import LifeEvent, PatternResult


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class LifeMapStore:
    """Thread-safe store. Deletes invalidate dependent derived records."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @contextmanager
    def _cursor(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            conn = self._connect()
            try:
                cursor = conn.cursor()
                yield cursor
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._cursor() as cur:
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS journal_entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    entry_date TEXT NOT NULL,
                    feeling TEXT,
                    source TEXT NOT NULL DEFAULT 'manual',
                    source_note_id INTEGER,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(user_id, source, source_note_id)
                );
                CREATE INDEX IF NOT EXISTS idx_journal_user_date
                    ON journal_entries(user_id, entry_date, id);
                CREATE TABLE IF NOT EXISTS life_consent (
                    user_id TEXT PRIMARY KEY,
                    granted INTEGER NOT NULL DEFAULT 0,
                    granted_at TEXT,
                    revoked_at TEXT
                );
                CREATE TABLE IF NOT EXISTS life_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    mood_score REAL,
                    is_crisis INTEGER NOT NULL DEFAULT 0,
                    valid INTEGER NOT NULL DEFAULT 1
                );
                CREATE INDEX IF NOT EXISTS idx_life_messages_user_time
                    ON life_messages(user_id, created_at);
                CREATE TABLE IF NOT EXISTS life_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    message_id INTEGER,
                    event_type TEXT NOT NULL,
                    description TEXT NOT NULL,
                    event_date TEXT,
                    deadline TEXT,
                    relationship TEXT,
                    concern TEXT,
                    evidence TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    observed_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    deleted_at TEXT,
                    FOREIGN KEY(message_id) REFERENCES life_messages(id) ON DELETE SET NULL
                );
                CREATE INDEX IF NOT EXISTS idx_life_events_user_date
                    ON life_events(user_id, event_date, deadline);
                CREATE TABLE IF NOT EXISTS life_mood_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    score REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    is_crisis INTEGER NOT NULL DEFAULT 0,
                    valid INTEGER NOT NULL DEFAULT 1
                );
                CREATE INDEX IF NOT EXISTS idx_life_mood_user_time
                    ON life_mood_samples(user_id, created_at);
                CREATE TABLE IF NOT EXISTS life_patterns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    feature TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    correlation REAL,
                    p_value REAL,
                    q_value REAL,
                    ci_low REAL,
                    ci_high REAL,
                    n_samples INTEGER NOT NULL,
                    n_exposed INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    source_event_ids_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    invalidated_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_life_patterns_user_status
                    ON life_patterns(user_id, status, created_at);
                CREATE TABLE IF NOT EXISTS life_followups (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    event_id INTEGER NOT NULL,
                    due_at TEXT NOT NULL,
                    question TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    last_notified_at TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(event_id) REFERENCES life_events(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_life_followups_due
                    ON life_followups(user_id, status, due_at);
                CREATE TABLE IF NOT EXISTS life_derived_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    cache_key TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    source_event_ids_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    invalidated_at TEXT
                );
                """
            )

    def create_journal_entry(self, user_id: str, *, title: str, body: str, entry_date: str, feeling: Optional[str], source: str = 'manual', source_note_id: Optional[int] = None) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self._cursor() as cur:
            cur.execute('''INSERT INTO journal_entries(user_id,title,body,entry_date,feeling,source,source_note_id,created_at,updated_at)
                VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(user_id,source,source_note_id) DO NOTHING''',
                (user_id,title,body,entry_date,feeling,source,source_note_id,now,now))
            if cur.rowcount:
                row = cur.execute('SELECT * FROM journal_entries WHERE id=? AND user_id=?',(cur.lastrowid,user_id)).fetchone()
            else:
                row = cur.execute('SELECT * FROM journal_entries WHERE user_id=? AND source=? AND source_note_id=?',(user_id,source,source_note_id)).fetchone()
            return dict(row)

    def get_journal_entry(self, user_id: str, entry_id: int) -> Optional[Dict[str, Any]]:
        with self._cursor() as cur:
            row = cur.execute('SELECT * FROM journal_entries WHERE user_id=? AND id=?',(user_id,int(entry_id))).fetchone()
            return dict(row) if row else None

    def journal_entries(self, user_id: str, *, query: str = '', since: Optional[str] = None, until: Optional[str] = None, feeling: Optional[str] = None, limit: Optional[int] = 10, offset: int = 0) -> Dict[str, Any]:
        clauses, args = ['user_id=?'], [user_id]
        if query:
            needle = '%'+query.replace('\\','\\\\').replace('%','\\%').replace('_','\\_')+'%'
            clauses.append("(title LIKE ? ESCAPE '\\' OR body LIKE ? ESCAPE '\\')")
            args += [needle,needle]
        for column, operator, value in [('entry_date','>=',since),('entry_date','<=',until),('feeling','=',feeling)]:
            if value is not None:
                clauses.append(f'{column}{operator}?')
                args.append(value)
        where = ' AND '.join(clauses)
        with self._cursor() as cur:
            cur.execute('BEGIN')
            count = int(cur.execute(f'SELECT COUNT(*) FROM journal_entries WHERE {where}',args).fetchone()[0])
            sql = f'SELECT * FROM journal_entries WHERE {where} ORDER BY entry_date DESC, updated_at DESC, id DESC'
            page_args = list(args)
            if limit is not None:
                sql += ' LIMIT ? OFFSET ?'
                page_args += [max(1,min(int(limit),100)),max(0,int(offset))]
            rows = [dict(row) for row in cur.execute(sql,page_args).fetchall()]
        return {'count':count,'entries':rows}

    def update_journal_entry(self, user_id: str, entry_id: int, *, title: str, body: str, entry_date: str, feeling: Optional[str], expected_updated_at: str) -> bool:
        with self._cursor() as cur:
            cur.execute('''UPDATE journal_entries SET title=?,body=?,entry_date=?,feeling=?,updated_at=?
                WHERE user_id=? AND id=? AND updated_at=?''',(title,body,entry_date,feeling,datetime.now(timezone.utc).isoformat(),user_id,int(entry_id),expected_updated_at))
            return cur.rowcount > 0

    def delete_journal_entry(self, user_id: str, entry_id: int, expected_updated_at: str) -> bool:
        with self._cursor() as cur:
            cur.execute('DELETE FROM journal_entries WHERE user_id=? AND id=? AND updated_at=?',(user_id,int(entry_id),expected_updated_at))
            return cur.rowcount > 0

    def consent(self, user_id: str) -> bool:
        with self._cursor() as cur:
            row = cur.execute("SELECT granted FROM life_consent WHERE user_id = ?", (user_id,)).fetchone()
        return bool(row and row["granted"])

    def set_consent(self, user_id: str, granted: bool) -> None:
        with self._cursor() as cur:
            cur.execute(
                """INSERT INTO life_consent(user_id, granted, granted_at, revoked_at)
                   VALUES(?, ?, ?, ?)
                   ON CONFLICT(user_id) DO UPDATE SET granted=excluded.granted,
                   granted_at=excluded.granted_at, revoked_at=excluded.revoked_at""",
                (user_id, int(bool(granted)), _now() if granted else None, None if granted else _now()),
            )

    def add_message(self, user_id: str, message: str, mood_score: Optional[float], is_crisis: bool, created_at: Optional[str] = None) -> int:
        with self._cursor() as cur:
            cur.execute("INSERT INTO life_messages(user_id, message, created_at, mood_score, is_crisis) VALUES(?, ?, ?, ?, ?)", (user_id, message, created_at or _now(), mood_score, int(bool(is_crisis))))
            return int(cur.lastrowid)

    def add_mood_sample(self, user_id: str, score: float, is_crisis: bool = False, created_at: Optional[str] = None) -> int:
        with self._cursor() as cur:
            cur.execute("INSERT INTO life_mood_samples(user_id, score, created_at, is_crisis) VALUES(?, ?, ?, ?)", (user_id, float(score), created_at or _now(), int(bool(is_crisis))))
            return int(cur.lastrowid)

    def add_event(self, user_id: str, event: LifeEvent, message_id: Optional[int] = None) -> int:
        with self._cursor() as cur:
            cur.execute(
                """INSERT INTO life_events(user_id, message_id, event_type, description, event_date,
                   deadline, relationship, concern, evidence, confidence, observed_at, status)
                   VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (user_id, message_id, event.event_type, event.description, event.event_date, event.deadline, event.relationship, event.concern, event.evidence, float(event.confidence), event.observed_at or _now(), event.status),
            )
            return int(cur.lastrowid)

    def list_events(self, user_id: str, include_deleted: bool = False, limit: int = 200) -> List[Dict[str, Any]]:
        query = "SELECT * FROM life_events WHERE user_id = ?"
        args: List[Any] = [user_id]
        if not include_deleted:
            query += " AND status != 'deleted'"
        query += " ORDER BY COALESCE(event_date, deadline, observed_at) ASC, id ASC LIMIT ?"
        args.append(max(1, min(int(limit), 1000)))
        with self._cursor() as cur:
            return [dict(row) for row in cur.execute(query, args).fetchall()]

    def list_mood_samples(self, user_id: str, limit: int = 500) -> List[Dict[str, Any]]:
        with self._cursor() as cur:
            rows = cur.execute("SELECT * FROM life_mood_samples WHERE user_id = ? AND valid = 1 ORDER BY created_at ASC LIMIT ?", (user_id, max(1, min(int(limit), 5000)))).fetchall()
            return [dict(row) for row in rows]

    def save_patterns(self, user_id: str, patterns: Sequence[PatternResult]) -> None:
        with self._cursor() as cur:
            cur.execute("UPDATE life_patterns SET invalidated_at = COALESCE(invalidated_at, ?) WHERE user_id = ? AND invalidated_at IS NULL", (_now(), user_id))
            for pattern in patterns:
                cur.execute(
                    """INSERT INTO life_patterns(user_id, feature, event_type, correlation, p_value,
                       q_value, ci_low, ci_high, n_samples, n_exposed, status, explanation,
                       source_event_ids_json, created_at) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (user_id, pattern.feature, pattern.event_type, pattern.correlation, pattern.p_value, pattern.q_value, pattern.ci_low, pattern.ci_high, pattern.n_samples, pattern.n_exposed, pattern.status, pattern.explanation, json.dumps(pattern.source_event_ids), _now()),
                )

    def list_patterns(self, user_id: str, include_invalidated: bool = False) -> List[Dict[str, Any]]:
        query = "SELECT * FROM life_patterns WHERE user_id = ?"
        args: List[Any] = [user_id]
        if not include_invalidated:
            query += " AND invalidated_at IS NULL"
        query += " ORDER BY created_at DESC, id DESC"
        with self._cursor() as cur:
            rows = [dict(row) for row in cur.execute(query, args).fetchall()]
        for row in rows:
            try:
                row["source_event_ids"] = json.loads(row.pop("source_event_ids_json"))
            except (TypeError, ValueError):
                row["source_event_ids"] = []
        return rows

    def schedule_followup(self, user_id: str, event_id: int, due_at: str, question: str) -> int:
        with self._cursor() as cur:
            existing = cur.execute("SELECT id FROM life_followups WHERE user_id = ? AND event_id = ? AND status = 'pending'", (user_id, event_id)).fetchone()
            if existing:
                return int(existing["id"])
            cur.execute("INSERT INTO life_followups(user_id, event_id, due_at, question, created_at) VALUES(?, ?, ?, ?, ?)", (user_id, event_id, due_at, question, _now()))
            return int(cur.lastrowid)

    def due_followups(self, user_id: str, now: str, limit: int = 20) -> List[Dict[str, Any]]:
        with self._cursor() as cur:
            rows = cur.execute("""SELECT f.*, e.description, e.event_type, e.status AS event_status
                FROM life_followups f JOIN life_events e ON e.id=f.event_id
                WHERE f.user_id=? AND f.status='pending' AND f.due_at <= ? AND e.status != 'deleted'
                ORDER BY f.due_at ASC LIMIT ?""", (user_id, now, max(1, min(int(limit), 100)))).fetchall()
            return [dict(row) for row in rows]

    def mark_followup_notified(self, user_id: str, followup_id: int, when: Optional[str] = None) -> bool:
        with self._cursor() as cur:
            cur.execute("UPDATE life_followups SET status='notified', last_notified_at=? WHERE id=? AND user_id=? AND status='pending'", (when or _now(), followup_id, user_id))
            return cur.rowcount > 0

    def delete_event(self, user_id: str, event_id: int) -> bool:
        with self._cursor() as cur:
            row = cur.execute("SELECT id FROM life_events WHERE id=? AND user_id=? AND status != 'deleted'", (event_id, user_id)).fetchone()
            if not row:
                return False
            now = _now()
            cur.execute("UPDATE life_events SET status='deleted', deleted_at=? WHERE id=? AND user_id=?", (now, event_id, user_id))
            cur.execute("UPDATE life_followups SET status='cancelled' WHERE event_id=? AND user_id=?", (event_id, user_id))
            rows = cur.execute("SELECT id, source_event_ids_json FROM life_patterns WHERE user_id=? AND invalidated_at IS NULL", (user_id,)).fetchall()
            for pattern in rows:
                try:
                    ids = json.loads(pattern["source_event_ids_json"])
                except (TypeError, ValueError):
                    ids = []
                if event_id in ids:
                    cur.execute("UPDATE life_patterns SET invalidated_at=? WHERE id=?", (now, pattern["id"]))
            cache_rows = cur.execute("SELECT id, source_event_ids_json FROM life_derived_cache WHERE user_id=? AND invalidated_at IS NULL", (user_id,)).fetchall()
            for cache in cache_rows:
                try:
                    cache_ids = json.loads(cache["source_event_ids_json"])
                except (TypeError, ValueError):
                    cache_ids = []
                if event_id in cache_ids:
                    cur.execute("UPDATE life_derived_cache SET invalidated_at=? WHERE id=?", (now, cache["id"]))
            return True

    def update_event(self, user_id: str, event_id: int, *, description: str, event_date: Optional[str], deadline: Optional[str], relationship: Optional[str], concern: Optional[str]) -> bool:
        with self._cursor() as cur:
            cur.execute("""UPDATE life_events SET description=?, event_date=?, deadline=?,
                relationship=?, concern=?, confidence=MIN(confidence, 1.0), status='active'
                WHERE id=? AND user_id=? AND status != 'deleted'""", (description, event_date or None, deadline or None, relationship or None, concern or None, event_id, user_id))
            return cur.rowcount > 0

    def invalidate_event_derivatives(self, user_id: str, event_id: int) -> None:
        now = _now()
        with self._cursor() as cur:
            cur.execute("UPDATE life_followups SET status='cancelled' WHERE user_id=? AND event_id=? AND status='pending'", (user_id,event_id))
            rows = cur.execute("SELECT id, source_event_ids_json FROM life_patterns WHERE user_id=? AND invalidated_at IS NULL", (user_id,)).fetchall()
            for row in rows:
                try:
                    ids = json.loads(row["source_event_ids_json"])
                except (TypeError, ValueError):
                    ids = []
                if event_id in ids:
                    cur.execute("UPDATE life_patterns SET invalidated_at=? WHERE id=?", (now, row["id"]))
            cache_rows = cur.execute("SELECT id, source_event_ids_json FROM life_derived_cache WHERE user_id=? AND invalidated_at IS NULL", (user_id,)).fetchall()
            for row in cache_rows:
                try:
                    ids = json.loads(row["source_event_ids_json"])
                except (TypeError, ValueError):
                    ids = []
                if event_id in ids:
                    cur.execute("UPDATE life_derived_cache SET invalidated_at=? WHERE id=?", (now, row["id"]))

    def cache(self, user_id: str, key: str, payload: Any, source_event_ids: Sequence[int]) -> None:
        with self._cursor() as cur:
            cur.execute("INSERT INTO life_derived_cache(user_id, cache_key, payload_json, source_event_ids_json, created_at) VALUES(?, ?, ?, ?, ?)", (user_id, key, json.dumps(payload, ensure_ascii=False), json.dumps(list(source_event_ids)), _now()))
