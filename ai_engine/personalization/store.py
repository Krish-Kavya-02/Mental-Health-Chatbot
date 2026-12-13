"""SQLite persistence for per-user personalization statistics."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

from .strategies import STRATEGY_IDS
from .thompson import PRIOR_ALPHA, PRIOR_BETA

DEFAULT_USER_ID = "local"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class PersonalizationStore:
    """Thread-safe SQLite store. Missing/corrupt DB operations raise to the engine."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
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
                cur = conn.cursor()
                yield cur
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS strategy_stats (
                    user_id TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    alpha REAL NOT NULL,
                    beta REAL NOT NULL,
                    n INTEGER NOT NULL DEFAULT 0,
                    n_positive INTEGER NOT NULL DEFAULT 0,
                    sum_delta REAL NOT NULL DEFAULT 0,
                    last_updated TEXT NOT NULL,
                    PRIMARY KEY (user_id, strategy)
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS pending_turns (
                    user_id TEXT PRIMARY KEY,
                    strategy TEXT NOT NULL,
                    mood_before REAL NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    mood_before REAL,
                    mood_after REAL,
                    mood_delta REAL,
                    reward INTEGER,
                    was_crisis INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS mood_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    score REAL NOT NULL,
                    snippet TEXT,
                    strategy TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_mood_samples_user "
                "ON mood_samples (user_id, id)"
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS twin_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_twin_events_user "
                "ON twin_events (user_id, id)"
            )
            columns = {
                row[1] for row in cur.execute("PRAGMA table_info(pending_turns)").fetchall()
            }
            if "twin_payload" not in columns:
                cur.execute("ALTER TABLE pending_turns ADD COLUMN twin_payload TEXT")
            if "twin_snapshot" not in columns:
                cur.execute("ALTER TABLE pending_turns ADD COLUMN twin_snapshot TEXT")

    def ensure_user(self, user_id: str) -> None:
        uid = user_id or DEFAULT_USER_ID
        with self._cursor() as cur:
            cur.execute(
                "INSERT OR IGNORE INTO users (user_id, created_at) VALUES (?, ?)",
                (uid, _utc_now()),
            )
            for sid in STRATEGY_IDS:
                cur.execute(
                    """
                    INSERT OR IGNORE INTO strategy_stats
                        (user_id, strategy, alpha, beta, n, n_positive, sum_delta, last_updated)
                    VALUES (?, ?, ?, ?, 0, 0, 0, ?)
                    """,
                    (uid, sid, PRIOR_ALPHA, PRIOR_BETA, _utc_now()),
                )

    def load_stats(self, user_id: str) -> List[Dict[str, Any]]:
        self.ensure_user(user_id)
        with self._cursor() as cur:
            cur.execute(
                """
                SELECT strategy, alpha, beta, n, n_positive, sum_delta
                FROM strategy_stats
                WHERE user_id = ?
                """,
                (user_id,),
            )
            return [dict(row) for row in cur.fetchall()]

    def save_arm(
        self,
        user_id: str,
        strategy: str,
        alpha: float,
        beta: float,
        n: int,
        n_positive: int,
        sum_delta: float,
    ) -> None:
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO strategy_stats
                    (user_id, strategy, alpha, beta, n, n_positive, sum_delta, last_updated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, strategy) DO UPDATE SET
                    alpha = excluded.alpha,
                    beta = excluded.beta,
                    n = excluded.n,
                    n_positive = excluded.n_positive,
                    sum_delta = excluded.sum_delta,
                    last_updated = excluded.last_updated
                """,
                (
                    user_id,
                    strategy,
                    alpha,
                    beta,
                    n,
                    n_positive,
                    sum_delta,
                    _utc_now(),
                ),
            )

    def get_pending(self, user_id: str) -> Optional[Dict[str, Any]]:
        with self._cursor() as cur:
            cur.execute(
                """
                SELECT user_id, strategy, mood_before, created_at,
                       twin_payload, twin_snapshot
                FROM pending_turns
                WHERE user_id = ?
                """,
                (user_id,),
            )
            row = cur.fetchone()
            return dict(row) if row else None

    def set_pending(
        self,
        user_id: str,
        strategy: str,
        mood_before: float,
        twin_payload: Optional[str] = None,
        twin_snapshot: Optional[str] = None,
    ) -> None:
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT OR REPLACE INTO pending_turns
                    (user_id, strategy, mood_before, created_at, twin_payload, twin_snapshot)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    strategy,
                    float(mood_before),
                    _utc_now(),
                    twin_payload,
                    twin_snapshot,
                ),
            )

    def clear_pending(self, user_id: str) -> None:
        with self._cursor() as cur:
            cur.execute("DELETE FROM pending_turns WHERE user_id = ?", (user_id,))

    def record_interaction(
        self,
        user_id: str,
        strategy: str,
        mood_before: Optional[float],
        mood_after: Optional[float],
        mood_delta: Optional[float],
        reward: Optional[int],
        was_crisis: bool = False,
    ) -> None:
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO interactions (
                    user_id, strategy, mood_before, mood_after, mood_delta,
                    reward, was_crisis, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    strategy,
                    mood_before,
                    mood_after,
                    mood_delta,
                    reward,
                    1 if was_crisis else 0,
                    _utc_now(),
                ),
            )

    def interaction_count(self, user_id: str, include_crisis: bool = False) -> int:
        with self._cursor() as cur:
            if include_crisis:
                cur.execute(
                    "SELECT COUNT(*) AS n FROM interactions WHERE user_id = ?",
                    (user_id,),
                )
            else:
                cur.execute(
                    """
                    SELECT COUNT(*) AS n FROM interactions
                    WHERE user_id = ? AND was_crisis = 0
                    """,
                    (user_id,),
                )
            row = cur.fetchone()
            return int(row["n"] if row else 0)

    def record_mood_sample(
        self,
        user_id: str,
        score: float,
        snippet: str = "",
        strategy: Optional[str] = None,
    ) -> None:
        blob = " ".join(str(snippet or "").split())
        if len(blob) > 96:
            blob = blob[:95] + "…"
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO mood_samples (user_id, score, snippet, strategy, created_at)
                VALUES (?, ?, ?, ?, ?)
                """
                ,
                (user_id, float(score), blob, strategy, _utc_now()),
            )

    def load_mood_samples(self, user_id: str, limit: int = 40) -> List[Dict[str, Any]]:
        cap = max(1, min(int(limit), 200))
        with self._cursor() as cur:
            cur.execute(
                """
                SELECT id, score, snippet, strategy, created_at
                FROM mood_samples
                WHERE user_id = ?
                ORDER BY id ASC
                """
                ,
                (user_id,),
            )
            rows = [dict(row) for row in cur.fetchall()]
        if len(rows) > cap:
            rows = rows[-cap:]
        return rows

    def load_interactions(self, user_id: str, limit: int = 40) -> List[Dict[str, Any]]:
        cap = max(1, min(int(limit), 200))
        with self._cursor() as cur:
            cur.execute(
                """
                SELECT id, strategy, mood_before, mood_after, mood_delta,
                       reward, was_crisis, created_at
                FROM interactions
                WHERE user_id = ?
                ORDER BY id ASC
                """
                ,
                (user_id,),
            )
            rows = [dict(row) for row in cur.fetchall()]
        if len(rows) > cap:
            rows = rows[-cap:]
        return rows

    def load_insight_records(self, user_id: str, *, since: Optional[str] = None, until: Optional[str] = None) -> Dict[str, Any]:
        """Read period-specific observations, never Bayesian priors or message text.

        Counts/aggregates cover the full period; only the latest 200 chart points
        are returned. Invalid/out-of-range estimates and crisis pairs are excluded.
        SQLite parses timestamps so offsets and backfilled rows sort correctly.
        """
        until = until or _utc_now()
        dates = 'julianday(created_at) <= julianday(?) AND (? IS NULL OR julianday(created_at) >= julianday(?))'
        parameters = (user_id, until, since, since)
        numeric = ("typeof(score) IN ('integer','real') AND score BETWEEN -1 AND 1 "
                   "AND (strategy IS NULL OR strategy NOT IN ('safety','crisis'))")
        pairs = ("was_crisis = 0 AND typeof(mood_before) IN ('integer','real') "
                 "AND typeof(mood_after) IN ('integer','real') "
                 "AND mood_before BETWEEN -1 AND 1 AND mood_after BETWEEN -1 AND 1")
        with self._cursor() as cur:
            cur.execute('BEGIN')  # One consistent read snapshot for counts and charts.
            cur.execute(f'SELECT COUNT(*) FROM mood_samples WHERE user_id = ? AND {dates} AND {numeric}', parameters)
            count = int(cur.fetchone()[0])
            source = 'message estimates'
            if count:
                cur.execute(f'SELECT id, score, created_at FROM mood_samples WHERE user_id = ? AND {dates} AND {numeric} ORDER BY julianday(created_at) DESC, id DESC LIMIT 200', parameters)
                samples = [dict(row) for row in cur.fetchall()][::-1]
            else:
                # Older stores may have scored pairs but no separate mood samples.
                source = 'follow-up estimates'
                cur.execute(f'SELECT COUNT(*) FROM interactions WHERE user_id = ? AND {dates} AND {pairs}', parameters)
                count = int(cur.fetchone()[0])
                cur.execute(f'SELECT id, mood_after AS score, created_at FROM interactions WHERE user_id = ? AND {dates} AND {pairs} ORDER BY julianday(created_at) DESC, id DESC LIMIT 200', parameters)
                samples = [dict(row) for row in cur.fetchall()][::-1]
            cur.execute(f'''SELECT strategy, COUNT(*) AS n,
                AVG(mood_after - mood_before) AS mean_delta,
                SUM(CASE WHEN mood_after > mood_before THEN 1 ELSE 0 END) AS higher
                FROM interactions WHERE user_id = ? AND {dates} AND {pairs}
                GROUP BY strategy ORDER BY n DESC, strategy ASC''', parameters)
            styles = [dict(row) for row in cur.fetchall()]
        return {'samples': samples, 'sample_count': count, 'styles': styles, 'source': source}

    def reset_user(self, user_id: str) -> None:
        with self._cursor() as cur:
            cur.execute("DELETE FROM strategy_stats WHERE user_id = ?", (user_id,))
            cur.execute("DELETE FROM pending_turns WHERE user_id = ?", (user_id,))
            cur.execute("DELETE FROM interactions WHERE user_id = ?", (user_id,))
            cur.execute("DELETE FROM mood_samples WHERE user_id = ?", (user_id,))
            cur.execute("DELETE FROM twin_events WHERE user_id = ?", (user_id,))
        self.ensure_user(user_id)

    def record_twin_event(self, user_id: str, event_type: str, payload: Any) -> int:
        """Append a JSON event used for local inspection and deterministic replay."""

        encoded = payload if isinstance(payload, str) else json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO twin_events (user_id, event_type, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (user_id, str(event_type), encoded, _utc_now()),
            )
            return int(cur.lastrowid)

    def delete_video_summary(self, user_id: str, event_id: int) -> bool:
        """Delete one explicitly saved video memory, never other Twin events."""
        with self._cursor() as cur:
            cur.execute(
                "DELETE FROM twin_events WHERE user_id = ? AND id = ? AND event_type = 'video_summary'",
                (user_id, int(event_id)),
            )
            return cur.rowcount > 0

    def load_twin_events(self, user_id: str, limit: Optional[int] = 200, *, event_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return chronological events; filter/limit in SQL, not after loading snapshots.

        ``limit=None`` is for explicitly saved summaries, not model replay.
        """
        cap = max(1, min(int(limit), 1000)) if limit is not None else None
        query = 'SELECT id, event_type, payload_json, created_at FROM twin_events WHERE user_id = ?'
        parameters: List[Any] = [user_id]
        if event_type is not None:
            query += ' AND event_type = ?'
            parameters.append(event_type)
        if cap is not None:
            query += ' ORDER BY id DESC LIMIT ?'
            parameters.append(cap)
        else:
            query += ' ORDER BY id ASC'
        with self._cursor() as cur:
            cur.execute(query, parameters)
            rows = [dict(row) for row in cur.fetchall()]
        if cap is not None:
            rows.reverse()
        for row in rows:
            raw = row.pop("payload_json", "{}")
            try:
                row["payload"] = json.loads(raw)
            except (TypeError, ValueError):
                row["payload"] = raw
        return rows
