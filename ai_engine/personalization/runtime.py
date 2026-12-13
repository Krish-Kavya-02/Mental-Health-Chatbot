"""Open local Twin storage without destroying an unreadable legacy database."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
import uuid

from .engine import AdaptiveInterventionEngine, DEFAULT_DB_PATH

TABLES = ('users', 'strategy_stats', 'pending_turns', 'interactions', 'mood_samples', 'twin_events')


def _healthy(path: Path) -> bool:
    if not path.exists():
        return True
    try:
        with sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True) as connection:
            return connection.execute('PRAGMA quick_check').fetchone() == ('ok',)
    except sqlite3.DatabaseError:
        return False


def open_local_engine(db_path: str | None = None, *, async_updates: bool = True):
    """Recover readable tables into a sidecar, preserving all original bytes.

    Never overwrite the source or an existing unreadable recovery store. The
    recovery notice is surfaced on My Twin, not represented as an empty history.
    """
    source = Path(db_path or os.getenv('MINDMATE_PERSONALIZATION_DB') or DEFAULT_DB_PATH)
    if _healthy(source):
        return AdaptiveInterventionEngine(db_path=str(source), async_updates=async_updates)
    folder = source.parent / 'twin-recovery'
    recovered = folder / 'personalization-recovered.db'
    manifest = folder / 'recovery.json'
    if manifest.exists() and recovered.exists():
        info = json.loads(manifest.read_text(encoding='utf-8'))
        if info.get('source') != source.name or not _healthy(recovered):
            raise RuntimeError('Existing Twin recovery needs manual review; no files were overwritten.')
    else:
        if recovered.exists():
            raise RuntimeError('An unfinished Twin recovery already exists; no files were overwritten.')
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
        backup = folder / (source.stem+'-original-'+stamp+source.suffix)
        shutil.copy2(source, backup)
        for suffix in ('-wal', '-shm', '-journal'):
            part = Path(str(source)+suffix)
            if part.exists():
                shutil.copy2(part, Path(str(backup)+suffix))
        # Set up the destination schema only; read-only salvage from the source.
        fresh = AdaptiveInterventionEngine(db_path=str(recovered), async_updates=False)
        fresh.close()
        counts, unavailable = {}, []
        with sqlite3.connect(source.resolve().as_uri()+'?mode=ro', uri=True) as old, sqlite3.connect(recovered) as new:
            for table in TABLES:
                try:
                    columns = [row[1] for row in old.execute(f'PRAGMA table_info("{table}")')]
                    allowed = {row[1] for row in new.execute(f'PRAGMA table_info("{table}")')}
                    columns = [column for column in columns if column in allowed]
                    if not columns:
                        raise sqlite3.DatabaseError('No readable columns')
                    names = ','.join('"'+name.replace('"','""')+'"' for name in columns)
                    rows = old.execute(f'SELECT {names} FROM "{table}"').fetchall()
                    with new:
                        before = new.total_changes
                        new.executemany(f'INSERT OR IGNORE INTO "{table}" ({names}) VALUES ({",".join("?" for _ in columns)})', rows)
                        counts[table] = new.total_changes-before
                except sqlite3.DatabaseError:
                    unavailable.append(table)
        info = {'source': source.name, 'backup': backup.name, 'at': datetime.now(timezone.utc).isoformat(), 'recovered_rows': counts, 'unavailable_tables': unavailable}
        manifest.write_text(json.dumps(info, indent=2)+'\n', encoding='utf-8')
    engine = AdaptiveInterventionEngine(db_path=str(recovered), async_updates=async_updates)
    engine.recovery_info = info
    return engine
