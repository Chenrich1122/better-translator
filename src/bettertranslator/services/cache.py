from __future__ import annotations

import json
import logging
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pydantic import ValidationError

from ..models import LineGloss

logger = logging.getLogger(__name__)

CACHE_SCHEMA_WORD = "cache-v2"
CACHE_SCHEMA_PHRASE = "cache-v3"
CACHE_SCHEMA_VERSION = CACHE_SCHEMA_WORD
_CREATE = """
CREATE TABLE IF NOT EXISTS translation_cache (
    key TEXT PRIMARY KEY,
    payload TEXT NOT NULL,
    created_at INTEGER NOT NULL
)
"""


class TranslationCache:
    def __init__(self, db_path: str | Path, max_entries: int = 5000) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_entries = max_entries
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 2):
                conn.execute("DROP TABLE IF EXISTS translation_cache")
            conn.execute(_CREATE)
            conn.execute("PRAGMA user_version=2")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=5)
        try:
            conn.execute("PRAGMA busy_timeout=5000")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def get(self, key: str) -> list[LineGloss] | None:
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT payload FROM translation_cache WHERE key = ?",
                    (key,),
                ).fetchone()
        except sqlite3.DatabaseError as exc:
            logger.warning("cache read failed for key %r: %s", key, exc)
            return None
        if row is None:
            return None
        try:
            data = json.loads(row[0])
            if not isinstance(data, list):
                self._delete(key)
                return None
            return [LineGloss.model_validate(item) for item in data]
        except (json.JSONDecodeError, TypeError, ValidationError):
            self._delete(key)
            return None

    def _delete(self, key: str) -> None:
        try:
            with self._connect() as conn:
                conn.execute("DELETE FROM translation_cache WHERE key = ?", (key,))
        except sqlite3.DatabaseError as exc:
            logger.warning("cache delete failed for key %r: %s", key, exc)

    def put(self, key: str, lines: list[LineGloss]) -> None:
        payload = json.dumps(
            [line.model_dump() for line in lines],
            ensure_ascii=False,
        )
        now = time.time_ns()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO translation_cache "
                "(key, payload, created_at) VALUES (?, ?, ?)",
                (key, payload, now),
            )
            conn.execute(
                "DELETE FROM translation_cache WHERE key NOT IN "
                "(SELECT key FROM translation_cache "
                "ORDER BY created_at DESC, rowid DESC LIMIT ?)",
                (self.max_entries,),
            )

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM translation_cache")
            conn.commit()
            conn.execute("VACUUM")

    def close(self) -> None:
        return
