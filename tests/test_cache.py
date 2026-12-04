import logging
import sqlite3
from contextlib import closing, contextmanager

import pytest

from bettertranslator.models import LineGloss, Sense, TokenGloss
from bettertranslator.services.cache import TranslationCache


def make_lines() -> list[LineGloss]:
    return [
        LineGloss(
            id=0,
            tokens=[
                TokenGloss(
                    en="cat",
                    zh="猫",
                    pos="n. 名词",
                    ipa="/kæt/",
                    senses=[Sense(zh="猫", conf=95), Sense(zh="猫科", conf=80)],
                )
            ],
            sentence_zh="猫。",
        )
    ]


def _insert_raw(db, key: str, payload: str, created_at: int = 1) -> None:
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(
            "INSERT INTO translation_cache (key, payload, created_at) VALUES (?, ?, ?)",
            (key, payload, created_at),
        )
        conn.commit()


def _count_rows(db) -> int:
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute("SELECT COUNT(*) FROM translation_cache").fetchone()[0]


def test_roundtrip_full_object(tmp_path):
    cache = TranslationCache(tmp_path / "cache.db")
    cache.put("key-1", make_lines())
    loaded = cache.get("key-1")
    assert loaded == make_lines()


def test_missing_returns_none(tmp_path):
    cache = TranslationCache(tmp_path / "cache.db")
    assert cache.get("missing") is None


def test_token_offsets_and_gloss_optional_roundtrip(tmp_path):
    cache = TranslationCache(tmp_path / "cache.db")
    lines = [
        LineGloss(
            id=0,
            tokens=[
                TokenGloss(
                    en="cat",
                    zh="猫",
                    pos="n. 名词",
                    senses=[Sense(zh="猫", conf=95)],
                    start=2,
                    end=5,
                ),
                TokenGloss(
                    en="and",
                    zh="",
                    pos="",
                    senses=[],
                    start=6,
                    end=9,
                    gloss_optional=True,
                ),
            ],
        )
    ]
    cache.put("phrase-key", lines)
    assert cache.get("phrase-key") == lines


def test_corrupt_payload_is_deleted_and_miss(tmp_path):
    db = tmp_path / "cache.db"
    cache = TranslationCache(db)
    _insert_raw(db, "bad", "{not json")
    assert cache.get("bad") is None
    assert _count_rows(db) == 0


@pytest.mark.parametrize("payload", ["null", "42", "true", "{}", '""'])
def test_non_list_payload_is_deleted_and_miss(tmp_path, payload):
    db = tmp_path / "cache.db"
    cache = TranslationCache(db)
    _insert_raw(db, "bad", payload)
    assert cache.get("bad") is None
    assert _count_rows(db) == 0


def test_clear(tmp_path):
    cache = TranslationCache(tmp_path / "cache.db")
    cache.put("key-1", make_lines())
    cache.clear()
    assert cache.get("key-1") is None


def test_capacity_evicts_oldest(tmp_path):
    cache = TranslationCache(tmp_path / "cache.db", max_entries=2)
    cache.put("a", make_lines())
    cache.put("b", make_lines())
    cache.put("c", make_lines())
    assert cache.get("a") is None
    assert cache.get("b") is not None
    assert cache.get("c") is not None


def test_capacity_eviction_tie_breaks_by_rowid(tmp_path, monkeypatch):
    from bettertranslator.services import cache as cache_module

    monkeypatch.setattr(cache_module.time, "time_ns", lambda: 1)
    cache = TranslationCache(tmp_path / "cache.db", max_entries=2)
    cache.put("a", make_lines())
    cache.put("b", make_lines())
    cache.put("c", make_lines())
    assert cache.get("a") is None
    assert cache.get("b") is not None
    assert cache.get("c") is not None


@pytest.mark.parametrize("max_entries", [0, -1])
def test_max_entries_must_be_positive(tmp_path, max_entries):
    with pytest.raises(ValueError):
        TranslationCache(tmp_path / "cache.db", max_entries=max_entries)


def test_incompatible_user_version_recreates_table(tmp_path):
    db = tmp_path / "cache.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(
            "CREATE TABLE translation_cache ("
            "key TEXT PRIMARY KEY, payload TEXT NOT NULL, created_at INTEGER NOT NULL)"
        )
        conn.execute(
            "INSERT INTO translation_cache (key, payload, created_at) VALUES (?, ?, ?)",
            ("old", "[]", 1),
        )
        conn.execute("PRAGMA user_version=99")
        conn.commit()
    cache = TranslationCache(db)
    assert cache.get("old") is None
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 2


def test_wal_mode_enabled(tmp_path):
    cache = TranslationCache(tmp_path / "cache.db")
    with closing(sqlite3.connect(cache.path)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_busy_timeout_is_5000(tmp_path):
    cache = TranslationCache(tmp_path / "cache.db")
    with cache._connect() as conn:
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000


def test_user_version_is_2(tmp_path):
    db = tmp_path / "cache.db"
    TranslationCache(db)
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 2


def test_parent_directories_created(tmp_path):
    db = tmp_path / "nested" / "dir" / "cache.db"
    TranslationCache(db)
    assert db.parent.is_dir()


def test_put_stores_nanosecond_created_at(tmp_path):
    db = tmp_path / "cache.db"
    cache = TranslationCache(db)
    cache.put("key-1", make_lines())
    with closing(sqlite3.connect(db)) as conn:
        created_at = conn.execute(
            "SELECT created_at FROM translation_cache WHERE key = ?",
            ("key-1",),
        ).fetchone()[0]
    assert created_at > 10**18


def test_transient_database_error_returns_none_without_deleting(tmp_path, monkeypatch, caplog):
    db = tmp_path / "cache.db"
    cache = TranslationCache(db)
    cache.put("key-1", make_lines())
    original_connect = cache._connect
    calls = 0

    @contextmanager
    def flaky_connect():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise sqlite3.DatabaseError("database is locked")
        with original_connect() as conn:
            yield conn

    monkeypatch.setattr(cache, "_connect", flaky_connect)
    with caplog.at_level(logging.WARNING):
        assert cache.get("key-1") is None
    assert "cache read failed" in caplog.text
    assert cache.get("key-1") == make_lines()


def test_delete_failure_is_logged(tmp_path, monkeypatch, caplog):
    cache = TranslationCache(tmp_path / "cache.db")

    def broken_connect():
        raise sqlite3.DatabaseError("database is locked")

    monkeypatch.setattr(cache, "_connect", broken_connect)
    with caplog.at_level(logging.WARNING):
        cache._delete("missing")
    assert "cache delete failed" in caplog.text
