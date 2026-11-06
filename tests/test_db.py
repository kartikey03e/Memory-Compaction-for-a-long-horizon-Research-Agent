import pytest
from sqlalchemy import text
from sqlalchemy.exc import DatabaseError, IntegrityError

from memcomp.config import get_settings
from memcomp.db import models as M
from memcomp.db.engine import DatabaseUnavailableError, connect, init_db, table_names
from memcomp.db.immutability import ImmutableRecordError

EXPECTED = {"sessions", "episodes", "sources", "memory_versions", "memories", "memory_evidence",
            "memory_links", "compaction_decisions", "version_members", "active_versions",
            "version_activations", "experiments"}


def test_init_creates_schema_and_is_idempotent(db):
    from tests.conftest import TEST_DB

    assert db.backend == TEST_DB  # the suite really runs on the backend it claims
    assert EXPECTED <= set(table_names(db))
    assert init_db(db) == "0004"  # second run is a no-op
    q = ("SELECT count(*) FROM sqlite_master WHERE type='trigger'" if db.backend == "sqlite"
         else "SELECT count(*) FROM information_schema.triggers WHERE trigger_schema = DATABASE()")
    with db.engine.connect() as c:
        assert c.execute(text(q)).scalar() == 34


def test_only_connection_failures_trigger_fallback():
    import pymysql
    from sqlalchemy.exc import OperationalError

    from memcomp.db.engine import _is_unreachable

    def wrap(code):
        return OperationalError("SELECT 1", {}, pymysql.err.OperationalError(code, "msg"))

    assert _is_unreachable(wrap(2003))  # can't connect -> fallback allowed
    assert not _is_unreachable(wrap(1045))  # access denied -> must fail loudly
    assert not _is_unreachable(wrap(1049))  # unknown database -> must fail loudly


def test_auth_error_is_not_masked_by_fallback(monkeypatch):
    import pymysql
    from sqlalchemy.exc import OperationalError

    import memcomp.db.engine as eng

    def denied(_s):
        raise OperationalError("SELECT 1", {}, pymysql.err.OperationalError(1045, "Access denied"))

    monkeypatch.setattr(eng, "_mysql_engine", denied)
    monkeypatch.setenv("DB_BACKEND", "auto")
    get_settings.cache_clear()
    with pytest.raises(DatabaseUnavailableError, match="Access denied"):
        connect()


def test_auto_falls_back_to_sqlite_when_mysql_unreachable(monkeypatch, tmp_path):
    monkeypatch.setenv("DB_BACKEND", "auto")
    monkeypatch.setenv("MYSQL_PORT", "1")  # nothing listens here
    get_settings.cache_clear()
    d = connect()
    assert d.backend == "sqlite" and d.fell_back
    init_db(d)
    assert EXPECTED <= set(table_names(d))


def test_mysql_only_mode_fails_loudly(monkeypatch):
    monkeypatch.setenv("DB_BACKEND", "mysql")
    monkeypatch.setenv("MYSQL_PORT", "1")
    get_settings.cache_clear()
    with pytest.raises(DatabaseUnavailableError):
        connect()


def test_fallback_can_be_disabled(monkeypatch):
    monkeypatch.setenv("DB_BACKEND", "auto")
    monkeypatch.setenv("MYSQL_PORT", "1")
    monkeypatch.setenv("ALLOW_SQLITE_FALLBACK", "false")
    get_settings.cache_clear()
    with pytest.raises(DatabaseUnavailableError):
        connect()


def test_raw_sql_cannot_modify_or_delete_episodes(repo, db):
    s = repo.create_session("p")
    ep = repo.record_episode(s.session_id, "user", "accuracy was 0.91")
    for stmt in (f"UPDATE episodes SET content='x' WHERE episode_id='{ep.episode_id}'",
                 f"DELETE FROM episodes WHERE episode_id='{ep.episode_id}'",
                 f"DELETE FROM sessions WHERE session_id='{s.session_id}'"):
        with pytest.raises(DatabaseError):
            with db.engine.begin() as c:
                c.execute(text(stmt))
    assert repo.get_episode(ep.episode_id).content == "accuracy was 0.91"


def test_orm_guard_blocks_update_and_delete(repo, db):
    s = repo.create_session("p")
    ep = repo.record_episode(s.session_id, "user", "hello")
    with pytest.raises(ImmutableRecordError):
        with db.session() as ses:
            ses.get(M.Episode, ep.episode_id).content = "changed"
    with pytest.raises(ImmutableRecordError):
        with db.session() as ses:
            ses.delete(ses.get(M.Episode, ep.episode_id))


def test_foreign_keys_enforced(db):
    with pytest.raises(IntegrityError):
        with db.engine.begin() as c:
            c.execute(text("INSERT INTO episodes (episode_id, session_id, scope_id, turn_idx, role, content,"
                           " content_hash, token_count, created_at) VALUES"
                           " ('e1','missing','p',0,'user','x','h',1,'2026-01-01')"))
