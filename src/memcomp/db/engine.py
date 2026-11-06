"""Engine creation with MySQL-first / SQLite-fallback selection and schema migration."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from sqlalchemy import Engine, create_engine, event, inspect, text
from sqlalchemy.orm import Session, sessionmaker

from memcomp.config import Settings, get_settings
from memcomp.db.immutability import install_orm_guard
from memcomp.logging_setup import get_logger

log = get_logger("db")
MIGRATIONS_DIR = Path(__file__).parent / "migrations"


class DatabaseUnavailableError(RuntimeError):
    pass


@dataclass
class Database:
    """A connected database plus a session factory."""

    engine: Engine
    backend: str  # "mysql" | "sqlite"
    fell_back: bool  # True when MySQL was requested/attempted but SQLite is in use
    session_factory: sessionmaker

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Transactional scope: commit on success, rollback on any error."""
        s = self.session_factory()
        try:
            yield s
            s.commit()
        except BaseException:
            s.rollback()
            raise
        finally:
            s.close()

    def describe(self) -> str:
        return f"{self.backend}{' (fallback)' if self.fell_back else ''}: {self.engine.url.render_as_string(hide_password=True)}"


def _sqlite_engine(path: Path) -> Engine:
    path.parent.mkdir(parents=True, exist_ok=True)
    eng = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False})

    @event.listens_for(eng, "connect")
    def _pragmas(dbapi_conn, _rec) -> None:  # noqa: ANN001
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA journal_mode=WAL")
        cur.close()

    return eng


# MySQL client errors meaning "no server there": 2002 socket, 2003 TCP connect, 2005 unknown host,
# 2013 connection lost during handshake.
_UNREACHABLE_CODES = {2002, 2003, 2005, 2013}


def _is_unreachable(e: BaseException) -> bool:
    """True only for connection-level failures; False for auth/database/config errors."""
    orig = getattr(e, "orig", e)
    code = orig.args[0] if getattr(orig, "args", None) and isinstance(orig.args[0], int) else None
    if code is not None:
        return code in _UNREACHABLE_CODES
    return isinstance(orig, (ConnectionError, TimeoutError, OSError))


def _mysql_engine(s: Settings) -> Engine:
    eng = create_engine(
        s.mysql_url(), pool_pre_ping=True, pool_recycle=3600, connect_args={"connect_timeout": 3}
    )
    with eng.connect() as c:  # verify for real; never assume it is up
        c.execute(text("SELECT 1"))
    return eng


def connect(settings: Settings | None = None, sqlite_path: Path | str | None = None) -> Database:
    """Connect according to ``DB_BACKEND``. Does not create tables (see ``init_db``)."""
    s = settings or get_settings()
    backend = "sqlite" if sqlite_path is not None else s.db_backend
    if backend in ("auto", "mysql"):
        try:
            eng = _mysql_engine(s)
            log.info("Connected to MySQL at %s:%s/%s", s.mysql_host, s.mysql_port, s.mysql_database)
            db = Database(eng, "mysql", False, sessionmaker(eng, expire_on_commit=False))
            install_orm_guard(db.session_factory)
            return db
        except Exception as e:  # noqa: BLE001
            if backend == "mysql" or not s.allow_sqlite_fallback or not _is_unreachable(e):
                # A reachable-but-misconfigured server (bad password, missing DB) must never be
                # masked by a silent fallback.
                raise DatabaseUnavailableError(f"MySQL at {s.mysql_host}:{s.mysql_port} failed: {e}") from e
            log.warning("MySQL unreachable at %s:%s (%s). Falling back to SQLite at %s",
                        s.mysql_host, s.mysql_port, str(e).splitlines()[0][:200], s.sqlite_file)
            fell_back = True
    else:
        fell_back = False
    path = Path(sqlite_path) if sqlite_path is not None else s.sqlite_file
    eng = _sqlite_engine(path)
    db = Database(eng, "sqlite", fell_back, sessionmaker(eng, expire_on_commit=False))
    install_orm_guard(db.session_factory)
    return db


def init_db(db: Database) -> str:
    """Apply all Alembic migrations (tables + immutability triggers). Returns head revision."""
    from alembic import command
    from alembic.config import Config

    cfg = Config()
    cfg.set_main_option("script_location", str(MIGRATIONS_DIR))
    with db.engine.begin() as conn:
        cfg.attributes["connection"] = conn
        command.upgrade(cfg, "head")
        rev = conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
    log.info("Schema at revision %s (%s)", rev, db.backend)
    return rev


def table_names(db: Database) -> list[str]:
    return sorted(inspect(db.engine).get_table_names())
