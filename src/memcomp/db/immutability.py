"""Write-once guarantees, enforced twice:

1. Database triggers (SQLite and MySQL) — protect against raw SQL, other tools and bugs.
2. An ORM ``before_flush`` hook — gives a clear Python error before SQL is sent.

Sealed versions (status != 'building') are immutable as well: their row, their
memberships and their version-scoped links can no longer change.
"""
from __future__ import annotations

from sqlalchemy import event
from sqlalchemy.orm import Session as OrmSession

from memcomp.db.models import NO_DELETE_TABLES, WRITE_ONCE_TABLES


class ImmutableRecordError(RuntimeError):
    """Raised when code tries to modify or delete write-once research history."""


def _sqlite_ddl() -> list[str]:
    ddl: list[str] = []

    def block(name: str, when: str, table: str, msg: str, cond: str | None = None) -> None:
        w = f" WHEN {cond}" if cond else ""
        ddl.append(
            f"CREATE TRIGGER IF NOT EXISTS {name} BEFORE {when} ON {table}{w} "
            f"BEGIN SELECT RAISE(ABORT, '{msg}'); END"
        )

    for t in WRITE_ONCE_TABLES:
        block(f"trg_{t}_no_update", "UPDATE", t, f"{t} is write-once")
        block(f"trg_{t}_no_delete", "DELETE", t, f"{t} is write-once")
    for t in NO_DELETE_TABLES:
        block(f"trg_{t}_no_delete", "DELETE", t, f"{t} rows cannot be deleted")

    sealed = "version is sealed"
    block("trg_versions_sealed", "UPDATE", "memory_versions", sealed, "OLD.status <> 'building'")
    status_of = "(SELECT status FROM memory_versions WHERE version_id = {v})"
    block("trg_members_sealed_ins", "INSERT", "version_members", sealed,
          status_of.format(v="NEW.version_id") + " <> 'building'")
    block("trg_members_sealed_upd", "UPDATE", "version_members", sealed,
          status_of.format(v="OLD.version_id") + " <> 'building'")
    block("trg_links_sealed_ins", "INSERT", "memory_links", sealed,
          "NEW.version_id IS NOT NULL AND " + status_of.format(v="NEW.version_id") + " <> 'building'")
    return ddl


def _mysql_ddl() -> list[str]:
    ddl: list[str] = []

    def block(name: str, when: str, table: str, msg: str, cond: str | None = None) -> None:
        sig = f"SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = '{msg}'"
        body = f"BEGIN IF {cond} THEN {sig}; END IF; END" if cond else f"BEGIN {sig}; END"
        ddl.append(f"DROP TRIGGER IF EXISTS {name}")
        ddl.append(f"CREATE TRIGGER {name} BEFORE {when} ON {table} FOR EACH ROW {body}")

    for t in WRITE_ONCE_TABLES:
        block(f"trg_{t}_no_update", "UPDATE", t, f"{t} is write-once")
        block(f"trg_{t}_no_delete", "DELETE", t, f"{t} is write-once")
    for t in NO_DELETE_TABLES:
        block(f"trg_{t}_no_delete", "DELETE", t, f"{t} rows cannot be deleted")

    sealed = "version is sealed"
    status_of = "(SELECT status FROM memory_versions WHERE version_id = {v})"
    block("trg_versions_sealed", "UPDATE", "memory_versions", sealed, "OLD.status <> 'building'")
    block("trg_members_sealed_ins", "INSERT", "version_members", sealed,
          status_of.format(v="NEW.version_id") + " <> 'building'")
    block("trg_members_sealed_upd", "UPDATE", "version_members", sealed,
          status_of.format(v="OLD.version_id") + " <> 'building'")
    block("trg_links_sealed_ins", "INSERT", "memory_links", sealed,
          "NEW.version_id IS NOT NULL AND " + status_of.format(v="NEW.version_id") + " <> 'building'")
    return ddl


def trigger_ddl(dialect: str) -> list[str]:
    """Return trigger DDL statements for ``sqlite`` or ``mysql``."""
    if dialect == "sqlite":
        return _sqlite_ddl()
    if dialect == "mysql":
        return _mysql_ddl()
    raise ValueError(f"Unsupported dialect for immutability triggers: {dialect}")


def install_orm_guard(session_factory) -> None:
    """Attach a ``before_flush`` guard to a sessionmaker (idempotent per factory)."""
    if getattr(session_factory, "_memcomp_guard", False):
        return

    @event.listens_for(session_factory, "before_flush")
    def _guard(session: OrmSession, flush_context, instances) -> None:  # noqa: ANN001
        for obj in session.dirty:
            t = obj.__table__.name
            if t in WRITE_ONCE_TABLES and session.is_modified(obj, include_collections=False):
                raise ImmutableRecordError(f"Refusing to UPDATE write-once table '{t}'")
        for obj in session.deleted:
            t = obj.__table__.name
            if t in WRITE_ONCE_TABLES or t in NO_DELETE_TABLES:
                raise ImmutableRecordError(f"Refusing to DELETE from protected table '{t}'")

    session_factory._memcomp_guard = True
