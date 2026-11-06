"""Write-once guarantees, enforced twice:

1. Database triggers (SQLite and MySQL) — protect against raw SQL, other tools and bugs.
2. An ORM ``before_flush`` hook — gives a clear Python error before SQL is sent.

Sealed versions (status != 'building') are immutable as well: their row, their
memberships and their version-scoped links can no longer change.

Each migration passes the *explicit* tables it created to ``trigger_ddl`` so that
old migrations stay reproducible when later tables are added.
"""
from __future__ import annotations

from typing import Sequence

from sqlalchemy import event
from sqlalchemy.orm import Session as OrmSession

from memcomp.db.models import NO_DELETE_TABLES, WRITE_ONCE_TABLES

_STATUS_OF = "(SELECT status FROM memory_versions WHERE version_id = {v})"
SEALED = "version is sealed"


class ImmutableRecordError(RuntimeError):
    """Raised when code tries to modify or delete write-once research history."""


def trigger_ddl(
    dialect: str,
    *,
    write_once: Sequence[str] = (),
    no_delete: Sequence[str] = (),
    sealed_membership: Sequence[tuple[str, str]] = (),
    seal_versions_table: bool = False,
    seal_version_links: bool = False,
) -> list[str]:
    """Trigger DDL for ``sqlite`` or ``mysql``.

    ``sealed_membership``: ``(table, short_name)`` pairs of tables with a
    ``version_id`` column whose rows may only be inserted/updated while that
    version is ``building``.
    """
    if dialect not in ("sqlite", "mysql"):
        raise ValueError(f"Unsupported dialect for immutability triggers: {dialect}")
    ddl: list[str] = []

    def block(name: str, when: str, table: str, msg: str, cond: str | None = None) -> None:
        if dialect == "sqlite":
            w = f" WHEN {cond}" if cond else ""
            ddl.append(f"CREATE TRIGGER IF NOT EXISTS {name} BEFORE {when} ON {table}{w} "
                       f"BEGIN SELECT RAISE(ABORT, '{msg}'); END")
        else:
            sig = f"SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = '{msg}'"
            body = f"BEGIN IF {cond} THEN {sig}; END IF; END" if cond else f"BEGIN {sig}; END"
            ddl.append(f"DROP TRIGGER IF EXISTS {name}")
            ddl.append(f"CREATE TRIGGER {name} BEFORE {when} ON {table} FOR EACH ROW {body}")

    for t in write_once:
        block(f"trg_{t}_no_update", "UPDATE", t, f"{t} is write-once")
        block(f"trg_{t}_no_delete", "DELETE", t, f"{t} is write-once")
    for t in no_delete:
        block(f"trg_{t}_no_delete", "DELETE", t, f"{t} rows cannot be deleted")
    if seal_versions_table:
        block("trg_versions_sealed", "UPDATE", "memory_versions", SEALED, "OLD.status <> 'building'")
    for table, short in sealed_membership:
        block(f"trg_{short}_sealed_ins", "INSERT", table, SEALED, _STATUS_OF.format(v="NEW.version_id") + " <> 'building'")
        block(f"trg_{short}_sealed_upd", "UPDATE", table, SEALED, _STATUS_OF.format(v="OLD.version_id") + " <> 'building'")
    if seal_version_links:
        block("trg_links_sealed_ins", "INSERT", "memory_links", SEALED,
              "NEW.version_id IS NOT NULL AND " + _STATUS_OF.format(v="NEW.version_id") + " <> 'building'")
    return ddl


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
