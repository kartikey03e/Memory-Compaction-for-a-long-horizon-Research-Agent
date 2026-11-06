"""SQLAlchemy ORM models — the authoritative schema.

Design rules enforced here and by database triggers (see ``immutability.py``):

* Original records (episodes, sources, memories, evidence, links, decisions,
  activation log) are write-once: no UPDATE, no DELETE.
* Every foreign key uses ``ON DELETE RESTRICT``; nothing cascades into history.
* A memory is an immutable claim. A *version* is a sealed set of memberships
  (memory + version-specific validity/importance). Compaction never edits
  memories; it creates new versions (and, when consolidating, new memories
  linked to their parents by ``DERIVED_FROM``).
* Exactly one active version per scope is guaranteed by the ``active_versions``
  table whose primary key is ``scope_id``.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects import mysql
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

ID = String(40)
# Microsecond precision on MySQL (default DATETIME drops fractions -> ordering ties).
TS = DateTime().with_variant(mysql.DATETIME(fsp=6), "mysql")
LONGTEXT = Text().with_variant(mysql.LONGTEXT(), "mysql")


def utcnow() -> datetime:
    """Naive UTC timestamp (both MySQL DATETIME and SQLite store naive values)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def fk(target: str, **kw: Any) -> ForeignKey:
    return ForeignKey(target, ondelete="RESTRICT", onupdate="RESTRICT", **kw)


class Base(DeclarativeBase):
    pass


class Session(Base):
    __tablename__ = "sessions"
    session_id: Mapped[str] = mapped_column(ID, primary_key=True)
    scope_id: Mapped[str] = mapped_column(String(64), index=True)
    title: Mapped[str | None] = mapped_column(String(255))
    started_at: Mapped[datetime] = mapped_column(TS, default=utcnow)
    ended_at: Mapped[datetime | None] = mapped_column(TS)
    meta: Mapped[dict | None] = mapped_column(JSON)


class Source(Base):
    __tablename__ = "sources"
    source_id: Mapped[str] = mapped_column(ID, primary_key=True)
    kind: Mapped[str] = mapped_column(String(32))  # document | url | paper | dataset | manual
    uri: Mapped[str | None] = mapped_column(String(1024))
    title: Mapped[str | None] = mapped_column(String(512))
    content_hash: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow)
    meta: Mapped[dict | None] = mapped_column(JSON)


class Episode(Base):
    __tablename__ = "episodes"
    episode_id: Mapped[str] = mapped_column(ID, primary_key=True)
    session_id: Mapped[str] = mapped_column(fk("sessions.session_id"))
    scope_id: Mapped[str] = mapped_column(String(64))
    turn_idx: Mapped[int] = mapped_column(Integer)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(LONGTEXT)
    content_hash: Mapped[str] = mapped_column(String(64))
    token_count: Mapped[int] = mapped_column(Integer)
    source_id: Mapped[str | None] = mapped_column(fk("sources.source_id"))
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow)
    __table_args__ = (
        UniqueConstraint("session_id", "turn_idx", name="uq_episode_session_turn"),
        Index("ix_episodes_scope_created", "scope_id", "created_at"),
    )


class Memory(Base):
    __tablename__ = "memories"
    memory_id: Mapped[str] = mapped_column(ID, primary_key=True)
    scope_id: Mapped[str] = mapped_column(String(64))
    session_id: Mapped[str | None] = mapped_column(fk("sessions.session_id"))
    type: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    origin: Mapped[str] = mapped_column(String(16))
    confidence: Mapped[float] = mapped_column(Float)
    # What the LLM proposed at extraction time. The validity actually used is
    # decided deterministically per version (version_members.validity).
    asserted_validity: Mapped[str | None] = mapped_column(String(16))
    created_by: Mapped[str] = mapped_column(String(16))  # extraction | consolidation
    extraction_episode_id: Mapped[str | None] = mapped_column(fk("episodes.episode_id"))
    prompt_version: Mapped[str | None] = mapped_column(String(64))
    llm_model: Mapped[str | None] = mapped_column(String(128))
    content_hash: Mapped[str] = mapped_column(String(64))
    token_count: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow)
    meta: Mapped[dict | None] = mapped_column(JSON)
    __table_args__ = (
        Index("ix_memories_scope_created", "scope_id", "created_at"),
        Index("ix_memories_scope_hash", "scope_id", "content_hash"),
    )


class MemoryEvidence(Base):
    __tablename__ = "memory_evidence"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    memory_id: Mapped[str] = mapped_column(fk("memories.memory_id"), index=True)
    episode_id: Mapped[str] = mapped_column(fk("episodes.episode_id"), index=True)
    source_id: Mapped[str | None] = mapped_column(fk("sources.source_id"))
    span_start: Mapped[int | None] = mapped_column(Integer)  # char offsets into episode.content
    span_end: Mapped[int | None] = mapped_column(Integer)
    quote: Mapped[str] = mapped_column(Text)
    match: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow)


class MemoryVersion(Base):
    __tablename__ = "memory_versions"
    version_id: Mapped[str] = mapped_column(ID, primary_key=True)
    scope_id: Mapped[str] = mapped_column(String(64), index=True)
    strategy: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16))
    parent_version_id: Mapped[str | None] = mapped_column(fk("memory_versions.version_id"))
    storage_budget_b: Mapped[int | None] = mapped_column(Integer)
    stored_tokens: Mapped[int | None] = mapped_column(Integer)
    config_hash: Mapped[str] = mapped_column(String(64))
    config: Mapped[dict] = mapped_column(JSON)
    llm_model: Mapped[str | None] = mapped_column(String(128))
    llm_digest: Mapped[str | None] = mapped_column(String(128))
    tokenizer_name: Mapped[str] = mapped_column(String(128))
    tokenizer_revision: Mapped[str | None] = mapped_column(String(64))
    embedding_model: Mapped[str | None] = mapped_column(String(128))
    prompt_versions: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow)
    finalized_at: Mapped[datetime | None] = mapped_column(TS)
    error: Mapped[str | None] = mapped_column(Text)


class VersionMember(Base):
    __tablename__ = "version_members"
    version_id: Mapped[str] = mapped_column(fk("memory_versions.version_id"), primary_key=True)
    memory_id: Mapped[str] = mapped_column(fk("memories.memory_id"), primary_key=True)
    validity: Mapped[str] = mapped_column(String(16))
    importance: Mapped[float] = mapped_column(Float)
    storage_tokens: Mapped[int] = mapped_column(Integer)


class MemoryLink(Base):
    __tablename__ = "memory_links"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    src_id: Mapped[str] = mapped_column(fk("memories.memory_id"))
    dst_id: Mapped[str] = mapped_column(fk("memories.memory_id"))
    rel: Mapped[str] = mapped_column(String(16))
    # NULL = asserted at extraction time (scope-wide); set = asserted by that version's build.
    version_id: Mapped[str | None] = mapped_column(fk("memory_versions.version_id"))
    origin: Mapped[str] = mapped_column(String(16))
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow)
    __table_args__ = (
        Index("ix_links_src_rel", "src_id", "rel"),
        Index("ix_links_dst_rel", "dst_id", "rel"),
        Index("ix_links_version", "version_id"),
    )


class ActiveVersion(Base):
    __tablename__ = "active_versions"
    scope_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    version_id: Mapped[str] = mapped_column(fk("memory_versions.version_id"))
    activated_at: Mapped[datetime] = mapped_column(TS, default=utcnow)


class VersionActivation(Base):
    """Append-only activation log; used for audit and rollback."""

    __tablename__ = "version_activations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scope_id: Mapped[str] = mapped_column(String(64), index=True)
    version_id: Mapped[str] = mapped_column(fk("memory_versions.version_id"))
    previous_version_id: Mapped[str | None] = mapped_column(fk("memory_versions.version_id"))
    action: Mapped[str] = mapped_column(String(16))  # activate | rollback
    reason: Mapped[str | None] = mapped_column(String(255))
    activated_at: Mapped[datetime] = mapped_column(TS, default=utcnow)


class CompactionDecision(Base):
    __tablename__ = "compaction_decisions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    version_id: Mapped[str] = mapped_column(fk("memory_versions.version_id"), index=True)
    memory_id: Mapped[str | None] = mapped_column(fk("memories.memory_id"))
    action: Mapped[str] = mapped_column(String(16))  # keep | drop | merge | supersede | ...
    reason: Mapped[str] = mapped_column(String(255))
    score: Mapped[float | None] = mapped_column(Float)
    details: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow)


class Experiment(Base):
    __tablename__ = "experiments"
    experiment_id: Mapped[str] = mapped_column(ID, primary_key=True)
    name: Mapped[str] = mapped_column(String(255))
    config: Mapped[dict] = mapped_column(JSON)
    config_hash: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow)
    notes: Mapped[str | None] = mapped_column(Text)


# Tables that must never be UPDATEd or DELETEd once a row is written.
WRITE_ONCE_TABLES = (
    "episodes",
    "sources",
    "memories",
    "memory_evidence",
    "memory_links",
    "version_activations",
    "compaction_decisions",
)
# Tables whose rows may be updated (status/ended_at) but never deleted.
NO_DELETE_TABLES = ("sessions", "memory_versions", "version_members", "experiments")
