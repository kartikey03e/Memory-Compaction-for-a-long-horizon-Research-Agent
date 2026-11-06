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
    Boolean,
    CheckConstraint,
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
    # When the interaction happened at its source (e.g. a dataset's session date). NULL = created_at.
    # Temporal ordering, provenance dates and rendering use COALESCE(occurred_at, created_at).
    occurred_at: Mapped[datetime | None] = mapped_column(TS)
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


class Summary(Base):
    """LLM-generated summary text (naive rolling summary, M-III session/project levels).

    Write-once. ``cache_key`` identifies the exact inputs + prompt + model + target
    length so identical summaries are reused across versions and budget sweeps.
    """

    __tablename__ = "summaries"
    summary_id: Mapped[str] = mapped_column(ID, primary_key=True)
    scope_id: Mapped[str] = mapped_column(String(64))
    kind: Mapped[str] = mapped_column(String(16))  # rolling | session | project
    level: Mapped[int] = mapped_column(Integer)  # 1 = session, 2 = project/rolling
    session_id: Mapped[str | None] = mapped_column(fk("sessions.session_id"))
    content: Mapped[str] = mapped_column(Text)
    token_count: Mapped[int] = mapped_column(Integer)
    target_tokens: Mapped[int] = mapped_column(Integer)
    truncated: Mapped[bool] = mapped_column(Boolean, default=False)  # hard-cut to target by code
    prompt_version: Mapped[str] = mapped_column(String(64))
    llm_model: Mapped[str] = mapped_column(String(128))
    cache_key: Mapped[str] = mapped_column(String(64), index=True)
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow)
    meta: Mapped[dict | None] = mapped_column(JSON)
    __table_args__ = (Index("ix_summaries_scope_kind", "scope_id", "kind"),)


class SummarySource(Base):
    """Provenance of a summary: exactly one of episode / memory / child summary per row."""

    __tablename__ = "summary_sources"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    summary_id: Mapped[str] = mapped_column(fk("summaries.summary_id"), index=True)
    episode_id: Mapped[str | None] = mapped_column(fk("episodes.episode_id"))
    memory_id: Mapped[str | None] = mapped_column(fk("memories.memory_id"))
    child_summary_id: Mapped[str | None] = mapped_column(fk("summaries.summary_id"))
    __table_args__ = (
        CheckConstraint(
            "(CASE WHEN episode_id IS NULL THEN 0 ELSE 1 END) + (CASE WHEN memory_id IS NULL THEN 0 ELSE 1 END)"
            " + (CASE WHEN child_summary_id IS NULL THEN 0 ELSE 1 END) = 1", name="ck_summary_source_one"),
    )


class RelationJudgment(Base):
    """Write-once audit record of one LLM relation classification between two raw memories.

    ``new_memory_id`` was first stated after (or with) ``old_memory_id``. The label is the
    LLM's raw output; deterministic rules decide what it means for storage (see m4_rules).
    Reused across builds and budget sweeps (keyed by pair + prompt + model).
    """

    __tablename__ = "relation_judgments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scope_id: Mapped[str] = mapped_column(String(64))
    new_memory_id: Mapped[str] = mapped_column(fk("memories.memory_id"))
    old_memory_id: Mapped[str] = mapped_column(fk("memories.memory_id"))
    label: Mapped[str] = mapped_column(String(16))
    confidence: Mapped[float] = mapped_column(Float)
    cosine: Mapped[float | None] = mapped_column(Float)
    prompt_version: Mapped[str] = mapped_column(String(64))
    llm_model: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow)
    __table_args__ = (
        Index("ix_judgments_pair", "new_memory_id", "old_memory_id", "prompt_version"),
        Index("ix_judgments_scope", "scope_id"),
    )


class VersionSummary(Base):
    __tablename__ = "version_summaries"
    version_id: Mapped[str] = mapped_column(fk("memory_versions.version_id"), primary_key=True)
    summary_id: Mapped[str] = mapped_column(fk("summaries.summary_id"), primary_key=True)
    storage_tokens: Mapped[int] = mapped_column(Integer)


class VersionEpisode(Base):
    """Verbatim episodes retained by a version (full-history / truncation baselines)."""

    __tablename__ = "version_episodes"
    version_id: Mapped[str] = mapped_column(fk("memory_versions.version_id"), primary_key=True)
    episode_id: Mapped[str] = mapped_column(fk("episodes.episode_id"), primary_key=True)
    storage_tokens: Mapped[int] = mapped_column(Integer)


# Tables that must never be UPDATEd or DELETEd once a row is written.
WRITE_ONCE_TABLES = (
    "episodes",
    "sources",
    "memories",
    "memory_evidence",
    "memory_links",
    "version_activations",
    "compaction_decisions",
    "summaries",
    "summary_sources",
    "relation_judgments",
)
# Tables whose rows may be updated (status/ended_at/storage_tokens while building) but never deleted.
NO_DELETE_TABLES = ("sessions", "memory_versions", "version_members", "experiments",
                    "version_summaries", "version_episodes")
