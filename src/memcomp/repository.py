"""Relational repository — the only code that writes the authoritative store.

All writes are append-only except: session ``ended_at``, and memberships/status of a
version that is still ``building``. Sealed versions and history are protected by
DB triggers (see ``memcomp.db.immutability``).
"""
from __future__ import annotations

import hashlib
import uuid
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Protocol, Sequence

from sqlalchemy import func, select

from memcomp.db import models as M
from memcomp.db.engine import Database
from memcomp.db.models import utcnow
from memcomp.extraction import ExtractionOutcome
from memcomp.logging_setup import get_logger
from memcomp.schemas import (
    EpisodeRecord,
    EvidenceRecord,
    JudgmentRecord,
    LinkOrigin,
    LinkRecord,
    MemberRecord,
    MemoryRecord,
    NewLink,
    NewMember,
    Role,
    SessionRecord,
    SourceRecord,
    SummaryRecord,
    VersionRecord,
    VersionStatus,
)
from memcomp.tokenizer import QwenTokenizer, render_member_for_storage

log = get_logger("repository")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class NotFoundError(LookupError):
    pass


class VersionStateError(RuntimeError):
    pass


class BudgetExceededError(VersionStateError):
    pass


# ---------------------------------------------------------------------------
# Version snapshot handed to derived-store projectors (graph, vector, ...)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SnapshotMember:
    memory: MemoryRecord
    validity: str
    importance: float
    storage_tokens: int


@dataclass(frozen=True)
class SnapshotEpisode:
    episode: EpisodeRecord
    storage_tokens: int


@dataclass(frozen=True)
class SnapshotSummary:
    summary: SummaryRecord
    storage_tokens: int


@dataclass(frozen=True)
class VersionSnapshot:
    """Everything a version retains. Unit keys: ``m:<memory_id>``, ``s:<summary_id>``, ``e:<episode_id>``."""

    version: VersionRecord
    members: tuple[SnapshotMember, ...]
    links: tuple[LinkRecord, ...]  # only links whose both ends are members
    summaries: tuple[SnapshotSummary, ...] = ()
    episodes: tuple[SnapshotEpisode, ...] = ()
    texts: dict[str, str] = field(default_factory=dict)  # rendered retained text per unit


# A renderer turns a snapshot into the exact retained text of each unit. Its token
# count is the unit's storage cost; the same text is what retrieval may show the LLM.
Renderer = Callable[[VersionSnapshot], dict[str, str]]


class Projector(Protocol):
    """A derived store (Neo4j/NetworkX/FAISS). Must be rebuildable from a snapshot."""

    name: str

    def project(self, snapshot: VersionSnapshot) -> None: ...

    def verify(self, snapshot: VersionSnapshot) -> None:
        """Raise if the projection does not exactly reflect the snapshot."""
        ...


class Repository:
    def __init__(self, db: Database, tokenizer: QwenTokenizer):
        self.db = db
        self.tok = tokenizer

    # ------------------------------------------------------------------ sessions
    def create_session(self, scope_id: str, title: str | None = None,
                       meta: dict[str, Any] | None = None) -> SessionRecord:
        with self.db.session() as s:
            row = M.Session(session_id=new_id("s"), scope_id=scope_id, title=title, meta=meta or {})
            s.add(row)
            s.flush()
            return SessionRecord.model_validate(row)

    def end_session(self, session_id: str) -> SessionRecord:
        with self.db.session() as s:
            row = s.get(M.Session, session_id)
            if row is None:
                raise NotFoundError(session_id)
            if row.ended_at is None:
                row.ended_at = utcnow()
            s.flush()
            return SessionRecord.model_validate(row)

    def get_session(self, session_id: str) -> SessionRecord:
        with self.db.session() as s:
            row = s.get(M.Session, session_id)
            if row is None:
                raise NotFoundError(session_id)
            return SessionRecord.model_validate(row)

    def list_sessions(self, scope_id: str | None = None) -> list[SessionRecord]:
        with self.db.session() as s:
            q = select(M.Session).order_by(M.Session.started_at)
            if scope_id:
                q = q.where(M.Session.scope_id == scope_id)
            return [SessionRecord.model_validate(r) for r in s.scalars(q)]

    # ------------------------------------------------------------------ sources
    def add_source(self, kind: str, *, uri: str | None = None, title: str | None = None,
                   content: str | None = None, meta: dict[str, Any] | None = None) -> SourceRecord:
        with self.db.session() as s:
            row = M.Source(source_id=new_id("src"), kind=kind, uri=uri, title=title,
                           content_hash=sha256(content) if content is not None else None, meta=meta or {})
            s.add(row)
            s.flush()
            return SourceRecord.model_validate(row)

    def find_source(self, kind: str, uri: str) -> tuple[SourceRecord, dict[str, Any]] | None:
        with self.db.session() as s:
            row = s.scalars(select(M.Source).where(M.Source.kind == kind, M.Source.uri == uri)
                            .order_by(M.Source.created_at).limit(1)).first()
            return (SourceRecord.model_validate(row), dict(row.meta or {})) if row else None

    # ------------------------------------------------------------------ experiments
    def create_experiment(self, name: str, config: dict[str, Any], config_hash: str,
                          notes: str | None = None) -> str:
        with self.db.session() as s:
            eid = new_id("exp")
            s.add(M.Experiment(experiment_id=eid, name=name, config=config, config_hash=config_hash, notes=notes))
            return eid

    def get_experiment(self, experiment_id: str) -> dict[str, Any]:
        with self.db.session() as s:
            r = s.get(M.Experiment, experiment_id)
            if r is None:
                raise NotFoundError(experiment_id)
            return {"experiment_id": r.experiment_id, "name": r.name, "config": r.config,
                    "config_hash": r.config_hash, "created_at": r.created_at, "notes": r.notes}

    # ------------------------------------------------------------------ episodes
    def record_episode(self, session_id: str, role: Role | str, content: str,
                       source_id: str | None = None, occurred_at: Any = None) -> EpisodeRecord:
        """Append an immutable episode with the next turn index of its session.

        ``occurred_at``: when it happened at its source (e.g. a dataset's session date); naive UTC.
        """
        role = Role(role)
        if not content:
            raise ValueError("Episode content must not be empty")
        with self.db.session() as s:
            sess = s.get(M.Session, session_id)
            if sess is None:
                raise NotFoundError(f"session {session_id}")
            if sess.ended_at is not None:
                raise VersionStateError(f"session {session_id} has ended")
            nxt = s.scalar(select(func.coalesce(func.max(M.Episode.turn_idx), -1) + 1)
                           .where(M.Episode.session_id == session_id))
            row = M.Episode(episode_id=new_id("ep"), session_id=session_id, scope_id=sess.scope_id,
                            turn_idx=nxt, role=role.value, content=content, content_hash=sha256(content),
                            token_count=self.tok.count(content), source_id=source_id,
                            occurred_at=occurred_at)
            s.add(row)
            s.flush()
            return EpisodeRecord.model_validate(row)

    def get_episode(self, episode_id: str) -> EpisodeRecord:
        with self.db.session() as s:
            row = s.get(M.Episode, episode_id)
            if row is None:
                raise NotFoundError(episode_id)
            return EpisodeRecord.model_validate(row)

    def list_episodes(self, *, session_id: str | None = None, scope_id: str | None = None) -> list[EpisodeRecord]:
        with self.db.session() as s:
            q = select(M.Episode).order_by(func.coalesce(M.Episode.occurred_at, M.Episode.created_at),
                                           M.Episode.created_at, M.Episode.turn_idx)
            if session_id:
                q = q.where(M.Episode.session_id == session_id)
            if scope_id:
                q = q.where(M.Episode.scope_id == scope_id)
            return [EpisodeRecord.model_validate(r) for r in s.scalars(q)]

    # ------------------------------------------------------------------ memories
    def save_extraction(self, outcome: ExtractionOutcome) -> list[str]:
        """Persist extracted memories + evidence + intra-batch links in one transaction."""
        if not outcome.memories:
            return []
        with self.db.session() as s:
            ep = s.get(M.Episode, outcome.episode_id)
            if ep is None:
                raise NotFoundError(outcome.episode_id)
            ids = [new_id("m") for _ in outcome.memories]
            for mid, pm in zip(ids, outcome.memories):
                meta = {"llm_origin": pm.llm_origin.value} if pm.llm_origin else None
                s.add(M.Memory(
                    memory_id=mid, scope_id=ep.scope_id, session_id=ep.session_id, type=pm.type.value,
                    content=pm.content, origin=pm.origin.value, confidence=pm.confidence,
                    asserted_validity=pm.asserted_validity.value, created_by="extraction",
                    extraction_episode_id=ep.episode_id, prompt_version=outcome.prompt_id,
                    llm_model=outcome.llm_model, content_hash=sha256(pm.content),
                    token_count=self.tok.count(pm.content), meta=meta))
            s.flush()
            for mid, pm in zip(ids, outcome.memories):
                ev = pm.evidence
                s.add(M.MemoryEvidence(memory_id=mid, episode_id=ep.episode_id, source_id=ep.source_id,
                                       span_start=ev.span_start, span_end=ev.span_end, quote=ev.quote,
                                       match=ev.match.value))
                for rel, j in pm.relations:
                    s.add(M.MemoryLink(src_id=mid, dst_id=ids[j], rel=rel.value, version_id=None,
                                       origin=LinkOrigin.EXTRACTION.value, confidence=pm.confidence))
            return ids

    def _evidence_for(self, s, memory_ids: Sequence[str]) -> dict[str, list[EvidenceRecord]]:
        out: dict[str, list[EvidenceRecord]] = defaultdict(list)
        if memory_ids:
            q = select(M.MemoryEvidence).where(M.MemoryEvidence.memory_id.in_(memory_ids)).order_by(M.MemoryEvidence.id)
            for ev in s.scalars(q):
                out[ev.memory_id].append(EvidenceRecord.model_validate(ev))
        return out

    def _to_memory(self, row: M.Memory, ev: list[EvidenceRecord]) -> MemoryRecord:
        return MemoryRecord.model_validate({**{c: getattr(row, c) for c in MemoryRecord.model_fields
                                               if c != "evidence"}, "evidence": tuple(ev)})

    def get_memories(self, memory_ids: Sequence[str]) -> list[MemoryRecord]:
        with self.db.session() as s:
            rows = {r.memory_id: r for r in s.scalars(select(M.Memory).where(M.Memory.memory_id.in_(memory_ids)))}
            missing = set(memory_ids) - rows.keys()
            if missing:
                raise NotFoundError(f"memories {sorted(missing)}")
            ev = self._evidence_for(s, list(memory_ids))
            return [self._to_memory(rows[i], ev[i]) for i in memory_ids]

    def list_memories(self, *, scope_id: str | None = None, session_id: str | None = None,
                      created_by: str | None = None) -> list[MemoryRecord]:
        """``created_by='extraction'`` gives the shared input pool every method builds from."""
        with self.db.session() as s:
            q = select(M.Memory).order_by(M.Memory.created_at, M.Memory.memory_id)
            if scope_id:
                q = q.where(M.Memory.scope_id == scope_id)
            if session_id:
                q = q.where(M.Memory.session_id == session_id)
            if created_by:
                q = q.where(M.Memory.created_by == created_by)
            rows = list(s.scalars(q))
            ev = self._evidence_for(s, [r.memory_id for r in rows])
            return [self._to_memory(r, ev[r.memory_id]) for r in rows]

    def episode_times(self, episode_ids: Iterable[str]) -> dict[str, tuple[Any, str]]:
        """episode_id -> (source time, session_id); source time = COALESCE(occurred_at, created_at)."""
        ids = list(set(episode_ids))
        if not ids:
            return {}
        with self.db.session() as s:
            rows = s.execute(select(M.Episode.episode_id,
                                    func.coalesce(M.Episode.occurred_at, M.Episode.created_at), M.Episode.session_id)
                             .where(M.Episode.episode_id.in_(ids))).all()
            return {r[0]: (r[1], r[2]) for r in rows}

    # ------------------------------------------------------------------ M-IV support
    def find_judgments(self, pairs: Iterable[tuple[str, str]], prompt_version: str,
                       llm_model: str) -> dict[tuple[str, str], JudgmentRecord]:
        """Cached LLM relation judgments for (new, old) pairs."""
        pairs = list(pairs)
        if not pairs:
            return {}
        news = {n for n, _ in pairs}
        with self.db.session() as s:
            q = (select(M.RelationJudgment).where(M.RelationJudgment.new_memory_id.in_(news),
                                                  M.RelationJudgment.prompt_version == prompt_version,
                                                  M.RelationJudgment.llm_model == llm_model)
                 .order_by(M.RelationJudgment.id))
            want = set(pairs)
            out: dict[tuple[str, str], JudgmentRecord] = {}
            for r in s.scalars(q):
                key = (r.new_memory_id, r.old_memory_id)
                if key in want and key not in out:
                    out[key] = JudgmentRecord.model_validate(r)
            return out

    def save_judgments(self, scope_id: str, judgments: Sequence[JudgmentRecord]) -> int:
        with self.db.session() as s:
            for j in judgments:
                s.add(M.RelationJudgment(scope_id=scope_id, new_memory_id=j.new_memory_id,
                                         old_memory_id=j.old_memory_id, label=j.label.value,
                                         confidence=j.confidence, cosine=j.cosine,
                                         prompt_version=j.prompt_version, llm_model=j.llm_model))
            return len(judgments)

    def consolidate(self, *, scope_id: str, parents: Sequence[MemoryRecord], representative: MemoryRecord,
                    key: str, method: str) -> MemoryRecord:
        """Create (or reuse, by ``key``) a consolidated memory for a cluster of paraphrases.

        Content/type come from ``representative`` (no LLM rewriting, so exact values are kept);
        evidence is the union of all parents' evidence; lineage via ``DERIVED_FROM`` links.
        Parents are never modified.
        """
        with self.db.session() as s:
            for row in s.scalars(select(M.Memory).where(M.Memory.scope_id == scope_id,
                                                        M.Memory.created_by == "consolidation",
                                                        M.Memory.content_hash == sha256(representative.content))):
                if (row.meta or {}).get("consolidation_key") == key:
                    ev = self._evidence_for(s, [row.memory_id])
                    return self._to_memory(row, ev[row.memory_id])
            mid = new_id("m")
            origin = ("source_stated" if any(p.origin.value == "source_stated" for p in parents)
                      else "model_inferred")
            row = M.Memory(memory_id=mid, scope_id=scope_id, session_id=representative.session_id,
                           type=representative.type.value, content=representative.content, origin=origin,
                           confidence=max(p.confidence for p in parents),
                           asserted_validity=(representative.asserted_validity.value
                                              if representative.asserted_validity else None),
                           created_by="consolidation", extraction_episode_id=None,
                           prompt_version=representative.prompt_version, llm_model=representative.llm_model,
                           content_hash=sha256(representative.content),
                           token_count=self.tok.count(representative.content),
                           meta={"consolidation_key": key, "method": method,
                                 "parents": [p.memory_id for p in parents],
                                 "representative": representative.memory_id})
            s.add(row)
            s.flush()
            seen = set()
            for p in parents:
                for e in p.evidence:
                    k = (e.episode_id, e.span_start, e.span_end, e.quote)
                    if k in seen:
                        continue
                    seen.add(k)
                    s.add(M.MemoryEvidence(memory_id=mid, episode_id=e.episode_id, source_id=e.source_id,
                                           span_start=e.span_start, span_end=e.span_end, quote=e.quote,
                                           match=e.match.value))
                s.add(M.MemoryLink(src_id=mid, dst_id=p.memory_id, rel="DERIVED_FROM", version_id=None,
                                   origin=LinkOrigin.CONSOLIDATION.value, confidence=1.0))
            s.flush()
            ev = self._evidence_for(s, [mid])
            return self._to_memory(row, ev[mid])

    def list_links(self, memory_ids: Iterable[str], version_id: str | None = None) -> list[LinkRecord]:
        """Links among ``memory_ids``: scope-wide (version NULL) plus those of ``version_id``."""
        ids = list(memory_ids)
        if not ids:
            return []
        with self.db.session() as s:
            q = select(M.MemoryLink).where(M.MemoryLink.src_id.in_(ids), M.MemoryLink.dst_id.in_(ids))
            cond = M.MemoryLink.version_id.is_(None)
            if version_id:
                cond = cond | (M.MemoryLink.version_id == version_id)
            q = q.where(cond).order_by(M.MemoryLink.id)
            return [LinkRecord.model_validate(r) for r in s.scalars(q)]

    # ------------------------------------------------------------------ versions
    def create_version(self, *, scope_id: str, strategy: str, config: dict[str, Any], config_hash: str,
                       storage_budget_b: int | None, parent_version_id: str | None = None,
                       llm_model: str | None = None, llm_digest: str | None = None,
                       embedding_model: str | None = None,
                       prompt_versions: dict[str, Any] | None = None) -> VersionRecord:
        with self.db.session() as s:
            if parent_version_id and s.get(M.MemoryVersion, parent_version_id) is None:
                raise NotFoundError(f"parent version {parent_version_id}")
            row = M.MemoryVersion(
                version_id=new_id("v"), scope_id=scope_id, strategy=strategy, status=VersionStatus.BUILDING.value,
                parent_version_id=parent_version_id, storage_budget_b=storage_budget_b, config=config,
                config_hash=config_hash, llm_model=llm_model, llm_digest=llm_digest,
                tokenizer_name=self.tok.info.name, tokenizer_revision=self.tok.info.revision,
                embedding_model=embedding_model, prompt_versions=prompt_versions)
            s.add(row)
            s.flush()
            return VersionRecord.model_validate(row)

    def get_version(self, version_id: str) -> VersionRecord:
        with self.db.session() as s:
            row = s.get(M.MemoryVersion, version_id)
            if row is None:
                raise NotFoundError(version_id)
            return VersionRecord.model_validate(row)

    def _building(self, s, version_id: str) -> M.MemoryVersion:
        v = s.get(M.MemoryVersion, version_id)
        if v is None:
            raise NotFoundError(version_id)
        if v.status != VersionStatus.BUILDING.value:
            raise VersionStateError(f"version {version_id} is {v.status}; it is sealed")
        return v

    def add_members(self, version_id: str, members: Sequence[NewMember]) -> int:
        with self.db.session() as s:
            v = self._building(s, version_id)
            ids = [m.memory_id for m in members]
            rows = s.scalars(select(M.Memory).where(M.Memory.memory_id.in_(ids))).all()
            bad = [r.memory_id for r in rows if r.scope_id != v.scope_id]
            if len(rows) != len(set(ids)) or bad:
                raise VersionStateError(f"unknown or out-of-scope memories: {bad or set(ids) - {r.memory_id for r in rows}}")
            for m in members:
                s.add(M.VersionMember(version_id=version_id, memory_id=m.memory_id, validity=m.validity.value,
                                      importance=m.importance, storage_tokens=0))
            return len(members)

    def add_version_links(self, version_id: str, links: Sequence[NewLink]) -> int:
        with self.db.session() as s:
            self._building(s, version_id)
            for l in links:
                s.add(M.MemoryLink(src_id=l.src_id, dst_id=l.dst_id, rel=l.rel.value, version_id=version_id,
                                   origin=l.origin.value, confidence=l.confidence))
            return len(links)

    def record_decisions(self, version_id: str, decisions: Sequence[dict[str, Any]]) -> int:
        with self.db.session() as s:
            for d in decisions:
                s.add(M.CompactionDecision(version_id=version_id, **d))
            return len(decisions)

    def add_version_episodes(self, version_id: str, episode_ids: Sequence[str]) -> int:
        with self.db.session() as s:
            v = self._building(s, version_id)
            rows = s.scalars(select(M.Episode).where(M.Episode.episode_id.in_(episode_ids))).all()
            if len(rows) != len(set(episode_ids)) or any(r.scope_id != v.scope_id for r in rows):
                raise VersionStateError("unknown or out-of-scope episodes")
            for eid in episode_ids:
                s.add(M.VersionEpisode(version_id=version_id, episode_id=eid, storage_tokens=0))
            return len(episode_ids)

    def add_version_summaries(self, version_id: str, summary_ids: Sequence[str]) -> int:
        with self.db.session() as s:
            v = self._building(s, version_id)
            rows = s.scalars(select(M.Summary).where(M.Summary.summary_id.in_(summary_ids))).all()
            if len(rows) != len(set(summary_ids)) or any(r.scope_id != v.scope_id for r in rows):
                raise VersionStateError("unknown or out-of-scope summaries")
            for sid in summary_ids:
                s.add(M.VersionSummary(version_id=version_id, summary_id=sid, storage_tokens=0))
            return len(summary_ids)

    # ------------------------------------------------------------------ summaries
    def find_summary(self, cache_key: str) -> SummaryRecord | None:
        """Reuse an identical summary (same inputs, prompt, model and target length)."""
        with self.db.session() as s:
            row = s.scalars(select(M.Summary).where(M.Summary.cache_key == cache_key)
                            .order_by(M.Summary.created_at).limit(1)).first()
            return SummaryRecord.model_validate(row) if row else None

    def save_summary(self, *, scope_id: str, kind: str, level: int, content: str, target_tokens: int,
                     truncated: bool, prompt_version: str, llm_model: str, cache_key: str,
                     sources: Sequence[tuple[str, str]], session_id: str | None = None,
                     meta: dict[str, Any] | None = None) -> SummaryRecord:
        """Persist a write-once summary with its provenance.

        ``sources``: ``("episode"|"memory"|"summary", id)`` pairs it was generated from.
        """
        col = {"episode": "episode_id", "memory": "memory_id", "summary": "child_summary_id"}
        with self.db.session() as s:
            row = M.Summary(summary_id=new_id("sum"), scope_id=scope_id, kind=kind, level=level,
                            session_id=session_id, content=content, token_count=self.tok.count(content),
                            target_tokens=target_tokens, truncated=truncated, prompt_version=prompt_version,
                            llm_model=llm_model, cache_key=cache_key, meta=meta)
            s.add(row)
            s.flush()
            for kind_, ref in sources:
                s.add(M.SummarySource(summary_id=row.summary_id, **{col[kind_]: ref}))
            return SummaryRecord.model_validate(row)

    def summary_sources(self, summary_id: str) -> list[tuple[str, str]]:
        with self.db.session() as s:
            q = select(M.SummarySource).where(M.SummarySource.summary_id == summary_id).order_by(M.SummarySource.id)
            out = []
            for r in s.scalars(q):
                if r.episode_id:
                    out.append(("episode", r.episode_id))
                elif r.memory_id:
                    out.append(("memory", r.memory_id))
                else:
                    out.append(("summary", r.child_summary_id))
            return out

    def list_decisions(self, version_id: str) -> list[dict[str, Any]]:
        with self.db.session() as s:
            q = select(M.CompactionDecision).where(M.CompactionDecision.version_id == version_id).order_by(M.CompactionDecision.id)
            return [{"memory_id": r.memory_id, "action": r.action, "reason": r.reason, "score": r.score,
                     "details": r.details} for r in s.scalars(q)]

    def list_members(self, version_id: str) -> list[MemberRecord]:
        with self.db.session() as s:
            q = select(M.VersionMember).where(M.VersionMember.version_id == version_id).order_by(M.VersionMember.memory_id)
            return [MemberRecord.model_validate(r) for r in s.scalars(q)]

    def snapshot(self, version_id: str) -> VersionSnapshot:
        """Full, self-contained view of a version (used for token accounting and projection)."""
        version = self.get_version(version_id)
        members = self.list_members(version_id)
        mems = {m.memory_id: m for m in self.get_memories([m.memory_id for m in members])} if members else {}
        links = self.list_links(mems.keys(), version_id)
        if (version.config or {}).get("link_scope") == "version":
            # Methods that decide every edge themselves (M-IV) ignore scope-wide extraction links.
            links = [l for l in links if l.version_id == version_id]
        with self.db.session() as s:
            eps = s.execute(select(M.Episode, M.VersionEpisode.storage_tokens)
                            .join(M.VersionEpisode, M.VersionEpisode.episode_id == M.Episode.episode_id)
                            .where(M.VersionEpisode.version_id == version_id)
                            .order_by(M.Episode.created_at, M.Episode.turn_idx)).all()
            sums = s.execute(select(M.Summary, M.VersionSummary.storage_tokens)
                             .join(M.VersionSummary, M.VersionSummary.summary_id == M.Summary.summary_id)
                             .where(M.VersionSummary.version_id == version_id)
                             .order_by(M.Summary.level.desc(), M.Summary.created_at)).all()
            episodes = tuple(SnapshotEpisode(EpisodeRecord.model_validate(e), n) for e, n in eps)
            summaries = tuple(SnapshotSummary(SummaryRecord.model_validate(x), n) for x, n in sums)
        return VersionSnapshot(
            version=version,
            members=tuple(SnapshotMember(mems[m.memory_id], m.validity.value, m.importance, m.storage_tokens)
                          for m in members),
            links=tuple(links), summaries=summaries, episodes=episodes)

    def storage_text(self, snap: VersionSnapshot) -> dict[str, str]:
        """Canonical (full-structure) renderer: content + type/validity/origin + provenance + owned links.

        Used by ``uncompacted`` versions; memory methods supply their own renderers.
        """
        out_links: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for l in snap.links:
            out_links[l.src_id].append((l.rel.value, l.dst_id))
        return {
            "m:" + m.memory.memory_id: render_member_for_storage(
                memory_id=m.memory.memory_id, type=m.memory.type.value, validity=m.validity,
                origin=m.memory.origin.value, content=m.memory.content,
                evidence_refs=sorted({e.episode_id for e in m.memory.evidence}),
                links=out_links[m.memory.memory_id])
            for m in snap.members
        }

    def render_snapshot(self, version_id: str, renderer: Renderer | None = None) -> VersionSnapshot:
        """Snapshot with ``texts`` filled by ``renderer`` (default: canonical full structure)."""
        snap = self.snapshot(version_id)
        texts = (renderer or self.storage_text)(snap)
        expected = ({"m:" + m.memory.memory_id for m in snap.members}
                    | {"s:" + x.summary.summary_id for x in snap.summaries}
                    | {"e:" + e.episode.episode_id for e in snap.episodes})
        if set(texts) != expected:  # every retained unit must be rendered (and charged)
            raise VersionStateError(f"renderer covered {len(texts)} units, version has {len(expected)}")
        return replace(snap, texts=texts)

    def finalize_version(self, version_id: str, projectors: Sequence[Projector] = (),
                         renderer: Renderer | None = None) -> VersionRecord:
        """Seal a version: count storage tokens, enforce B, project + verify derived stores.

        Storage cost of each unit = Qwen tokens of its rendered text; the version's
        ``stored_tokens`` is their sum. Becomes READY only if every step succeeds;
        otherwise FAILED (never activatable).
        """
        snap = self.snapshot(version_id)
        if snap.version.status != VersionStatus.BUILDING:
            raise VersionStateError(f"version {version_id} is {snap.version.status}")
        total = 0
        try:
            snap = self.render_snapshot(version_id, renderer)
            counts = {k: self.tok.count(t) for k, t in snap.texts.items()}
            total = sum(counts.values())
            with self.db.session() as s:
                for key, n in counts.items():
                    kind, ref = key.split(":", 1)
                    model = {"m": M.VersionMember, "s": M.VersionSummary, "e": M.VersionEpisode}[kind]
                    s.get(model, (version_id, ref)).storage_tokens = n
                s.get(M.MemoryVersion, version_id).stored_tokens = total
            b = snap.version.storage_budget_b
            if b is not None and total > b:
                raise BudgetExceededError(f"stored {total} tokens > B={b}")
            snap = self.render_snapshot(version_id, renderer)
            for p in projectors:
                p.project(snap)
                p.verify(snap)
        except Exception as e:
            with self.db.session() as s:
                v = s.get(M.MemoryVersion, version_id)
                v.status, v.error, v.finalized_at = VersionStatus.FAILED.value, f"{type(e).__name__}: {e}"[:4000], utcnow()
            log.error("Version %s FAILED: %s", version_id, e)
            raise
        with self.db.session() as s:
            v = s.get(M.MemoryVersion, version_id)
            v.status, v.finalized_at = VersionStatus.READY.value, utcnow()
        log.info("Version %s READY (%d members, %d tokens, projectors=%s)", version_id,
                 len(snap.members), total, [p.name for p in projectors])
        return self.get_version(version_id)

    # ------------------------------------------------------------------ activation
    def activate(self, version_id: str, reason: str | None = None, *, _action: str = "activate") -> VersionRecord:
        """Atomically make a READY version the single active version of its scope."""
        with self.db.session() as s:
            v = s.get(M.MemoryVersion, version_id)
            if v is None:
                raise NotFoundError(version_id)
            if v.status != VersionStatus.READY.value:
                raise VersionStateError(f"only READY versions can be activated ({version_id} is {v.status})")
            cur = s.get(M.ActiveVersion, v.scope_id, with_for_update=True)
            prev = cur.version_id if cur else None
            if prev == version_id:
                return VersionRecord.model_validate(v)
            if cur is None:
                s.add(M.ActiveVersion(scope_id=v.scope_id, version_id=version_id))
            else:
                cur.version_id, cur.activated_at = version_id, utcnow()
            s.add(M.VersionActivation(scope_id=v.scope_id, version_id=version_id, previous_version_id=prev,
                                      action=_action, reason=reason))
            s.flush()
            log.info("Scope %s: active version %s -> %s (%s)", v.scope_id, prev, version_id, _action)
            return VersionRecord.model_validate(v)

    def active_version(self, scope_id: str) -> VersionRecord | None:
        with self.db.session() as s:
            cur = s.get(M.ActiveVersion, scope_id)
            return VersionRecord.model_validate(s.get(M.MemoryVersion, cur.version_id)) if cur else None

    def rollback_target(self, scope_id: str) -> str:
        """The version that was active before the current one."""
        with self.db.session() as s:
            last = s.scalars(select(M.VersionActivation).where(M.VersionActivation.scope_id == scope_id)
                             .order_by(M.VersionActivation.id.desc()).limit(1)).first()
            if last is None or last.previous_version_id is None:
                raise VersionStateError(f"scope {scope_id} has no previous version to roll back to")
            return last.previous_version_id

    def rollback(self, scope_id: str, reason: str | None = None) -> VersionRecord:
        """Re-activate the version that was active before the current one (no store checks;
        use ``VersionManager.rollback`` to also verify derived stores)."""
        return self.activate(self.rollback_target(scope_id), reason or "rollback", _action="rollback")

    def activation_log(self, scope_id: str) -> list[dict[str, Any]]:
        with self.db.session() as s:
            q = select(M.VersionActivation).where(M.VersionActivation.scope_id == scope_id).order_by(M.VersionActivation.id)
            return [{"version_id": r.version_id, "previous": r.previous_version_id, "action": r.action,
                     "reason": r.reason, "at": r.activated_at} for r in s.scalars(q)]
