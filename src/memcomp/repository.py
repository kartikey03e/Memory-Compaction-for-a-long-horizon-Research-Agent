"""Relational repository — the only code that writes the authoritative store.

All writes are append-only except: session ``ended_at``, and memberships/status of a
version that is still ``building``. Sealed versions and history are protected by
DB triggers (see ``memcomp.db.immutability``).
"""
from __future__ import annotations

import hashlib
import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Protocol, Sequence

from sqlalchemy import func, select

from memcomp.db import models as M
from memcomp.db.engine import Database
from memcomp.db.models import utcnow
from memcomp.extraction import ExtractionOutcome
from memcomp.logging_setup import get_logger
from memcomp.schemas import (
    EpisodeRecord,
    EvidenceRecord,
    LinkOrigin,
    LinkRecord,
    MemberRecord,
    MemoryRecord,
    NewLink,
    NewMember,
    Role,
    SessionRecord,
    SourceRecord,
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
class VersionSnapshot:
    version: VersionRecord
    members: tuple[SnapshotMember, ...]
    links: tuple[LinkRecord, ...]  # only links whose both ends are members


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

    # ------------------------------------------------------------------ episodes
    def record_episode(self, session_id: str, role: Role | str, content: str,
                       source_id: str | None = None) -> EpisodeRecord:
        """Append an immutable episode with the next turn index of its session."""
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
                            token_count=self.tok.count(content), source_id=source_id)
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
            q = select(M.Episode).order_by(M.Episode.created_at, M.Episode.turn_idx)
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

    def list_memories(self, *, scope_id: str | None = None, session_id: str | None = None) -> list[MemoryRecord]:
        with self.db.session() as s:
            q = select(M.Memory).order_by(M.Memory.created_at, M.Memory.memory_id)
            if scope_id:
                q = q.where(M.Memory.scope_id == scope_id)
            if session_id:
                q = q.where(M.Memory.session_id == session_id)
            rows = list(s.scalars(q))
            ev = self._evidence_for(s, [r.memory_id for r in rows])
            return [self._to_memory(r, ev[r.memory_id]) for r in rows]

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

    def list_members(self, version_id: str) -> list[MemberRecord]:
        with self.db.session() as s:
            q = select(M.VersionMember).where(M.VersionMember.version_id == version_id).order_by(M.VersionMember.memory_id)
            return [MemberRecord.model_validate(r) for r in s.scalars(q)]

    def snapshot(self, version_id: str) -> VersionSnapshot:
        """Full, self-contained view of a version (used for token accounting and projection)."""
        version = self.get_version(version_id)
        members = self.list_members(version_id)
        mems = {m.memory_id: m for m in self.get_memories([m.memory_id for m in members])}
        links = self.list_links(mems.keys(), version_id)
        return VersionSnapshot(
            version=version,
            members=tuple(SnapshotMember(mems[m.memory_id], m.validity.value, m.importance, m.storage_tokens)
                          for m in members),
            links=tuple(links))

    def storage_text(self, snap: VersionSnapshot) -> dict[str, str]:
        """Canonical retained text per member (content + provenance + owned links)."""
        out_links: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for l in snap.links:
            out_links[l.src_id].append((l.rel.value, l.dst_id))
        return {
            m.memory.memory_id: render_member_for_storage(
                memory_id=m.memory.memory_id, type=m.memory.type.value, validity=m.validity,
                origin=m.memory.origin.value, content=m.memory.content,
                evidence_refs=sorted({e.episode_id for e in m.memory.evidence}),
                links=out_links[m.memory.memory_id])
            for m in snap.members
        }

    def finalize_version(self, version_id: str, projectors: Sequence[Projector] = ()) -> VersionRecord:
        """Seal a version: count storage tokens, enforce B, project + verify derived stores.

        Becomes READY only if every step succeeds; otherwise FAILED (never activatable).
        """
        snap = self.snapshot(version_id)
        if snap.version.status != VersionStatus.BUILDING:
            raise VersionStateError(f"version {version_id} is {snap.version.status}")
        try:
            texts = self.storage_text(snap)
            per_member = {mid: self.tok.count(t) for mid, t in texts.items()}
            total = sum(per_member.values())
            with self.db.session() as s:
                for mid, n in per_member.items():
                    s.get(M.VersionMember, (version_id, mid)).storage_tokens = n
                s.get(M.MemoryVersion, version_id).stored_tokens = total
            b = snap.version.storage_budget_b
            if b is not None and total > b:
                raise BudgetExceededError(f"stored {total} tokens > B={b}")
            snap = self.snapshot(version_id)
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

    def rollback(self, scope_id: str, reason: str | None = None) -> VersionRecord:
        """Re-activate the version that was active before the current one."""
        with self.db.session() as s:
            last = s.scalars(select(M.VersionActivation).where(M.VersionActivation.scope_id == scope_id)
                             .order_by(M.VersionActivation.id.desc()).limit(1)).first()
            if last is None or last.previous_version_id is None:
                raise VersionStateError(f"scope {scope_id} has no previous version to roll back to")
            target = last.previous_version_id
        return self.activate(target, reason or "rollback", _action="rollback")

    def activation_log(self, scope_id: str) -> list[dict[str, Any]]:
        with self.db.session() as s:
            q = select(M.VersionActivation).where(M.VersionActivation.scope_id == scope_id).order_by(M.VersionActivation.id)
            return [{"version_id": r.version_id, "previous": r.previous_version_id, "action": r.action,
                     "reason": r.reason, "at": r.activated_at} for r in s.scalars(q)]
