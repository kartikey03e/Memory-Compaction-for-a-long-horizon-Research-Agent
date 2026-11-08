"""Read-only queries over the authoritative store for the dashboard.

Record reads go through ``Repository``; the few aggregate counts it has no method for are
plain SELECTs on the existing ORM models. Nothing here writes.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sqlalchemy import func, select

from memcomp.db import models as M
from memcomp.repository import Repository
from memcomp.schemas import MemoryRecord, MemoryType, VersionRecord

MEMORY_TYPES = [t.value for t in MemoryType]


def list_scopes(repo: Repository) -> pd.DataFrame:
    """Every scope with its size and last activity, newest first."""
    with repo.db.session() as s:
        ep = dict(s.execute(select(M.Episode.scope_id, func.count()).group_by(M.Episode.scope_id)).all())
        mem = dict(s.execute(select(M.Memory.scope_id, func.count()).group_by(M.Memory.scope_id)).all())
        ver = dict(s.execute(select(M.MemoryVersion.scope_id, func.count()).group_by(M.MemoryVersion.scope_id)).all())
        last = dict(s.execute(select(M.Session.scope_id, func.max(M.Session.started_at)).group_by(M.Session.scope_id)).all())
        active = dict(s.execute(select(M.ActiveVersion.scope_id, M.ActiveVersion.version_id)).all())
    scopes = sorted(set(ep) | set(mem) | set(ver) | set(last))
    df = pd.DataFrame({"scope_id": scopes,
                       "episodes": [ep.get(x, 0) for x in scopes],
                       "memories": [mem.get(x, 0) for x in scopes],
                       "versions": [ver.get(x, 0) for x in scopes],
                       "active_version": [active.get(x) for x in scopes],
                       "last_session": [last.get(x) for x in scopes]})
    return df.sort_values("last_session", ascending=False, na_position="last").reset_index(drop=True)


def global_counts(repo: Repository) -> dict[str, int]:
    with repo.db.session() as s:
        return {"episodes": s.scalar(select(func.count()).select_from(M.Episode)) or 0,
                "memories": s.scalar(select(func.count()).select_from(M.Memory)) or 0,
                "versions": s.scalar(select(func.count()).select_from(M.MemoryVersion)) or 0,
                "scopes": s.scalar(select(func.count(func.distinct(M.Episode.scope_id)))) or 0}


@dataclass
class ScopeOverview:
    scope_id: str
    episodes: int
    sessions: int
    memories: int
    extracted: int
    consolidated: int
    by_type: dict[str, int]
    active: VersionRecord | None
    versions: pd.DataFrame
    activations: pd.DataFrame


def versions_frame(repo: Repository, scope_id: str) -> pd.DataFrame:
    with repo.db.session() as s:
        rows = s.execute(select(M.MemoryVersion.version_id, M.MemoryVersion.strategy, M.MemoryVersion.status,
                                M.MemoryVersion.storage_budget_b, M.MemoryVersion.stored_tokens,
                                M.MemoryVersion.parent_version_id, M.MemoryVersion.created_at,
                                M.MemoryVersion.finalized_at, M.MemoryVersion.error)
                         .where(M.MemoryVersion.scope_id == scope_id)
                         .order_by(M.MemoryVersion.created_at.desc())).all()
        members = dict(s.execute(select(M.VersionMember.version_id, func.count())
                                 .join(M.MemoryVersion, M.MemoryVersion.version_id == M.VersionMember.version_id)
                                 .where(M.MemoryVersion.scope_id == scope_id)
                                 .group_by(M.VersionMember.version_id)).all())
    df = pd.DataFrame(rows, columns=["version_id", "strategy", "status", "budget_b", "stored_tokens", "parent",
                                     "created_at", "finalized_at", "error"])
    df["members"] = df["version_id"].map(lambda v: members.get(v, 0))
    df["utilization"] = df.apply(lambda r: (r.stored_tokens / r.budget_b) if r.budget_b and pd.notna(r.stored_tokens)
                                 else None, axis=1) if len(df) else []
    return df


def scope_overview(repo: Repository, scope_id: str) -> ScopeOverview:
    with repo.db.session() as s:
        episodes = s.scalar(select(func.count()).select_from(M.Episode).where(M.Episode.scope_id == scope_id)) or 0
        sessions = s.scalar(select(func.count()).select_from(M.Session).where(M.Session.scope_id == scope_id)) or 0
        rows = s.execute(select(M.Memory.type, M.Memory.created_by, func.count())
                         .where(M.Memory.scope_id == scope_id).group_by(M.Memory.type, M.Memory.created_by)).all()
    by_type: Counter = Counter()
    extracted = consolidated = 0
    for t, by, n in rows:
        by_type[t] += n
        if by == "extraction":
            extracted += n
        else:
            consolidated += n
    acts = pd.DataFrame(repo.activation_log(scope_id))
    if len(acts):
        acts = acts.iloc[::-1].reset_index(drop=True)
    return ScopeOverview(scope_id, episodes, sessions, extracted + consolidated, extracted, consolidated,
                         {t: by_type.get(t, 0) for t in MEMORY_TYPES}, repo.active_version(scope_id),
                         versions_frame(repo, scope_id), acts)


def memory_frame(repo: Repository, scope_id: str, version_id: str | None = None) -> pd.DataFrame:
    """One row per memory of the scope, with its membership in ``version_id`` (if given)."""
    mems = repo.list_memories(scope_id=scope_id)
    members = {m.memory_id: m for m in repo.list_members(version_id)} if version_id else {}
    ep_ids = [e.episode_id for m in mems for e in m.evidence] + [m.extraction_episode_id for m in mems if m.extraction_episode_id]
    times = repo.episode_times(ep_ids)
    with repo.db.session() as s:
        in_versions = Counter(r[0] for r in s.execute(
            select(M.VersionMember.memory_id).join(M.Memory, M.Memory.memory_id == M.VersionMember.memory_id)
            .where(M.Memory.scope_id == scope_id)).all())
    rows = []
    for m in mems:
        ev = m.evidence[0] if m.evidence else None
        src_ep = ev.episode_id if ev else m.extraction_episode_id
        when = times.get(src_ep, (None, None))[0] if src_ep else None
        mem = members.get(m.memory_id)
        rows.append({
            "memory_id": m.memory_id, "type": m.type.value, "content": m.content, "confidence": m.confidence,
            "origin": m.origin.value, "created_by": m.created_by,
            "validity": mem.validity.value if mem else None,
            "asserted_validity": m.asserted_validity.value if m.asserted_validity else None,
            "importance": mem.importance if mem else None,
            "storage_tokens": mem.storage_tokens if mem else None,
            "in_version": mem is not None,
            "versions": in_versions.get(m.memory_id, 0),
            "source_episode": src_ep, "source_id": ev.source_id if ev else None,
            "evidence": len(m.evidence), "match": ev.match.value if ev else None,
            "timestamp": when, "session_id": m.session_id, "token_count": m.token_count,
        })
    return pd.DataFrame(rows)


@dataclass
class MemoryDetail:
    memory: MemoryRecord
    evidence: list[dict[str, Any]]  # evidence + its episode
    links: list[dict[str, Any]]
    memberships: pd.DataFrame
    parents: list[MemoryRecord]


def memory_detail(repo: Repository, memory_id: str) -> MemoryDetail:
    m = repo.get_memories([memory_id])[0]
    evidence = []
    for e in m.evidence:
        ep = repo.get_episode(e.episode_id)
        evidence.append({"evidence": e, "episode": ep})
    with repo.db.session() as s:
        link_rows = s.execute(select(M.MemoryLink).where((M.MemoryLink.src_id == memory_id) | (M.MemoryLink.dst_id == memory_id))
                              .order_by(M.MemoryLink.id)).scalars().all()
        links = [{"src_id": l.src_id, "dst_id": l.dst_id, "rel": l.rel, "origin": l.origin,
                  "confidence": l.confidence, "version_id": l.version_id} for l in link_rows]
        mem_rows = s.execute(select(M.VersionMember.version_id, M.MemoryVersion.strategy, M.MemoryVersion.storage_budget_b,
                                    M.VersionMember.validity, M.VersionMember.importance, M.VersionMember.storage_tokens,
                                    M.MemoryVersion.created_at)
                             .join(M.MemoryVersion, M.MemoryVersion.version_id == M.VersionMember.version_id)
                             .where(M.VersionMember.memory_id == memory_id)
                             .order_by(M.MemoryVersion.created_at.desc())).all()
    memberships = pd.DataFrame(mem_rows, columns=["version_id", "strategy", "budget_b", "validity", "importance",
                                                  "storage_tokens", "created_at"])
    parent_ids = [l["dst_id"] for l in links if l["src_id"] == memory_id and l["rel"] == "DERIVED_FROM"]
    parents = repo.get_memories(parent_ids) if parent_ids else []
    return MemoryDetail(m, evidence, links, memberships, parents)


def short(memory_id: str, content: str, n: int = 60) -> str:
    c = content if len(content) <= n else content[: n - 1] + "…"
    return f"{c}  ·  {memory_id}"
