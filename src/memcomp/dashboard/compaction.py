"""Compaction control: run the EXISTING method builds and inspect their decisions.

``run_compaction`` calls ``VersionManager.method(name).build`` (the same path the agent and the
benchmark runner use) and, if asked, ``VersionManager.activate``, which verifies every derived
store before the active pointer moves. There is no second compaction implementation here.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import pandas as pd

from memcomp.methods import REGISTRY
from memcomp.repository import Repository

# Methods offered in the UI: label, and whether the build itself calls Qwen (relation labels or summaries).
# Reference baselines are listed last.
METHOD_INFO = {
    "M-IV2": ("M-IV′: provenance-aware graph, compact units", False),
    "M-IV": ("M-IV: provenance graph with LLM relation labels", True),
    "M-III": ("M-III: hierarchical summaries + typed claims", True),
    "M-II": ("M-II: typed flat memory", False),
    "M-I": ("M-I: vector-only memory", False),
    "naive_summary": ("Naive rolling summary", True),
    "truncation": ("Truncation: most recent episodes", False),
    "uncompacted": ("Uncompacted: every claim (ignores B)", False),
    "full_history": ("Full history: every episode (ignores B)", False),
}


def available_methods() -> list[str]:
    return [m for m in METHOD_INFO if m in REGISTRY]


def method_needs(name: str) -> tuple[bool, bool]:
    cls = REGISTRY[name]
    return bool(getattr(cls, "uses_llm", False)), bool(getattr(cls, "uses_embeddings", False))


@dataclass
class CompactionResult:
    version_id: str
    strategy: str
    status: str
    stored_tokens: int | None
    budget_b: int | None
    seconds: float
    activated: bool
    activation_error: str | None = None


def run_compaction(versions, repo: Repository, scope_id: str, method: str, budget_b: int, *,
                   activate: bool) -> CompactionResult:
    parent = repo.active_version(scope_id)
    t0 = time.perf_counter()
    v = versions.method(method).build(scope_id, budget_b, parent_version_id=parent.version_id if parent else None)
    secs = time.perf_counter() - t0
    activated, err = False, None
    if activate:
        try:
            versions.activate(v.version_id, reason=f"dashboard: {method} B={budget_b}")
            activated = True
        except Exception as e:  # noqa: BLE001  (refused activation leaves the previous version active)
            err = f"{type(e).__name__}: {e}"[:400]
    v = repo.get_version(v.version_id)
    return CompactionResult(v.version_id, v.strategy, v.status.value, v.stored_tokens, v.storage_budget_b, secs,
                            activated, err)


def decisions_frame(repo: Repository, version_id: str) -> pd.DataFrame:
    rows = repo.list_decisions(version_id)
    ids = sorted({r["memory_id"] for r in rows if r.get("memory_id")})
    content = {}
    if ids:
        known = {m.memory_id: m for m in repo.list_memories(scope_id=repo.get_version(version_id).scope_id)}
        content = {i: (known[i].type.value, known[i].content) for i in ids if i in known}
    out = []
    for r in rows:
        mid = r.get("memory_id")
        t, c = content.get(mid, (None, None)) if mid else (None, None)
        details = r.get("details") or {}
        out.append({"action": r["action"], "memory_id": mid, "type": t, "content": c, "reason": r["reason"],
                    "score": r.get("score"), "details": details})
    return pd.DataFrame(out, columns=["action", "memory_id", "type", "content", "reason", "score", "details"])


def build_stats(decisions: pd.DataFrame) -> dict[str, Any]:
    """The method's own build statistics (M-IV records an explicit 'stats' decision)."""
    st = decisions[decisions["action"] == "stats"] if len(decisions) else decisions
    return dict(st.iloc[-1]["details"]) if len(st) else {}


@dataclass
class VersionDiff:
    added: pd.DataFrame
    removed: pd.DataFrame
    changed: pd.DataFrame
    kept: int
    a_tokens: int | None
    b_tokens: int | None


def compare_versions(repo: Repository, a: str, b: str) -> VersionDiff:
    """Members of version ``b`` relative to version ``a`` (memories are immutable; memberships differ)."""
    ma = {m.memory_id: m for m in repo.list_members(a)}
    mb = {m.memory_id: m for m in repo.list_members(b)}
    ids = list(set(ma) | set(mb))
    mems = {m.memory_id: m for m in repo.get_memories(ids)} if ids else {}

    def frame(keys, src):
        return pd.DataFrame([{"memory_id": k, "type": mems[k].type.value, "content": mems[k].content,
                              "validity": src[k].validity.value, "importance": src[k].importance,
                              "storage_tokens": src[k].storage_tokens} for k in sorted(keys)],
                            columns=["memory_id", "type", "content", "validity", "importance", "storage_tokens"])

    common = set(ma) & set(mb)
    changed = pd.DataFrame([{"memory_id": k, "type": mems[k].type.value, "content": mems[k].content,
                             "validity_before": ma[k].validity.value, "validity_after": mb[k].validity.value,
                             "tokens_before": ma[k].storage_tokens, "tokens_after": mb[k].storage_tokens}
                            for k in sorted(common)
                            if ma[k].validity != mb[k].validity or ma[k].storage_tokens != mb[k].storage_tokens],
                           columns=["memory_id", "type", "content", "validity_before", "validity_after",
                                    "tokens_before", "tokens_after"])
    return VersionDiff(frame(set(mb) - set(ma), mb), frame(set(ma) - set(mb), ma), changed,
                       len(common), repo.get_version(a).stored_tokens, repo.get_version(b).stored_tokens)


def provenance_frame(repo: Repository, version_id: str) -> pd.DataFrame:
    """For each retained memory: evidence kept, verified quote matches, and links in the version."""
    snap = repo.snapshot(version_id)
    deg: dict[str, int] = {}
    for l in snap.links:
        deg[l.src_id] = deg.get(l.src_id, 0) + 1
        deg[l.dst_id] = deg.get(l.dst_id, 0) + 1
    return pd.DataFrame([{"memory_id": m.memory.memory_id, "type": m.memory.type.value, "validity": m.validity,
                          "content": m.memory.content, "evidence": len(m.memory.evidence),
                          "verified_quotes": sum(e.match.value != "none" for e in m.memory.evidence),
                          "episodes": ", ".join(sorted({e.episode_id for e in m.memory.evidence})),
                          "links": deg.get(m.memory.memory_id, 0), "created_by": m.memory.created_by}
                         for m in snap.members],
                        columns=["memory_id", "type", "validity", "content", "evidence", "verified_quotes",
                                 "episodes", "links", "created_by"])
