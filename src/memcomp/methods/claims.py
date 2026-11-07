"""Methods over extracted memory claims.

* ``uncompacted`` — every memory with full structure (type, validity, origin,
  provenance, links); ignores B. Reference point and P1 behaviour.
* ``M-I``  vector-only compressed memory: claim text only (no types, validity,
  provenance or links); semantic near-duplicate removal; recency under B;
  embedding retrieval.
* ``M-II`` typed structured flat memory: ``[Type|validity] claim``; exact
  dedup; deterministic type/recency/confidence score under B; same embedding
  retrieval as M-I (so the comparison isolates representation + selection).

Neither M-I nor M-II reasons across memories (contradiction, supersession,
dependencies): that is M-IV's hypothesis (P3).
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from memcomp.extraction import normalize
from memcomp.methods.base import (BuildPlan, MemoryMethod, RetrievedContext, default_validity, pack_context,
                                  recency_rank, select_within_budget)
from memcomp.methods.baselines import _Cached
from memcomp.repository import VersionSnapshot
from memcomp.schemas import MemoryRecord, NewMember, Validity


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def newest_first(mems: Sequence[MemoryRecord]) -> list[MemoryRecord]:
    return sorted(mems, key=lambda m: (m.created_at, m.memory_id), reverse=True)


def exact_dedup(mems: Sequence[MemoryRecord]) -> tuple[list[MemoryRecord], list[dict[str, Any]]]:
    """Keep the newest of memories with identical (type, normalised content)."""
    seen: dict[tuple[str, str], str] = {}
    kept, decisions = [], []
    for m in newest_first(mems):
        key = (m.type.value, normalize(m.content))
        if key in seen:
            decisions.append({"memory_id": m.memory_id, "action": "drop", "reason": "exact duplicate",
                              "details": {"duplicate_of": seen[key]}})
        else:
            seen[key] = m.memory_id
            kept.append(m)
    return kept, decisions


TYPE_WEIGHTS = {"Decision": 1.0, "Fact": 0.9, "Contradiction": 0.9, "Evidence": 0.8, "Question": 0.7,
                "Hypothesis": 0.6}
VALIDITY_WEIGHTS = {"current": 1.0, "unresolved": 1.0, "historical": 0.7, "superseded": 0.5, "outdated": 0.5}


def typed_scores(mems: Sequence[MemoryRecord], validity: dict[str, Validity], p: dict[str, Any]) -> dict[str, float]:
    """Deterministic importance: weighted type prior + recency + confidence, scaled by validity."""
    rec = recency_rank(mems, lambda m: m.created_at)
    out = {}
    for i, m in enumerate(mems):
        base = (p["w_type"] * p["type_weights"][m.type.value] + p["w_recency"] * rec[i]
                + p["w_confidence"] * m.confidence)
        out[m.memory_id] = round(base * p["validity_weights"][validity[m.memory_id].value], 6)
    return out


DATE_FORMATS = {"first_md": "%b %-d", "first_full": "%b %-d %Y"}  # same display as M-IV2's ``date_style``


def render_m2(m: MemoryRecord, validity: str, date: str = "", style: str = "m2") -> str:
    """``m2``: ``[Type|validity] claim``.  ``compact``: M-IV2's unit format without aliases or edges
    (``Type: [validity] claim``, with "Fact" and "current" implicit)."""
    if style == "compact":
        parts = ([m.type.value + ":"] if m.type.value != "Fact" else []) + (
            [f"[{validity}]"] if validity != "current" else []) + [m.content]
        text = " ".join(parts)
    else:
        text = f"[{m.type.value}|{validity}] {m.content}"
    return text + (f" ({date})" if date else "")


class _SimilarityRetrieval(_Cached):
    """Embedding retrieval shared by M-I, M-II (and the L0/L1 part of M-III)."""

    def retrieve(self, version_id: str, query: str, budget_r: int) -> RetrievedContext:
        snap = self._snap(version_id)
        hits = self._rank(version_id, query)
        ranked = [(k, snap.texts[k]) for k, _ in hits]
        return pack_context(self.ctx.tok, ranked, budget_r, provider=self.name, version_id=version_id,
                            scores=dict(hits))


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------
class Uncompacted(_Cached, MemoryMethod):
    name = "uncompacted"
    ignores_budget = True

    def plan(self, scope_id: str, budget_b: int | None) -> BuildPlan:
        return BuildPlan(members=[NewMember(memory_id=m.memory_id, validity=default_validity(m.type, m.asserted_validity))
                                  for m in self.scope_memories(scope_id)])

    def render(self, snap: VersionSnapshot) -> dict[str, str]:
        return self.ctx.repo.storage_text(snap)

    def retrieve(self, version_id: str, query: str, budget_r: int) -> RetrievedContext:
        snap = self._snap(version_id)
        order = {"m:" + m.memory.memory_id: (m.memory.created_at, m.memory.memory_id) for m in snap.members}
        ranked = sorted(snap.texts.items(), key=lambda kv: order[kv[0]], reverse=True)
        return pack_context(self.ctx.tok, ranked, budget_r, provider=self.name, sort_key=order.__getitem__,
                            version_id=version_id)


class VectorOnly(_SimilarityRetrieval, MemoryMethod):
    name = "M-I"
    uses_embeddings = True
    params = {"dedup_cosine": 0.90}

    def plan(self, scope_id: str, budget_b: int | None) -> BuildPlan:
        mems = newest_first(self.scope_memories(scope_id))
        vs = self.ctx.require_vectors()
        vecs = vs.embedder.embed([m.content for m in mems])
        kept_idx: list[int] = []
        decisions: list[dict[str, Any]] = []
        for i, m in enumerate(mems):  # greedy semantic dedup, newest wins
            if kept_idx:
                sims = vecs[kept_idx] @ vecs[i]
                j = int(np.argmax(sims))
                if sims[j] >= self.params["dedup_cosine"]:
                    decisions.append({"memory_id": m.memory_id, "action": "drop", "reason": "semantic near-duplicate",
                                      "score": float(sims[j]), "details": {"duplicate_of": mems[kept_idx[j]].memory_id}})
                    continue
            kept_idx.append(i)
        cands = [mems[i] for i in kept_idx]
        kept, dropped = select_within_budget([(m.memory_id, self.unit_cost(m.content)) for m in cands], budget_b)
        decisions += [{"memory_id": k, "action": "keep", "reason": "recency within B"} for k in kept]
        decisions += [{"memory_id": d, "action": "drop", "reason": "over budget B (oldest first)"} for d in dropped]
        by_id = {m.memory_id: m for m in cands}
        return BuildPlan(members=[NewMember(memory_id=k, validity=default_validity(by_id[k].type, by_id[k].asserted_validity))
                                  for k in kept], decisions=decisions)

    def render(self, snap: VersionSnapshot) -> dict[str, str]:
        return {"m:" + m.memory.memory_id: m.memory.content for m in snap.members}


class TypedFlat(_SimilarityRetrieval, MemoryMethod):
    name = "M-II"
    uses_embeddings = True
    params = {"w_type": 0.5, "w_recency": 0.3, "w_confidence": 0.2,
              "type_weights": TYPE_WEIGHTS, "validity_weights": VALIDITY_WEIGHTS,
              "dates": None,  # None (P6 M-II) | first_md | first_full: earliest evidence date, as M-IV2 shows it
              "render": "m2"}  # m2 (P6 M-II) | compact (M-IV2's unit format)

    def mem_dates(self, mems: Sequence[MemoryRecord]) -> dict[str, str]:
        """Display date of each memory's earliest evidence episode ({} when dates are off)."""
        fmt = DATE_FORMATS.get(self.params["dates"]) if self.params["dates"] else None
        if not fmt:
            return {}
        times = self.ctx.repo.episode_times({e.episode_id for m in mems for e in m.evidence})
        out = {}
        for m in mems:
            ts = [times[e.episode_id][0] for e in m.evidence if e.episode_id in times]
            if ts:
                out[m.memory_id] = f"{min(ts):{fmt}}"
        return out

    def rank(self, mems: Sequence[MemoryRecord]) -> tuple[list[tuple[MemoryRecord, Validity, float]], list[dict]]:
        """Exact-dedup then score; returns (memory, validity, score) best first, plus dedup decisions."""
        kept, decisions = exact_dedup(mems)
        validity = {m.memory_id: default_validity(m.type, m.asserted_validity) for m in kept}
        scores = typed_scores(kept, validity, self.params)
        ranked = sorted(kept, key=lambda m: (-scores[m.memory_id], -m.created_at.timestamp(), m.memory_id))
        return [(m, validity[m.memory_id], scores[m.memory_id]) for m in ranked], decisions

    def select(self, mems: Sequence[MemoryRecord], budget: int | None) -> tuple[list[NewMember], list[dict]]:
        ranked, decisions = self.rank(mems)
        dates = self.mem_dates([m for m, _, _ in ranked])
        costs = [(m.memory_id, self.unit_cost(render_m2(m, v.value, dates.get(m.memory_id, ""),
                                                                 self.params["render"]))) for m, v, _ in ranked]
        kept, dropped = select_within_budget(costs, budget)
        info = {m.memory_id: (v, s) for m, v, s in ranked}
        decisions += [{"memory_id": k, "action": "keep", "reason": "score rank within B", "score": info[k][1]} for k in kept]
        decisions += [{"memory_id": d, "action": "drop", "reason": "over budget B", "score": info[d][1]} for d in dropped]
        return [NewMember(memory_id=k, validity=info[k][0], importance=min(info[k][1], 1.0)) for k in kept], decisions

    def plan(self, scope_id: str, budget_b: int | None) -> BuildPlan:
        members, decisions = self.select(self.scope_memories(scope_id), budget_b)
        return BuildPlan(members=members, decisions=decisions)

    def render(self, snap: VersionSnapshot) -> dict[str, str]:
        dates = self.mem_dates([m.memory for m in snap.members])
        return {"m:" + m.memory.memory_id: render_m2(m.memory, m.validity, dates.get(m.memory.memory_id, ""),
                                                            self.params["render"])
                for m in snap.members}
