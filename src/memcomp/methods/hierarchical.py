"""M-III — hierarchical progressive memory.

Levels:
* L2  project overview  (LLM, from all session summaries), target ``l2_frac * B``
* L1  session summaries (LLM, one per session, fixed target -> reusable across B)
* L0  typed claims      (M-II representation and scoring)

Budget B is split deterministically: L2 first, then the newest sessions' L1
summaries while they fit ``l1_frac * B`` (older sessions survive only through
L2 — progressive compression), then L0 claims fill what remains.

Retrieval: the L2 overview is always placed first (cut to fit R if needed); the
remaining R is filled with L1/L0 units ranked by embedding similarity.
"""
from __future__ import annotations

from memcomp.methods.base import BuildPlan, MemoryMethod, RetrievedContext, pack_context, select_within_budget
from memcomp.methods.baselines import _Cached, render_episode
from memcomp.methods.claims import TypedFlat, render_m2
from memcomp.methods.summarize import Summarizer, SummaryInput, max_summary_target
from memcomp.prompts import load_prompt
from memcomp.repository import VersionSnapshot
from memcomp.schemas import Role, SummaryRecord


class Hierarchical(_Cached, MemoryMethod):
    name = "M-III"
    uses_embeddings = True
    uses_llm = True
    params = {"l2_frac": 0.15, "l1_frac": 0.35, "l1_target": 200, "l2_min": 64, "l0": "M-II defaults"}

    def __init__(self, ctx, **params):
        super().__init__(ctx, **params)
        self.p_session = load_prompt("session_summary", "v1")
        self.p_project = load_prompt("project_summary", "v1")
        self._l0 = TypedFlat(ctx)  # same L0 scoring/representation as M-II

    def prompt_versions(self) -> dict[str, str]:
        return {"session": self.p_session.id, "project": self.p_project.id}

    # -- rendering ---------------------------------------------------------------
    def _session_dates(self, scope_id: str) -> dict[str, str]:
        """Session date = source time of its first episode (dataset date when known)."""
        first: dict[str, object] = {}
        for e in self.ctx.repo.list_episodes(scope_id=scope_id):
            first.setdefault(e.session_id, e.when)
        return {s.session_id: f"{first.get(s.session_id, s.started_at):%Y-%m-%d}"
                for s in self.ctx.repo.list_sessions(scope_id)}

    def _render_summary(self, x: SummaryRecord, dates: dict[str, str]) -> str:
        if x.kind == "project":
            return f"[project overview] {x.content}"
        return f"[session {dates.get(x.session_id or '', '?')} summary] {x.content}"

    def render(self, snap: VersionSnapshot) -> dict[str, str]:
        dates = self._session_dates(snap.version.scope_id)
        out = {"s:" + x.summary.summary_id: self._render_summary(x.summary, dates) for x in snap.summaries}
        out.update({"m:" + m.memory.memory_id: render_m2(m.memory, m.validity) for m in snap.members})
        return out

    # -- build -------------------------------------------------------------------------
    def plan(self, scope_id: str, budget_b: int | None) -> BuildPlan:
        p, repo = self.params, self.ctx.repo
        summ = Summarizer(self.ctx)
        dates = self._session_dates(scope_id)
        l1: list[SummaryRecord] = []
        for sess in repo.list_sessions(scope_id):
            eps = [e for e in repo.list_episodes(session_id=sess.session_id) if e.role != Role.SYSTEM]
            if eps:
                s1 = summ.summarize(scope_id=scope_id, kind="session", level=1, prompt=self.p_session,
                                    target_tokens=p["l1_target"], session_id=sess.session_id,
                                    inputs=[SummaryInput("episode", e.episode_id, render_episode(e)) for e in eps])
                l1.append(s1)
        decisions: list[dict] = []
        summary_ids: list[str] = []
        used = 0
        if l1:
            target = min(max(int(p["l2_frac"] * budget_b), p["l2_min"]), max_summary_target(self.ctx.settings.llm_num_ctx))
            l2 = summ.summarize(scope_id=scope_id, kind="project", level=2, prompt=self.p_project, target_tokens=target,
                                inputs=[SummaryInput("summary", s.summary_id, self._render_summary(s, dates)) for s in l1])
            cost = self.unit_cost(self._render_summary(l2, dates))
            if cost <= budget_b:
                summary_ids.append(l2.summary_id)
                used += cost
                decisions.append({"action": "keep", "reason": "L2 project overview", "score": None,
                                  "details": {"summary_id": l2.summary_id, "tokens": cost}})
            else:
                decisions.append({"action": "drop", "reason": "L2 overview exceeds B",
                                  "details": {"summary_id": l2.summary_id, "tokens": cost}})
            l1_budget = min(int(p["l1_frac"] * budget_b), budget_b - used)
            ranked = [(s.summary_id, self.unit_cost(self._render_summary(s, dates))) for s in reversed(l1)]
            kept, dropped = select_within_budget(ranked, l1_budget, contiguous=True)
            cost_of = dict(ranked)
            used += sum(cost_of[k] for k in kept)
            summary_ids += kept
            decisions += [{"action": "keep", "reason": "L1 recent session summary", "details": {"summary_id": k}} for k in kept]
            decisions += [{"action": "drop", "reason": "L1 older session (covered by L2 only)", "details": {"summary_id": d}}
                          for d in dropped]
        members, l0_decisions = self._l0.select(self.scope_memories(scope_id), budget_b - used)
        decisions += [{**d, "reason": "L0 " + d["reason"]} for d in l0_decisions]
        decisions.append({"action": "summarize", "reason": "M-III summaries",
                          "details": {"llm_calls": summ.calls, "cache_hits": summ.cache_hits, "sessions": len(l1),
                                      "l0_budget": budget_b - used}})
        return BuildPlan(members=members, summary_ids=summary_ids, decisions=decisions)

    # -- retrieval ---------------------------------------------------------------------
    def retrieve(self, version_id: str, query: str, budget_r: int) -> RetrievedContext:
        snap = self._snap(version_id)
        top = [("s:" + x.summary.summary_id, snap.texts["s:" + x.summary.summary_id])
               for x in snap.summaries if x.summary.kind == "project"]
        top_keys = {k for k, _ in top}
        hits = self._rank(version_id, query)
        ranked = top + [(k, snap.texts[k]) for k, _ in hits if k not in top_keys]
        return pack_context(self.ctx.tok, ranked, budget_r, provider=self.name, truncate_first=bool(top),
                            version_id=version_id, scores=dict(hits))
