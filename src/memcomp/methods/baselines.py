"""Reference baselines operating on verbatim history.

* ``full_history``  — retains every episode (ignores B: an upper-reference point).
* ``truncation``    — retains the most recent contiguous episodes that fit B.
* ``naive_summary`` — one rolling LLM summary over all sessions, at most B tokens.

None of these use extracted memories, types, provenance or embeddings.
"""
from __future__ import annotations

from memcomp.methods.base import BuildPlan, MemoryMethod, RetrievedContext, pack_context, select_within_budget
from memcomp.methods.summarize import Summarizer, SummaryInput, max_summary_target
from memcomp.prompts import load_prompt
from memcomp.repository import VersionSnapshot
from memcomp.schemas import EpisodeRecord, Role


def render_episode(ep: EpisodeRecord) -> str:
    return f"[{ep.created_at:%Y-%m-%d %H:%M} {ep.role.value}] {ep.content}"


class _Cached:
    """Sealed versions are immutable, so their rendered snapshot can be cached."""

    def _snap(self, version_id: str) -> VersionSnapshot:
        cache = self.__dict__.setdefault("_snap_cache", {})
        if version_id not in cache:
            cache[version_id] = self.ctx.repo.render_snapshot(version_id, self.render)
        return cache[version_id]


class _EpisodicBase(_Cached, MemoryMethod):
    def episodes(self, scope_id: str) -> list[EpisodeRecord]:
        return [e for e in self.ctx.repo.list_episodes(scope_id=scope_id) if e.role != Role.SYSTEM]

    def render(self, snap: VersionSnapshot) -> dict[str, str]:
        return {"e:" + e.episode.episode_id: render_episode(e.episode) for e in snap.episodes}

    def retrieve(self, version_id: str, query: str, budget_r: int) -> RetrievedContext:
        snap = self._snap(version_id)
        order = {"e:" + e.episode.episode_id: i for i, e in enumerate(snap.episodes)}  # chronological
        newest_first = sorted(snap.texts.items(), key=lambda kv: order[kv[0]], reverse=True)
        return pack_context(self.ctx.tok, newest_first, budget_r, provider=self.name, contiguous=True,
                            sort_key=order.__getitem__, version_id=version_id)


class FullHistory(_EpisodicBase):
    name = "full_history"
    ignores_budget = True

    def plan(self, scope_id: str, budget_b: int | None) -> BuildPlan:
        return BuildPlan(episode_ids=[e.episode_id for e in self.episodes(scope_id)])


class Truncation(_EpisodicBase):
    name = "truncation"

    def plan(self, scope_id: str, budget_b: int | None) -> BuildPlan:
        eps = self.episodes(scope_id)
        ranked = [(e.episode_id, self.unit_cost(render_episode(e))) for e in reversed(eps)]
        kept, dropped = select_within_budget(ranked, budget_b, contiguous=True)
        decisions = ([{"action": "keep", "reason": "within most recent B tokens", "details": {"episode_id": k}}
                      for k in kept] +
                     [{"action": "drop", "reason": "older than retained window", "details": {"episode_id": d}}
                      for d in dropped])
        return BuildPlan(episode_ids=kept, decisions=decisions)


class NaiveSummary(_Cached, MemoryMethod):
    name = "naive_summary"
    uses_llm = True
    params = {"prompt": "summary_rolling@v1"}

    def __init__(self, ctx, **params):
        super().__init__(ctx, **params)
        self.prompt = load_prompt("summary_rolling", "v1")

    def prompt_versions(self) -> dict[str, str]:
        return {"summary": self.prompt.id}

    def plan(self, scope_id: str, budget_b: int | None) -> BuildPlan:
        cap = max_summary_target(self.ctx.settings.llm_num_ctx)
        target = min(budget_b, cap)
        summ = Summarizer(self.ctx)
        prior = None
        sessions = self.ctx.repo.list_sessions(scope_id)
        for sess in sessions:  # chronological rolling summary, one update per session (chunked if long)
            eps = [e for e in self.ctx.repo.list_episodes(session_id=sess.session_id) if e.role != Role.SYSTEM]
            if eps:
                prior = summ.summarize(scope_id=scope_id, kind="rolling", level=2, prompt=self.prompt,
                                       target_tokens=target, prior=prior,
                                       inputs=[SummaryInput("episode", e.episode_id, render_episode(e)) for e in eps])
        details = {"sessions": len(sessions), "target_tokens": target, "target_capped": target < budget_b,
                   "llm_calls": summ.calls, "cache_hits": summ.cache_hits,
                   "truncated": bool(prior and prior.truncated)}
        return BuildPlan(summary_ids=[prior.summary_id] if prior else [],
                         decisions=[{"action": "summarize", "reason": "rolling summary of all sessions",
                                     "details": details}])

    def render(self, snap: VersionSnapshot) -> dict[str, str]:
        return {"s:" + x.summary.summary_id: x.summary.content for x in snap.summaries}

    def retrieve(self, version_id: str, query: str, budget_r: int) -> RetrievedContext:
        snap = self._snap(version_id)
        return pack_context(self.ctx.tok, list(snap.texts.items()), budget_r, provider=self.name,
                            truncate_first=True, version_id=version_id)
