"""Research-agent turns for the dashboard, explained.

``ask`` is ``ResearchAgent.ask`` unchanged (episode recorded, memories extracted, context
retrieved within R from the active version, grounded Qwen answer). ``explain_context`` resolves
the retrieved unit keys back to memories, their validity in the version that served them,
their evidence episodes and timestamps.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from memcomp.methods import RetrievedContext
from memcomp.repository import Repository


@dataclass
class ExplainedTurn:
    answer: str
    seconds: float
    context_tokens: int
    budget_r: int
    provider: str
    version_id: str | None
    units: list[dict[str, Any]]
    validity_counts: dict[str, int]
    extracted_memory_ids: list[str]
    issues: list[str]
    user_episode_id: str
    assistant_episode_id: str


def explain_context(repo: Repository, ctx: RetrievedContext) -> list[dict[str, Any]]:
    members = {m.memory_id: m for m in repo.list_members(ctx.version_id)} if ctx.version_id else {}
    mem_ids = ctx.memory_ids
    mems = {m.memory_id: m for m in repo.get_memories(mem_ids)} if mem_ids else {}
    times = repo.episode_times([e.episode_id for m in mems.values() for e in m.evidence])
    units = []
    for rank, key in enumerate(ctx.unit_keys, 1):
        kind, ref = key.split(":", 1)
        u: dict[str, Any] = {"rank": rank, "key": key, "kind": {"m": "memory", "s": "summary", "e": "episode"}.get(kind, kind),
                             "ref": ref, "score": ctx.scores.get(key)}
        if kind == "m" and ref in mems:
            m = mems[ref]
            mem = members.get(ref)
            u.update(type=m.type.value, content=m.content, confidence=m.confidence, origin=m.origin.value,
                     validity=(mem.validity.value if mem else (m.asserted_validity.value if m.asserted_validity else "current")),
                     evidence=[{"episode_id": e.episode_id, "quote": e.quote, "match": e.match.value,
                                "when": times.get(e.episode_id, (None, None))[0],
                                "session_id": times.get(e.episode_id, (None, None))[1]} for e in m.evidence])
        elif kind == "e":
            ep = repo.get_episode(ref)
            u.update(type="Episode", content=ep.content, validity="historical",
                     evidence=[{"episode_id": ep.episode_id, "quote": "", "match": "verbatim", "when": ep.when,
                                "session_id": ep.session_id}])
        elif kind == "s":
            u.update(type="Summary", content=None, validity="current", evidence=[])
        units.append(u)
    return units


def ask(agent, repo: Repository, session_id: str, question: str) -> ExplainedTurn:
    t0 = time.perf_counter()
    turn = agent.ask(session_id, question)
    secs = time.perf_counter() - t0
    units = explain_context(repo, turn.context)
    counts: dict[str, int] = {}
    for u in units:
        if u.get("validity"):
            counts[u["validity"]] = counts.get(u["validity"], 0) + 1
    return ExplainedTurn(turn.answer, secs, turn.context.tokens, agent.s.retrieval_budget_r, turn.context.provider,
                         turn.context.version_id, units, counts, turn.extracted_memory_ids, turn.extraction_issues,
                         turn.user_episode_id, turn.assistant_episode_id)
