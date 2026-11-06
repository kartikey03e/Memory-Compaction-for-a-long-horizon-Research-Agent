"""Multi-session research agent (P1).

Per user turn: record episode (immutable) -> extract + persist memories with
provenance -> build context within retrieval budget R -> grounded answer from
Qwen -> record assistant episode. At session end, an *uncompacted* memory version
is sealed, projected to the graph store and activated.

Context selection here is a deliberately simple, pluggable placeholder
(``RecencyContextProvider``). The memory methods M-I..M-IV arrive in P2/P3 as
other ``ContextProvider`` / version builders.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence

from memcomp.config import Settings, get_settings
from memcomp.extraction import MemoryExtractor
from memcomp.llm import LLMClient, LLMError
from memcomp.logging_setup import get_logger
from memcomp.prompts import ANSWER, EXTRACTION, load_prompt
from memcomp.repository import Projector, Repository
from memcomp.schemas import MemoryType, NewMember, Role, SessionRecord, Validity, VersionRecord
from memcomp.tokenizer import QwenTokenizer, render_member_for_storage

log = get_logger("agent")


@dataclass
class RetrievedContext:
    text: str
    memory_ids: list[str]
    tokens: int
    provider: str


class ContextProvider(Protocol):
    name: str

    def build(self, scope_id: str, query: str, budget_r: int) -> RetrievedContext: ...


def default_validity(type_: MemoryType, asserted: Validity | None) -> Validity:
    """Deterministic validity for an uncompacted snapshot (no LLM involvement)."""
    v = asserted or Validity.CURRENT
    if v == Validity.CURRENT and type_ in (MemoryType.QUESTION, MemoryType.CONTRADICTION):
        return Validity.UNRESOLVED
    return v


class RecencyContextProvider:
    """Placeholder retrieval: newest memories of the scope first, until R tokens are used.

    If the scope has an active version, only its members (with their version
    validity) are eligible; otherwise all extracted memories are.
    """

    name = "recency_placeholder"

    def __init__(self, repo: Repository, tok: QwenTokenizer):
        self.repo, self.tok = repo, tok

    def build(self, scope_id: str, query: str, budget_r: int) -> RetrievedContext:
        active = self.repo.active_version(scope_id)
        if active:
            members = {m.memory_id: m.validity for m in self.repo.list_members(active.version_id)}
            mems = self.repo.get_memories(list(members))
            new_since = [m for m in self.repo.list_memories(scope_id=scope_id)
                         if m.memory_id not in members and m.created_at > active.created_at]
            validity = {**members, **{m.memory_id: default_validity(m.type, m.asserted_validity) for m in new_since}}
            mems = mems + new_since
        else:
            mems = self.repo.list_memories(scope_id=scope_id)
            validity = {m.memory_id: default_validity(m.type, m.asserted_validity) for m in mems}
        mems.sort(key=lambda m: (m.created_at, m.memory_id), reverse=True)
        lines: list[str] = []
        ids: list[str] = []
        used = 0
        for m in mems:
            line = render_member_for_storage(memory_id=m.memory_id, type=m.type.value,
                                             validity=validity[m.memory_id].value, origin=m.origin.value,
                                             content=m.content)
            n = self.tok.count(line + "\n")
            if used + n > budget_r:
                break
            lines.append(line)
            ids.append(m.memory_id)
            used += n
        lines.reverse()  # chronological order for the model
        text = "\n".join(lines)
        return RetrievedContext(text, ids[::-1], self.tok.count(text), self.name)


@dataclass
class AgentTurn:
    session_id: str
    user_episode_id: str
    assistant_episode_id: str
    answer: str
    extracted_memory_ids: list[str]
    context: RetrievedContext
    extraction_issues: list[str] = field(default_factory=list)
    prompt_tokens: int | None = None


class ResearchAgent:
    def __init__(self, repo: Repository, llm: LLMClient, tok: QwenTokenizer,
                 context_provider: ContextProvider | None = None, projectors: Sequence[Projector] = (),
                 settings: Settings | None = None):
        self.repo, self.llm, self.tok = repo, llm, tok
        self.s = settings or get_settings()
        self.extractor = MemoryExtractor(llm)
        self.answer_prompt = load_prompt(*ANSWER)
        self.ctx = context_provider or RecencyContextProvider(repo, tok)
        self.projectors = list(projectors)

    # ------------------------------------------------------------------ sessions
    def start_session(self, scope_id: str | None = None, title: str | None = None) -> SessionRecord:
        return self.repo.create_session(scope_id or self.s.default_scope, title,
                                        meta={"config_hash": self.s.config_hash(), "llm_model": self.llm.model})

    def end_session(self, session_id: str, *, snapshot: bool = True) -> VersionRecord | None:
        sess = self.repo.end_session(session_id)
        return self.snapshot_version(sess.scope_id) if snapshot else None

    # ------------------------------------------------------------------ turns
    def _extract(self, episode_id: str) -> tuple[list[str], list[str]]:
        ep = self.repo.get_episode(episode_id)
        try:
            outcome = self.extractor.extract(ep)
        except LLMError as e:  # episode is already safely stored; extraction can be retried later
            log.error("Extraction failed for %s: %s", episode_id, e)
            return [], [f"extraction failed: {e}"]
        ids = self.repo.save_extraction(outcome)
        issues = [f"item {i}: {r}" for i, r in outcome.dropped]
        issues += [f"unverified quote: {m.content[:60]}" for m in outcome.memories if m.evidence.match == "none"]
        return ids, issues

    def ask(self, session_id: str, text: str, source_id: str | None = None) -> AgentTurn:
        sess = self.repo.get_session(session_id)
        prior = self.repo.list_episodes(session_id=session_id)
        user_ep = self.repo.record_episode(session_id, Role.USER, text, source_id=source_id)
        mem_ids, issues = self._extract(user_ep.episode_id)

        ctx = self.ctx.build(sess.scope_id, text, self.s.retrieval_budget_r)
        window = [e for e in prior if e.role in (Role.USER, Role.ASSISTANT)]
        window = window[-self.s.session_window_turns:] if self.s.session_window_turns else []
        messages = [{"role": "system", "content": f"{self.answer_prompt.text}\n\nMEMORY:\n{ctx.text or '(empty)'}"}]
        messages += [{"role": e.role.value, "content": e.content} for e in window]
        messages.append({"role": "user", "content": text})
        resp = self.llm.chat(messages)

        asst_ep = self.repo.record_episode(session_id, Role.ASSISTANT, resp.text)
        if self.s.extract_from_assistant:
            more, more_issues = self._extract(asst_ep.episode_id)
            mem_ids += more
            issues += more_issues
        return AgentTurn(session_id, user_ep.episode_id, asst_ep.episode_id, resp.text, mem_ids, ctx,
                         issues, resp.prompt_tokens)

    def ingest_source(self, session_id: str, kind: str, content: str, *, uri: str | None = None,
                      title: str | None = None) -> tuple[str, list[str]]:
        """Store a source document verbatim as a SOURCE episode and extract memories from it."""
        src = self.repo.add_source(kind, uri=uri, title=title, content=content)
        ep = self.repo.record_episode(session_id, Role.SOURCE, content, source_id=src.source_id)
        ids, _ = self._extract(ep.episode_id)
        return src.source_id, ids

    # ------------------------------------------------------------------ versions
    def snapshot_version(self, scope_id: str) -> VersionRecord:
        """Seal all scope memories into an *uncompacted* version and activate it."""
        mems = self.repo.list_memories(scope_id=scope_id)
        parent = self.repo.active_version(scope_id)
        cfg = {**self.s.research_config(), "strategy": "uncompacted"}
        v = self.repo.create_version(
            scope_id=scope_id, strategy="uncompacted", config=cfg, config_hash=self.s.config_hash({"strategy": "uncompacted"}),
            storage_budget_b=None, parent_version_id=parent.version_id if parent else None,
            llm_model=self.llm.model, llm_digest=self.llm.model_digest(),
            prompt_versions={"extraction": load_prompt(*EXTRACTION).id, "answer": self.answer_prompt.id})
        self.repo.add_members(v.version_id, [NewMember(memory_id=m.memory_id,
                                                       validity=default_validity(m.type, m.asserted_validity))
                                             for m in mems])
        self.repo.finalize_version(v.version_id, self.projectors)
        return self.repo.activate(v.version_id, reason="session end snapshot")
