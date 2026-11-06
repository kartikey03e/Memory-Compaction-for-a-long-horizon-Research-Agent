"""Multi-session research agent.

Per user turn: record episode (immutable) -> extract + persist memories with
provenance -> retrieve context within retrieval budget R from the scope's active
memory version -> grounded answer from Qwen -> record assistant episode.

At session end a new memory version is built with the configured memory method
(``MEMORY_METHOD``) under storage budget B, sealed, projected and activated.

Note: memories extracted in the current session become retrievable once a version
containing them is built (at session end); within a session, the recent dialogue
window carries them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence

from memcomp.config import Settings, get_settings
from memcomp.embeddings import Embedder
from memcomp.extraction import MemoryExtractor
from memcomp.llm import LLMClient, LLMError
from memcomp.logging_setup import get_logger
from memcomp.methods import MemoryMethod, MethodContext, RetrievedContext, default_validity, get_method, pack_context
from memcomp.prompts import ANSWER, load_prompt
from memcomp.repository import Projector, Repository
from memcomp.schemas import Role, SessionRecord, VersionRecord
from memcomp.tokenizer import QwenTokenizer, render_member_for_storage

log = get_logger("agent")

__all__ = ["ResearchAgent", "AgentTurn", "RetrievedContext", "RecencyContextProvider",
           "ActiveVersionContextProvider", "default_validity"]


class ContextProvider(Protocol):
    name: str

    def build(self, scope_id: str, query: str, budget_r: int) -> RetrievedContext: ...


class RecencyContextProvider:
    """Fallback before any version exists: newest extracted memories first, within R."""

    name = "recency_fallback"

    def __init__(self, repo: Repository, tok: QwenTokenizer):
        self.repo, self.tok = repo, tok

    def build(self, scope_id: str, query: str, budget_r: int) -> RetrievedContext:
        mems = sorted(self.repo.list_memories(scope_id=scope_id, created_by="extraction"), key=lambda m: (m.created_at, m.memory_id), reverse=True)
        order = {"m:" + m.memory_id: (m.created_at, m.memory_id) for m in mems}
        ranked = [("m:" + m.memory_id, render_member_for_storage(
            memory_id=m.memory_id, type=m.type.value, validity=default_validity(m.type, m.asserted_validity).value,
            origin=m.origin.value, content=m.content)) for m in mems]
        return pack_context(self.tok, ranked, budget_r, provider=self.name, sort_key=order.__getitem__)


class ActiveVersionContextProvider:
    """Retrieve with the method that built the scope's active version."""

    name = "active_version"

    def __init__(self, mctx: MethodContext, fallback: ContextProvider, versions: "VersionManager | None" = None):
        from memcomp.versions import VersionManager

        self.mctx, self.fallback = mctx, fallback
        self.versions = versions or VersionManager(mctx)

    def method(self, name: str) -> MemoryMethod:
        return self.versions.method(name)

    def build(self, scope_id: str, query: str, budget_r: int) -> RetrievedContext:
        v = self.mctx.repo.active_version(scope_id)
        if v is None:
            return self.fallback.build(scope_id, query, budget_r)
        return self.method(v.strategy).retrieve(v.version_id, query, budget_r)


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


def answer_messages(prompt_text: str, context: RetrievedContext, question: str,
                    history: Sequence[tuple[str, str]] = ()) -> list[dict[str, str]]:
    """Chat messages for a grounded answer (shared by the agent and, later, evaluation)."""
    msgs = [{"role": "system", "content": f"{prompt_text}\n\nMEMORY:\n{context.text or '(empty)'}"}]
    msgs += [{"role": r, "content": c} for r, c in history]
    msgs.append({"role": "user", "content": question})
    return msgs


class ResearchAgent:
    def __init__(self, repo: Repository, llm: LLMClient, tok: QwenTokenizer,
                 context_provider: ContextProvider | None = None, projectors: Sequence[Projector] = (),
                 settings: Settings | None = None, memory_method: str | None = None,
                 embedder: Embedder | None = None, vectors=None):
        self.repo, self.llm, self.tok = repo, llm, tok
        self.s = settings or get_settings()
        self.extractor = MemoryExtractor(llm)
        self.answer_prompt = load_prompt(*ANSWER)
        from memcomp.versions import VersionManager

        graph = next((p for p in projectors if hasattr(p, "neighbors")), None)  # reuse the agent's graph store
        self.mctx = MethodContext(repo=repo, tok=tok, settings=self.s, llm=llm, embedder=embedder,
                                  projectors=tuple(projectors), graph=graph, vectors=vectors)
        self.versions = VersionManager(self.mctx)
        self.method_name = memory_method or self.s.memory_method
        self.ctx = context_provider or ActiveVersionContextProvider(self.mctx, RecencyContextProvider(repo, tok),
                                                                    self.versions)

    # ------------------------------------------------------------------ sessions
    def start_session(self, scope_id: str | None = None, title: str | None = None) -> SessionRecord:
        return self.repo.create_session(scope_id or self.s.default_scope, title,
                                        meta={"config_hash": self.s.config_hash(), "llm_model": self.llm.model,
                                              "memory_method": self.method_name})

    def end_session(self, session_id: str, *, build: bool = True) -> VersionRecord | None:
        sess = self.repo.end_session(session_id)
        return self.build_version(sess.scope_id) if build else None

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
        resp = self.llm.chat(answer_messages(self.answer_prompt.text, ctx, text,
                                             [(e.role.value, e.content) for e in window]))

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
    def build_version(self, scope_id: str, method: str | None = None, budget_b: int | None = None) -> VersionRecord:
        """Build a version with ``method`` (default ``MEMORY_METHOD``) under B and activate it."""
        name = method or self.method_name
        parent = self.repo.active_version(scope_id)
        m = self.versions.method(name)
        v = m.build(scope_id, budget_b or self.s.storage_budget_b, parent_version_id=parent.version_id if parent else None)
        # Activation re-verifies every derived store against MySQL before the pointer moves.
        return self.versions.activate(v.version_id, reason=f"session end: {name}")

    snapshot_version = build_version  # P1 name
