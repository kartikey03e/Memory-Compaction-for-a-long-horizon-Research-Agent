"""Common machinery for memory methods.

Fairness contract shared by every method:

* All methods build from the same inputs: the scope's immutable episodes and the
  memories already extracted from them (extraction is done once, upstream).
* A method's ``render`` defines the exact retained text of each unit. Storage cost
  = Qwen tokens of that text (summed, checked against **B** at seal time).
* Retrieval may only show rendered retained text, numbered ``[1] ...``; the whole
  context string (numbering included) is counted against **R**.
* Selection, scoring, dedup and budget enforcement are deterministic code. LLM
  calls are limited to summarisation (and extraction, upstream).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Sequence

from memcomp.config import Settings, get_settings
from memcomp.embeddings import Embedder
from memcomp.llm import LLMClient
from memcomp.logging_setup import get_logger
from memcomp.repository import Projector, Repository, VersionSnapshot  # noqa: F401
from memcomp.schemas import MemoryRecord, MemoryType, NewLink, NewMember, Validity, VersionRecord
from memcomp.tokenizer import QwenTokenizer
from memcomp.vector_index import FaissIndexStore

log = get_logger("methods")


# ---------------------------------------------------------------------------
# Retrieval result + packing under R
# ---------------------------------------------------------------------------
@dataclass
class RetrievedContext:
    text: str
    unit_keys: list[str]  # in display order; [i] in text == unit_keys[i-1]
    tokens: int
    provider: str
    version_id: str | None = None
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def memory_ids(self) -> list[str]:
        return [k[2:] for k in self.unit_keys if k.startswith("m:")]


def format_context(texts: Sequence[str]) -> str:
    return "\n".join(f"[{i}] {t}" for i, t in enumerate(texts, 1))


def pack_context(tok: QwenTokenizer, ranked: Sequence[tuple[str, str]], budget: int, *, provider: str,
                 contiguous: bool = False, truncate_first: bool = False,
                 sort_key: Callable[[str], Any] | None = None, version_id: str | None = None,
                 scores: dict[str, float] | None = None) -> RetrievedContext:
    """Greedy packing of ranked ``(key, text)`` units into at most ``budget`` tokens.

    ``contiguous``: stop at the first unit that does not fit (recency truncation);
    otherwise skip it and keep trying lower-ranked units. ``truncate_first``: if
    the top unit alone exceeds the budget, cut it to fit (summary methods).
    ``sort_key`` reorders chosen units for display. The final string is re-counted
    exactly and trimmed until it fits.
    """
    chosen: list[tuple[str, str]] = []
    used = 0
    for key, text in ranked:
        est = tok.count(f"[{len(chosen) + 1}] {text}") + 1
        if used + est <= budget:
            chosen.append((key, text))
            used += est
        elif not chosen and truncate_first:
            cut = tok.truncate(text, max(budget - 8, 0))
            if cut:
                chosen.append((key, cut))
            break
        elif contiguous:
            break
    if sort_key is not None:
        chosen.sort(key=lambda kt: sort_key(kt[0]))
    text = format_context([t for _, t in chosen])
    n = tok.count(text)
    while chosen and n > budget:  # exact guarantee
        chosen.pop()
        text = format_context([t for _, t in chosen])
        n = tok.count(text)
    return RetrievedContext(text, [k for k, _ in chosen], n, provider, version_id,
                            {k: scores[k] for k, _ in chosen} if scores else {})


# ---------------------------------------------------------------------------
# Build-time selection under B
# ---------------------------------------------------------------------------
def select_within_budget(ranked: Sequence[tuple[str, int]], budget: int | None, *,
                         contiguous: bool = False) -> tuple[list[str], list[str]]:
    """Keep ranked units while the sum of their storage costs fits ``budget``.

    Costs are the exact per-unit token counts that sealing will sum, so the kept
    set is guaranteed to pass the B check.
    """
    kept, dropped, used, stop = [], [], 0, False
    for key, cost in ranked:
        if not stop and (budget is None or used + cost <= budget):
            kept.append(key)
            used += cost
        else:
            dropped.append(key)
            stop = stop or contiguous
    return kept, dropped


def default_validity(type_: MemoryType, asserted: Validity | None) -> Validity:
    """Deterministic validity without any cross-memory reasoning (that is M-IV's job)."""
    v = asserted or Validity.CURRENT
    if v == Validity.CURRENT and type_ in (MemoryType.QUESTION, MemoryType.CONTRADICTION):
        return Validity.UNRESOLVED
    return v


def recency_rank(items: Sequence[Any], ts: Callable[[Any], datetime]) -> dict[int, float]:
    """Map index -> recency in [0, 1] (1 = newest), ties broken by position."""
    order = sorted(range(len(items)), key=lambda i: (ts(items[i]), i))
    n = max(len(items) - 1, 1)
    return {i: (r / n if len(items) > 1 else 1.0) for r, i in enumerate(order)}


# ---------------------------------------------------------------------------
# Method base class
# ---------------------------------------------------------------------------
@dataclass
class MethodContext:
    repo: Repository
    tok: QwenTokenizer
    settings: Settings = field(default_factory=get_settings)
    llm: LLMClient | None = None
    embedder: Embedder | None = None
    vectors: FaissIndexStore | None = None
    projectors: Sequence[Projector] = ()  # extra derived stores projected for every method
    graph: Any = None  # GraphStore used by graph-aware methods (M-IV); NetworkX if not given

    def require_llm(self) -> LLMClient:
        if self.llm is None:
            raise RuntimeError("this method needs an LLM client")
        return self.llm

    def require_graph(self):
        if self.graph is None:
            from memcomp.graph import NetworkXGraphStore
            self.graph = NetworkXGraphStore()
        return self.graph

    def require_vectors(self) -> FaissIndexStore:
        if self.vectors is None:
            if self.embedder is None:
                from memcomp.embeddings import get_embedder
                self.embedder = get_embedder()
            self.vectors = FaissIndexStore(self.embedder)
        return self.vectors


@dataclass
class BuildPlan:
    members: list[NewMember] = field(default_factory=list)
    episode_ids: list[str] = field(default_factory=list)
    summary_ids: list[str] = field(default_factory=list)
    links: list[NewLink] = field(default_factory=list)  # version-scoped edges decided by the method
    decisions: list[dict[str, Any]] = field(default_factory=list)


class MemoryMethod(ABC):
    name: str = "abstract"
    uses_embeddings: bool = False
    uses_llm: bool = False
    ignores_budget: bool = False  # reference baselines that keep everything
    uses_graph: bool = False  # retrieval reads the derived graph store (M-IV)
    params: dict[str, Any] = {}

    def __init__(self, ctx: MethodContext, **params: Any):
        self.ctx = ctx
        unknown = set(params) - set(type(self).params)
        if unknown:
            raise TypeError(f"{self.name}: unknown params {sorted(unknown)}")
        self.params = {**type(self).params, **params}

    # -- to implement ---------------------------------------------------------
    @abstractmethod
    def plan(self, scope_id: str, budget_b: int | None) -> BuildPlan:
        """Decide (deterministically, or via recorded LLM summaries) what to retain."""

    @abstractmethod
    def render(self, snap: VersionSnapshot) -> dict[str, str]:
        """Exact retained text for every unit of the snapshot."""

    @abstractmethod
    def retrieve(self, version_id: str, query: str, budget_r: int) -> RetrievedContext:
        """Context for answering ``query`` within ``budget_r`` tokens."""

    def prompt_versions(self) -> dict[str, str]:
        return {}

    # -- shared ---------------------------------------------------------------
    def config(self, budget_b: int | None) -> dict[str, Any]:
        s = self.ctx.settings
        rc = {k: v for k, v in s.research_config().items()   # retrieval settings are not part of a version
              if k not in ("storage_budget_b", "memory_method") and not k.startswith("retrieval_")}
        if not self.uses_embeddings:
            rc = {k: v for k, v in rc.items() if not k.startswith("embedding_")}
        return {**rc, "strategy": self.name, "params": self.params, "budget_b": budget_b,
                "prompts": self.prompt_versions()}

    def build(self, scope_id: str, budget_b: int | None, *, parent_version_id: str | None = None) -> VersionRecord:
        """Create, fill and seal a new version (not activated)."""
        budget = None if self.ignores_budget else budget_b
        if budget is None and not self.ignores_budget:
            raise ValueError(f"{self.name} requires a storage budget B")
        plan = self.plan(scope_id, budget)
        cfg = self.config(budget)
        from memcomp.config import config_hash

        prompts = dict(self.prompt_versions())
        if plan.members:  # record the extraction prompt(s) that actually produced the retained claims
            used = {m.prompt_version for m in self.ctx.repo.get_memories([x.memory_id for x in plan.members])}
            prompts["extraction"] = ",".join(sorted(p for p in used if p))
        if self.uses_embeddings:
            self.ctx.require_vectors()
        emb = self.ctx.embedder if self.uses_embeddings else None
        v = self.ctx.repo.create_version(
            scope_id=scope_id, strategy=self.name, config=cfg, config_hash=config_hash(cfg),
            storage_budget_b=budget, parent_version_id=parent_version_id,
            llm_model=self.ctx.llm.model if (self.uses_llm and self.ctx.llm) else None,
            llm_digest=self.ctx.llm.model_digest() if (self.uses_llm and self.ctx.llm) else None,
            embedding_model=f"{emb.name}@{emb.revision}" if emb else None,
            prompt_versions=prompts or None)
        repo = self.ctx.repo
        if plan.members:
            repo.add_members(v.version_id, plan.members)
        if plan.episode_ids:
            repo.add_version_episodes(v.version_id, plan.episode_ids)
        if plan.summary_ids:
            repo.add_version_summaries(v.version_id, plan.summary_ids)
        if plan.links:
            repo.add_version_links(v.version_id, plan.links)
        if plan.decisions:
            repo.record_decisions(v.version_id, plan.decisions)
        projectors = list(self.ctx.projectors)
        if self.uses_graph and not any(p is self.ctx.require_graph() for p in projectors):
            projectors.insert(0, self.ctx.require_graph())
        if self.uses_embeddings:
            projectors.insert(0, self.ctx.require_vectors())
        return repo.finalize_version(v.version_id, projectors, renderer=self.render)

    def _snap(self, version_id: str) -> VersionSnapshot:
        """Rendered snapshot of a sealed (hence immutable) version, cached per method instance."""
        cache = self.__dict__.setdefault("_snap_cache", {})
        if version_id not in cache:
            cache[version_id] = self.ctx.repo.render_snapshot(version_id, self.render)
        return cache[version_id]

    def _ensure_indexed(self, version_id: str) -> FaissIndexStore:
        """Derived FAISS index for the version: from memory, from disk (fingerprint-checked) or rebuilt."""
        vs = self.ctx.require_vectors()
        vs.ensure(self._snap(version_id))
        return vs

    def _rank(self, version_id: str, query: str) -> list[tuple[str, float]]:
        """Shared first stage (dense or hybrid BM25+dense RRF, per ``RETRIEVAL_MODE``) over all units."""
        from memcomp.retrieval import BM25, fuse

        snap = self._snap(version_id)
        dense = self._ensure_indexed(version_id).search(version_id, query)
        mode = self.ctx.settings.retrieval_mode
        sparse = []
        if mode == "hybrid":
            bm = self.__dict__.setdefault("_bm25_cache", {})
            if version_id not in bm:
                bm[version_id] = BM25(snap.texts)
            sparse = bm[version_id].search(query)
        return fuse(dense, sparse, mode, self.ctx.settings.retrieval_rrf_k, universe=snap.texts)

    # -- helpers for claim-based methods ---------------------------------------
    def scope_memories(self, scope_id: str) -> list[MemoryRecord]:
        """The shared input pool: extracted memories only (never another method's consolidations)."""
        return self.ctx.repo.list_memories(scope_id=scope_id, created_by="extraction")

    def unit_cost(self, text: str) -> int:
        return self.ctx.tok.count(text)
