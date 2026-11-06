"""Pydantic domain schemas and controlled vocabularies.

These are the validated objects that move between the LLM, deterministic code and
the relational store. ORM models live in ``memcomp.db.models``.
"""
from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class MemoryType(StrEnum):
    FACT = "Fact"
    DECISION = "Decision"
    EVIDENCE = "Evidence"
    HYPOTHESIS = "Hypothesis"
    QUESTION = "Question"
    CONTRADICTION = "Contradiction"


class Origin(StrEnum):
    SOURCE_STATED = "source_stated"
    MODEL_INFERRED = "model_inferred"


class Validity(StrEnum):
    CURRENT = "current"
    SUPERSEDED = "superseded"
    OUTDATED = "outdated"
    UNRESOLVED = "unresolved"
    HISTORICAL = "historical"


class RelationType(StrEnum):
    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"
    SUPERSEDES = "SUPERSEDES"
    DEPENDS_ON = "DEPENDS_ON"
    DERIVED_FROM = "DERIVED_FROM"
    RELATED = "RELATED"


class Role(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    SOURCE = "source"  # verbatim text of an ingested source document


class VersionStatus(StrEnum):
    BUILDING = "building"  # members/links may still be added
    READY = "ready"  # sealed, budget checked, all projections succeeded
    FAILED = "failed"  # sealing or projection failed; can never be activated


class EvidenceMatch(StrEnum):
    EXACT = "exact"  # quote found verbatim in the episode
    NORMALIZED = "normalized"  # found after whitespace/case normalisation
    NONE = "none"  # quote not found -> provenance unverified


class LinkOrigin(StrEnum):
    EXTRACTION = "extraction"  # proposed by the LLM during extraction
    DETERMINISTIC = "deterministic"  # created by rule-based code
    CONSOLIDATION = "consolidation"  # created when merging memories
    CLASSIFICATION = "classification"  # LLM relation label accepted by deterministic rules


class RelationLabel(StrEnum):
    """Raw LLM relation between a NEW claim and an OLDER claim (M-IV)."""

    SAME = "same"  # paraphrase / duplicate
    UPDATE = "update"  # new replaces old (same attribute, changed value/decision)
    CONTRADICTION = "contradiction"  # conflict with no indication either replaces the other
    SUPPORTS = "supports"  # new is evidence for old
    DEPENDS_ON = "depends_on"  # new only makes sense given old
    UNRELATED = "unrelated"


class PairJudgment(BaseModel):
    model_config = ConfigDict(extra="ignore")
    candidate: int = Field(ge=1)
    relation: RelationLabel
    confidence: float = Field(ge=0.0, le=1.0)


class RelationBatch(BaseModel):
    model_config = ConfigDict(extra="ignore")
    judgments: list[PairJudgment] = Field(default_factory=list, max_length=20)


class JudgmentRecord(BaseModel):
    model_config = ConfigDict(from_attributes=True, frozen=True)
    new_memory_id: str
    old_memory_id: str
    label: RelationLabel
    confidence: float
    cosine: float | None
    prompt_version: str
    llm_model: str


# ---------------------------------------------------------------------------
# LLM extraction contract (validated against Qwen output)
# ---------------------------------------------------------------------------
EXTRACTABLE_RELATIONS = (
    RelationType.SUPPORTS,
    RelationType.CONTRADICTS,
    RelationType.DEPENDS_ON,
    RelationType.RELATED,
)


class ExtractedRelation(BaseModel):
    """A relation between two items of the same extraction batch (by index)."""

    model_config = ConfigDict(extra="ignore")
    rel: RelationType
    target_index: int = Field(ge=0)


class ExtractedMemory(BaseModel):
    """One memory proposed by the LLM. Deterministic code decides what is stored."""

    model_config = ConfigDict(extra="ignore")
    type: MemoryType
    content: str = Field(min_length=3, max_length=2000)
    origin: Origin
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_quote: str = Field(min_length=1, max_length=2000)
    temporal_status: Validity = Validity.CURRENT
    relations: list[ExtractedRelation] = Field(default_factory=list)

    @field_validator("content", "evidence_quote")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("must not be blank")
        return v


class ExtractionResult(BaseModel):
    model_config = ConfigDict(extra="ignore")
    memories: list[ExtractedMemory] = Field(default_factory=list, max_length=50)


# ---------------------------------------------------------------------------
# Read models returned by the repository
# ---------------------------------------------------------------------------
class _Read(BaseModel):
    model_config = ConfigDict(from_attributes=True, frozen=True)


class SessionRecord(_Read):
    session_id: str
    scope_id: str
    title: str | None
    started_at: datetime
    ended_at: datetime | None
    meta: dict[str, Any] | None


class SourceRecord(_Read):
    source_id: str
    kind: str
    uri: str | None
    title: str | None
    content_hash: str | None
    created_at: datetime


class EpisodeRecord(_Read):
    episode_id: str
    session_id: str
    scope_id: str
    turn_idx: int
    role: Role
    content: str
    content_hash: str
    token_count: int
    source_id: str | None
    created_at: datetime
    occurred_at: datetime | None = None

    @property
    def when(self) -> datetime:
        """Source time: when it happened (dataset date) or, if unknown, when it was recorded."""
        return self.occurred_at or self.created_at


class EvidenceRecord(_Read):
    memory_id: str
    episode_id: str
    source_id: str | None
    span_start: int | None
    span_end: int | None
    quote: str
    match: EvidenceMatch


class LinkRecord(_Read):
    src_id: str
    dst_id: str
    rel: RelationType
    version_id: str | None
    origin: LinkOrigin
    confidence: float


class MemoryRecord(_Read):
    memory_id: str
    scope_id: str
    session_id: str | None
    type: MemoryType
    content: str
    origin: Origin
    confidence: float
    asserted_validity: Validity | None
    created_by: str
    extraction_episode_id: str | None
    prompt_version: str | None
    llm_model: str | None
    content_hash: str
    token_count: int
    created_at: datetime
    evidence: tuple[EvidenceRecord, ...] = ()


class VersionRecord(_Read):
    version_id: str
    scope_id: str
    strategy: str
    status: VersionStatus
    parent_version_id: str | None
    storage_budget_b: int | None
    stored_tokens: int | None
    config_hash: str
    config: dict[str, Any]
    llm_model: str | None
    llm_digest: str | None
    tokenizer_name: str
    tokenizer_revision: str | None
    embedding_model: str | None
    prompt_versions: dict[str, Any] | None
    created_at: datetime
    finalized_at: datetime | None
    error: str | None


class MemberRecord(_Read):
    version_id: str
    memory_id: str
    validity: Validity
    importance: float
    storage_tokens: int


class SummaryRecord(_Read):
    summary_id: str
    scope_id: str
    kind: str
    level: int
    session_id: str | None
    content: str
    token_count: int
    target_tokens: int
    truncated: bool
    prompt_version: str
    llm_model: str
    cache_key: str
    created_at: datetime


class NewMember(BaseModel):
    """Input for adding a memory to a version under construction."""

    memory_id: str
    validity: Validity
    importance: float = Field(0.5, ge=0.0, le=1.0)


class NewLink(BaseModel):
    src_id: str
    dst_id: str
    rel: RelationType
    origin: LinkOrigin
    confidence: float = Field(1.0, ge=0.0, le=1.0)
