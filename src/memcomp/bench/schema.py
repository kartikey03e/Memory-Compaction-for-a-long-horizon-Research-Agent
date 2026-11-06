"""Dataset-independent benchmark format. Every adapter (RMB, LongMemEval, LoCoMo) produces these."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class BenchTurn(BaseModel):
    role: str  # user | assistant
    content: str


class BenchSession(BaseModel):
    session_id: str  # id in the source dataset
    date: datetime  # source time of the session (naive UTC)
    turns: list[BenchTurn]


class BenchQuestion(BaseModel):
    question_id: str
    qtype: str
    question: str
    answer: str
    question_date: datetime | None = None
    # Deterministic scoring: every group must match (any alternative within a group).
    keys: list[list[str]] = Field(default_factory=list)
    # Values that signal a stale answer if present without the keys (e.g. a superseded value).
    stale: list[str] = Field(default_factory=list)
    abstention: bool = False  # correct behaviour is to say the information is not available
    evidence_sessions: list[str] = Field(default_factory=list)  # source session ids holding the answer
    # Research-critical facts that a memory version should retain (RMB): key groups as above.
    critical: list[list[str]] = Field(default_factory=list)


class BenchInstance(BaseModel):
    dataset: str  # e.g. "rmb-v1", "longmemeval_s"
    instance_id: str
    sessions: list[BenchSession]  # chronological
    questions: list[BenchQuestion]
    meta: dict = Field(default_factory=dict)
