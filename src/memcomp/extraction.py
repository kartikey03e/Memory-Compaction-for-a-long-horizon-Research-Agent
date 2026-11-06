"""Memory extraction: Qwen proposes, deterministic code verifies.

The LLM returns typed candidate memories with a verbatim evidence quote. Code then:
* validates the JSON with Pydantic (retrying once with the error),
* locates the quote in the episode to get character spans (exact / normalised / none),
* forces ``origin=model_inferred`` for memories taken from assistant turns,
* drops invalid intra-batch relations and exact in-batch duplicates.
Nothing is written here; persistence happens in the repository.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from memcomp.llm import LLMClient, chat_structured
from memcomp.logging_setup import get_logger
from memcomp.prompts import EXTRACTION, Prompt, load_prompt
from memcomp.schemas import (
    EXTRACTABLE_RELATIONS,
    EpisodeRecord,
    EvidenceMatch,
    ExtractionResult,
    MemoryType,
    Origin,
    RelationType,
    Role,
    Validity,
)

log = get_logger("extraction")
_WS = re.compile(r"\s+")


@dataclass(frozen=True)
class LocatedQuote:
    quote: str
    span_start: int | None
    span_end: int | None
    match: EvidenceMatch


@dataclass
class PreparedMemory:
    type: MemoryType
    content: str
    origin: Origin
    confidence: float
    asserted_validity: Validity
    evidence: LocatedQuote
    relations: list[tuple[RelationType, int]] = field(default_factory=list)  # (rel, index in kept list)
    llm_origin: Origin | None = None  # what the LLM said, if code overrode it


@dataclass
class ExtractionOutcome:
    episode_id: str
    memories: list[PreparedMemory]
    dropped: list[tuple[int, str]]
    prompt_id: str
    llm_model: str
    raw_outputs: list[str]


def normalize(text: str) -> str:
    return _WS.sub(" ", text).strip().casefold()


def locate_quote(haystack: str, quote: str) -> LocatedQuote:
    """Find ``quote`` in ``haystack``; return char offsets into the original text."""
    q = quote.strip().strip('"').strip()
    if not q:
        return LocatedQuote(quote, None, None, EvidenceMatch.NONE)
    i = haystack.find(q)
    if i >= 0:
        return LocatedQuote(q, i, i + len(q), EvidenceMatch.EXACT)
    # Whitespace/case-insensitive search with an index map back to the original.
    norm_chars: list[str] = []
    idx_map: list[int] = []
    prev_space = True
    for j, ch in enumerate(haystack):
        if ch.isspace():
            if not prev_space:
                norm_chars.append(" ")
                idx_map.append(j)
            prev_space = True
        else:
            norm_chars.append(ch.casefold())
            idx_map.append(j)
            prev_space = False
    nh = "".join(norm_chars)
    nq = normalize(q)
    k = nh.find(nq)
    if k >= 0 and nq:
        start, end = idx_map[k], idx_map[k + len(nq) - 1] + 1
        return LocatedQuote(haystack[start:end], start, end, EvidenceMatch.NORMALIZED)
    return LocatedQuote(q, None, None, EvidenceMatch.NONE)


_PARA = re.compile(r"\n\s*\n|\n")
_SENT = re.compile(r"(?<=[.!?])\s+")


def split_for_extraction(text: str, max_tokens: int, count) -> list[str]:
    """Split ``text`` into contiguous substrings of <= ``max_tokens`` tokens, preferring paragraph and
    then sentence boundaries. Every piece is a verbatim substring, so quotes still locate exactly."""
    if count(text) <= max_tokens:
        return [text]
    pieces: list[str] = []
    for para in [p for p in _PARA.split(text) if p.strip()]:
        if count(para) <= max_tokens:
            pieces.append(para)
            continue
        for sent in [s for s in _SENT.split(para) if s.strip()]:
            if count(sent) <= max_tokens:
                pieces.append(sent)
            else:  # a single huge sentence: cut on word boundaries
                words, cur = sent.split(" "), ""
                for w in words:
                    cand = f"{cur} {w}".strip()
                    if cur and count(cand) > max_tokens:
                        pieces.append(cur)
                        cand = w
                    cur = cand
                if cur:
                    pieces.append(cur)
    chunks: list[str] = []
    for p in pieces:  # greedily re-join small pieces up to the limit
        if chunks and count(chunks[-1] + "\n" + p) <= max_tokens:
            chunks[-1] = chunks[-1] + "\n" + p
        else:
            chunks.append(p)
    return chunks


class MemoryExtractor:
    """``chunk_tokens``: messages longer than this are extracted piece by piece. Atomic extraction of a
    long message otherwise produces more JSON than the output budget allows (observed on LongMemEval:
    all 26 failures were assistant turns of 372-561 tokens)."""

    def __init__(self, llm: LLMClient, prompt: Prompt | None = None, structured_retries: int = 1,
                 chunk_tokens: int = 250, max_output_tokens: int = 1536):
        self.llm = llm
        self.prompt = prompt or load_prompt(*EXTRACTION)
        self.retries = structured_retries
        self.chunk_tokens = chunk_tokens
        self.max_output_tokens = max_output_tokens

    @property
    def config_id(self) -> str:
        """Identity of the extraction procedure (prompt + chunking), recorded with every ingest."""
        return f"{self.prompt.id}|chunk={self.chunk_tokens}|out={self.max_output_tokens}"

    def extract(self, episode: EpisodeRecord) -> ExtractionOutcome:
        from memcomp.tokenizer import get_tokenizer

        chunks = split_for_extraction(episode.content, self.chunk_tokens, get_tokenizer().count)
        merged: list = []
        raws: list[str] = []
        model = self.llm.model
        for i, chunk in enumerate(chunks):
            part = f" part {i + 1} of {len(chunks)}" if len(chunks) > 1 else ""
            messages = [
                {"role": "system", "content": self.prompt.text},
                {"role": "user", "content": f"MESSAGE (role={episode.role}{part}):\n<<<\n{chunk}\n>>>"},
            ]
            result, resp = chat_structured(self.llm, messages, ExtractionResult, retries=self.retries,
                                           max_tokens=self.max_output_tokens)
            raws.append(resp.text)
            model = resp.model
            offset = len(merged)
            for item in result.memories:  # relation indices are local to the chunk
                item.relations = [r.model_copy(update={"target_index": r.target_index + offset})
                                  for r in item.relations if r.target_index < len(result.memories)]
                merged.append(item)
        # Quotes are located against the FULL episode text, so spans stay exact.
        return self.postprocess(episode, ExtractionResult.model_construct(memories=merged), raw=raws, model=model)

    def postprocess(self, episode: EpisodeRecord, result: ExtractionResult, *, raw: list[str],
                    model: str) -> ExtractionOutcome:
        """Deterministic verification of LLM candidates (unit-testable without an LLM)."""
        kept: list[PreparedMemory] = []
        dropped: list[tuple[int, str]] = []
        index_map: dict[int, int] = {}
        seen: set[str] = set()
        for i, item in enumerate(result.memories):
            key = f"{item.type}|{normalize(item.content)}"
            if key in seen:
                dropped.append((i, "duplicate within extraction batch"))
                continue
            seen.add(key)
            origin, llm_origin = item.origin, None
            if episode.role == Role.ASSISTANT and origin == Origin.SOURCE_STATED:
                origin, llm_origin = Origin.MODEL_INFERRED, item.origin
            index_map[i] = len(kept)
            kept.append(PreparedMemory(
                type=item.type, content=item.content, origin=origin, confidence=item.confidence,
                asserted_validity=item.temporal_status,
                evidence=locate_quote(episode.content, item.evidence_quote), llm_origin=llm_origin))
        # Relations are resolved after dedup so indices refer to kept items.
        for i, item in enumerate(result.memories):
            if i not in index_map:
                continue
            src = kept[index_map[i]]
            for r in item.relations:
                if r.rel not in EXTRACTABLE_RELATIONS:
                    dropped.append((i, f"relation {r.rel} not allowed at extraction"))
                elif r.target_index not in index_map or r.target_index == i:
                    dropped.append((i, f"relation target {r.target_index} invalid"))
                else:
                    pair = (r.rel, index_map[r.target_index])
                    if pair not in src.relations:
                        src.relations.append(pair)
        unverified = sum(m.evidence.match == EvidenceMatch.NONE for m in kept)
        log.info("Episode %s: %d memories kept, %d issues, %d with unverified quotes",
                 episode.episode_id, len(kept), len(dropped), unverified)
        return ExtractionOutcome(episode.episode_id, kept, dropped, self.prompt.id, model, raw)
