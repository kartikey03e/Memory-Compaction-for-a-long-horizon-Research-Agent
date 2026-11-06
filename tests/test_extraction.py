import json
from datetime import datetime

import pytest
from pydantic import ValidationError

from memcomp.extraction import MemoryExtractor, locate_quote
from memcomp.llm import StructuredOutputError
from memcomp.schemas import EpisodeRecord, EvidenceMatch, ExtractionResult, Origin, RelationType, Validity

TEXT = "We switched the optimizer to AdamW.\nValidation  accuracy reached 0.912 on CIFAR-10."


def ep(role="user", content=TEXT):
    return EpisodeRecord(episode_id="ep_1", session_id="s", scope_id="p", turn_idx=0, role=role,
                         content=content, content_hash="h", token_count=1, source_id=None,
                         created_at=datetime(2026, 1, 1))


def item(**kw):
    base = {"type": "Fact", "content": "Validation accuracy reached 0.912 on CIFAR-10.", "origin": "source_stated",
            "confidence": 0.9, "evidence_quote": "accuracy reached 0.912", "temporal_status": "current",
            "relations": []}
    return {**base, **kw}


def test_locate_quote_exact_normalized_none():
    a = locate_quote(TEXT, "switched the optimizer to AdamW")
    assert a.match == EvidenceMatch.EXACT and TEXT[a.span_start:a.span_end] == "switched the optimizer to AdamW"
    b = locate_quote(TEXT, "validation accuracy reached 0.912")  # case + double space differ
    assert b.match == EvidenceMatch.NORMALIZED
    assert TEXT[b.span_start:b.span_end] == "Validation  accuracy reached 0.912"
    assert locate_quote(TEXT, "accuracy reached 0.95").match == EvidenceMatch.NONE


def test_pydantic_rejects_invalid_items():
    with pytest.raises(ValidationError):
        ExtractionResult.model_validate({"memories": [item(type="Opinion")]})
    with pytest.raises(ValidationError):
        ExtractionResult.model_validate({"memories": [item(confidence=1.5)]})
    with pytest.raises(ValidationError):
        ExtractionResult.model_validate({"memories": [item(content="  ")]})


def test_postprocess_dedup_relations_and_provenance(fake_llm):
    res = ExtractionResult.model_validate({"memories": [
        item(relations=[{"rel": "SUPPORTS", "target_index": 2}, {"rel": "SUPERSEDES", "target_index": 2},
                        {"rel": "RELATED", "target_index": 9}]),
        item(),  # exact duplicate -> dropped
        item(type="Decision", content="Switch optimizer to AdamW.", evidence_quote="switched the optimizer to AdamW"),
        item(type="Hypothesis", content="Made-up claim", evidence_quote="not in text", temporal_status="unresolved"),
    ]})
    out = MemoryExtractor(fake_llm).postprocess(ep(), res, raw=[], model="m")
    assert len(out.memories) == 3
    assert out.memories[0].relations == [(RelationType.SUPPORTS, 1)]  # index remapped after dedup
    reasons = " ".join(r for _, r in out.dropped)
    assert "duplicate" in reasons and "SUPERSEDES" in reasons and "invalid" in reasons
    assert out.memories[2].evidence.match == EvidenceMatch.NONE  # flagged, not silently trusted
    assert out.memories[2].asserted_validity == Validity.UNRESOLVED


def test_assistant_turns_are_model_inferred(fake_llm):
    res = ExtractionResult.model_validate({"memories": [item()]})
    out = MemoryExtractor(fake_llm).postprocess(ep(role="assistant"), res, raw=[], model="m")
    assert out.memories[0].origin == Origin.MODEL_INFERRED
    assert out.memories[0].llm_origin == Origin.SOURCE_STATED


def test_invalid_json_is_retried_then_accepted(fake_llm):
    fake_llm.raw_queue = ["not json", json.dumps({"memories": [item()]})]
    out = MemoryExtractor(fake_llm).extract(ep())
    assert len(out.memories) == 1 and len(fake_llm.calls) == 2
    assert "invalid" in fake_llm.calls[1]["messages"][-1]["content"]


def test_persistent_invalid_output_raises(fake_llm):
    fake_llm.raw_queue = ['{"memories": [{"type": "Nope"}]}'] * 2
    with pytest.raises(StructuredOutputError) as e:
        MemoryExtractor(fake_llm).extract(ep())
    assert len(e.value.raw) == 2


def test_schema_sent_to_llm(fake_llm):
    MemoryExtractor(fake_llm).extract(ep())
    schema = fake_llm.calls[0]["schema"]
    assert schema["properties"]["memories"]["type"] == "array"


def test_split_for_extraction_keeps_verbatim_substrings(tok):
    from memcomp.extraction import split_for_extraction

    text = ("Para one sentence. " * 30).strip() + "\n\n" + ("Second paragraph, longer text here. " * 40).strip() \
           + "\n" + "word " * 400
    chunks = split_for_extraction(text, 60, tok.count)
    assert len(chunks) > 3 and all(tok.count(c) <= 60 for c in chunks)
    assert all(piece in text for c in chunks for piece in c.split("\n"))  # every piece is verbatim
    assert split_for_extraction("short", 60, tok.count) == ["short"]


def test_long_messages_extracted_in_chunks_with_exact_spans(fake_llm):
    import re as _re

    def per_sentence(t):
        body = t.split("<<<", 1)[-1].rsplit(">>>", 1)[0]
        sents = [s.strip() for s in _re.split(r"(?<=[.])\s+", body) if s.strip()]
        return {"memories": [{"type": "Fact", "content": s, "origin": "source_stated", "confidence": 0.9,
                              "evidence_quote": s, "relations": [{"rel": "RELATED", "target_index": 0}] if i else []}
                             for i, s in enumerate(sents)]}

    fake_llm.extract = per_sentence
    content = " ".join(f"Setting number {i} has value {i * 7}." for i in range(80))
    e = ep(content=content)
    out = MemoryExtractor(fake_llm, chunk_tokens=120).extract(e)
    assert len(fake_llm.calls) > 1  # chunked
    assert len(out.memories) == 80
    for m in out.memories:
        assert m.evidence.match == EvidenceMatch.EXACT
        assert content[m.evidence.span_start:m.evidence.span_end] == m.evidence.quote
    assert all(j < len(out.memories) for m in out.memories for _, j in m.relations)
