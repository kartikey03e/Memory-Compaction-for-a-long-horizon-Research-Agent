"""Agent tests with a scripted FakeLLM (no Ollama). See tests/integration for real-model tests."""
from memcomp.agent import ResearchAgent, default_validity
from memcomp.graph import NetworkXGraphStore
from memcomp.schemas import MemoryType, Role, Validity, VersionStatus


def scripted_extract(text: str) -> dict:
    out = []
    if "0.912" in text:
        out.append({"type": "Fact", "content": "Validation accuracy is 0.912.", "origin": "source_stated",
                    "confidence": 0.95, "evidence_quote": "accuracy is 0.912", "relations": []})
    if "Should we" in text:
        out.append({"type": "Question", "content": "Should we try label smoothing?", "origin": "source_stated",
                    "confidence": 0.9, "evidence_quote": "Should we try label smoothing?", "relations": []})
    return {"memories": out}


def make_agent(repo, tok, fake_llm, **kw):
    fake_llm.extract = scripted_extract
    return ResearchAgent(repo, fake_llm, tok, projectors=[NetworkXGraphStore()], **kw)


def test_turn_records_episodes_memories_and_context(repo, tok, fake_llm):
    agent = make_agent(repo, tok, fake_llm)
    s = agent.start_session("proj")
    t1 = agent.ask(s.session_id, "Our validation accuracy is 0.912 with AdamW.")
    assert len(t1.extracted_memory_ids) == 1 and t1.answer == "OK (fake answer)"
    eps = repo.list_episodes(session_id=s.session_id)
    assert [(e.role, e.turn_idx) for e in eps] == [(Role.USER, 0), (Role.ASSISTANT, 1)]

    t2 = agent.ask(s.session_id, "Should we try label smoothing?")
    assert t1.extracted_memory_ids[0] in t2.context.memory_ids
    assert t2.context.tokens <= 2048
    system_prompt = fake_llm.calls[-1]["messages"][0]["content"]
    assert "0.912" in system_prompt and "|Question|unresolved|" in system_prompt
    # session window carries the previous turn
    assert any(m["content"].startswith("Our validation") for m in fake_llm.calls[-1]["messages"][1:])


def test_retrieval_budget_r_is_enforced(repo, tok, fake_llm, monkeypatch):
    from memcomp.config import get_settings
    monkeypatch.setenv("RETRIEVAL_BUDGET_R", "80")  # one memory line is ~30 tokens
    get_settings.cache_clear()
    agent = make_agent(repo, tok, fake_llm)
    s = agent.start_session("proj")
    for _ in range(5):
        agent.ask(s.session_id, "accuracy is 0.912 again")
    t = agent.ask(s.session_id, "anything")
    assert 0 < t.context.tokens <= 80
    assert 1 <= len(t.context.memory_ids) < 5
    assert t.context.tokens == tok.count(t.context.text)


def test_multi_session_snapshot_versions(repo, tok, fake_llm):
    agent = make_agent(repo, tok, fake_llm)
    s1 = agent.start_session("proj")
    agent.ask(s1.session_id, "Validation accuracy is 0.912.")
    v1 = agent.end_session(s1.session_id)
    assert v1.status == VersionStatus.READY and repo.active_version("proj").version_id == v1.version_id

    s2 = agent.start_session("proj")
    t = agent.ask(s2.session_id, "Should we try label smoothing?")
    assert any(repo.get_memories([i])[0].session_id == s1.session_id for i in t.context.memory_ids)
    v2 = agent.end_session(s2.session_id)
    assert v2.parent_version_id == v1.version_id
    assert len(repo.list_members(v2.version_id)) == 2 and len(repo.list_members(v1.version_id)) == 1
    assert v2.prompt_versions["extraction"].startswith("extraction@v2#")
    # A different project scope is untouched
    s3 = agent.start_session("other")
    t3 = agent.ask(s3.session_id, "hello")
    assert t3.context.memory_ids == [] and repo.active_version("other") is None


def test_extraction_failure_keeps_episode(repo, tok, fake_llm):
    agent = make_agent(repo, tok, fake_llm)
    fake_llm.raw_queue = ["garbage", "garbage"]
    s = agent.start_session("proj")
    t = agent.ask(s.session_id, "Validation accuracy is 0.912.")
    assert t.extracted_memory_ids == [] and "extraction failed" in t.extraction_issues[0]
    assert repo.get_episode(t.user_episode_id).content == "Validation accuracy is 0.912."


def test_source_ingestion_links_provenance(repo, tok, fake_llm):
    agent = make_agent(repo, tok, fake_llm)
    s = agent.start_session("proj")
    src_id, ids = agent.ingest_source(s.session_id, "paper", "Table 2: accuracy is 0.912.", uri="arxiv:0000.0000")
    m = repo.get_memories(ids)[0]
    assert m.evidence[0].source_id == src_id


def test_default_validity_rule():
    assert default_validity(MemoryType.QUESTION, Validity.CURRENT) == Validity.UNRESOLVED
    assert default_validity(MemoryType.FACT, Validity.HISTORICAL) == Validity.HISTORICAL
    assert default_validity(MemoryType.FACT, None) == Validity.CURRENT
