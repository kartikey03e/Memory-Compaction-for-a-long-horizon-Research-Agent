"""REAL local-LLM tests (Ollama + qwen2.5:7b). Skipped automatically if Ollama is down.

Run only these:   pytest -m ollama
Skip them:        pytest -m "not ollama"
"""
import pytest

from memcomp.agent import ResearchAgent
from memcomp.extraction import MemoryExtractor
from memcomp.graph import NetworkXGraphStore
from memcomp.llm import LLMUnavailableError, OllamaClient
from memcomp.schemas import EvidenceMatch, MemoryType, VersionStatus

pytestmark = pytest.mark.ollama

SESSION1 = ("For the CIFAR-10 baseline we trained ResNet-18 with SGD, lr 0.1, batch size 128 for 200 epochs. "
            "Final test accuracy was 94.2%. We decided to switch to AdamW for the next runs. "
            "Open question: does label smoothing help at this scale?")


@pytest.fixture
def llm(tok):
    c = OllamaClient(tokenizer=tok)
    try:
        c.ping()
    except LLMUnavailableError as e:
        pytest.skip(f"Ollama not available: {e}")
    yield c
    c.close()


def test_ping_reports_model_and_digest(llm):
    info = llm.ping()
    assert info["model"] == "qwen2.5:7b" and len(info["digest"]) == 64


def test_local_token_count_matches_ollama(llm):
    for msgs in ([{"role": "system", "content": "Be terse."}, {"role": "user", "content": SESSION1}],
                 [{"role": "user", "content": "Reply with the word OK."}]):
        r = llm.chat(msgs, max_tokens=4)
        assert r.prompt_tokens == r.prompt_tokens_local, (r.prompt_tokens, r.prompt_tokens_local)


def test_real_structured_extraction(llm, repo):
    s = repo.create_session("live")
    ep = repo.record_episode(s.session_id, "user", SESSION1)
    out = MemoryExtractor(llm).extract(ep)
    types = {m.type for m in out.memories}
    print("\n".join(f"  {m.type.value:13} {m.evidence.match.value:10} {m.content}" for m in out.memories))
    assert len(out.memories) >= 3
    assert MemoryType.DECISION in types or MemoryType.QUESTION in types
    joined = " ".join(m.content for m in out.memories)
    assert "94.2" in joined and "0.1" in joined  # exact values preserved
    verified = sum(m.evidence.match != EvidenceMatch.NONE for m in out.memories)
    assert verified / len(out.memories) >= 0.5
    ids = repo.save_extraction(out)
    assert all(m.evidence and m.evidence[0].episode_id == ep.episode_id for m in repo.get_memories(ids))


def test_real_agent_two_sessions_recall(llm, repo, tok):
    agent = ResearchAgent(repo, llm, tok, projectors=[NetworkXGraphStore()])
    s1 = agent.start_session("live")
    t1 = agent.ask(s1.session_id, SESSION1)
    assert t1.extracted_memory_ids
    v1 = agent.end_session(s1.session_id)
    assert v1.status == VersionStatus.READY

    s2 = agent.start_session("live")
    t2 = agent.ask(s2.session_id, "What test accuracy did the ResNet-18 CIFAR-10 baseline reach?")
    print("\nANSWER:", t2.answer)
    assert "94.2" in t2.answer
    assert t2.prompt_tokens is None or t2.prompt_tokens < 8192
    v2 = agent.end_session(s2.session_id)
    assert v2.parent_version_id == v1.version_id
