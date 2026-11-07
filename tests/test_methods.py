"""P2 memory methods with FakeLLM (scripted summaries) and FakeEmbedder. No Ollama."""
import re

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DatabaseError

from memcomp.config import get_settings
from memcomp.extraction import ExtractionOutcome, LocatedQuote, PreparedMemory
from memcomp.methods import REGISTRY, MethodContext, get_method
from memcomp.schemas import EvidenceMatch, MemoryType, Origin, Validity, VersionStatus

ALL = ["uncompacted", "full_history", "truncation", "naive_summary", "M-I", "M-II", "M-III", "M-IV", "M-IV2"]
BUDGETED = ["truncation", "naive_summary", "M-I", "M-II", "M-III", "M-IV", "M-IV2"]

# (session, user text, [(type, content, asserted_validity)])
CORPUS = [
    (0, "We train ResNet-18 on CIFAR-10 with SGD lr 0.1. Validation accuracy is 0.912 on CIFAR-10.",
     [("Fact", "ResNet-18 is trained on CIFAR-10 with SGD lr 0.1.", "current"),
      ("Fact", "Validation accuracy is 0.912 on CIFAR-10.", "current")]),
    (0, "We decided to use AdamW from now on. Hypothesis: warmup helps.",
     [("Decision", "Use AdamW from now on.", "current"),
      ("Hypothesis", "Learning-rate warmup helps.", "current")]),
    (1, "The validation accuracy is 0.912 on CIFAR-10 again. Should we try label smoothing?",
     [("Fact", "The validation accuracy is 0.912 on CIFAR-10", "current"),  # near-duplicate
      ("Question", "Should we try label smoothing?", "current")]),
    (1, "We previously used dropout 0.5, now dropout is 0.1.",
     [("Fact", "Dropout was 0.5.", "historical"), ("Fact", "Dropout is 0.1.", "current")]),
    (2, "Use AdamW from now on. Mixup gave +1.2 points.",
     [("Decision", "Use AdamW from now on.", "current"),  # exact duplicate
      ("Evidence", "Mixup gave +1.2 points.", "current")]),
]


def summarizer_answer(msgs):
    """Scripted 'LLM summary': echoes the words of the material (often too long -> truncation)."""
    body = msgs[-1]["content"]
    words = re.findall(r"[\w.+-]+", body.split("NEW MATERIAL:")[-1])
    return "SUMMARY: " + " ".join(words)


@pytest.fixture
def scope(repo):
    sessions = [repo.create_session("proj", title=f"s{i}") for i in range(3)]
    for si, utter, items in CORPUS:
        sid = sessions[si].session_id
        ep = repo.record_episode(sid, "user", utter)
        repo.record_episode(sid, "assistant", "Noted.")
        pms = [PreparedMemory(type=MemoryType(t), content=c, origin=Origin.SOURCE_STATED, confidence=0.9,
                              asserted_validity=Validity(v),
                              evidence=LocatedQuote(c[:10], None, None, EvidenceMatch.NONE)) for t, c, v in items]
        repo.save_extraction(ExtractionOutcome(ep.episode_id, pms, [], "extraction@v1#test", "fake", []))
    for s in sessions:
        repo.end_session(s.session_id)
    return "proj"


@pytest.fixture
def mctx(repo, tok, fake_llm, fake_embedder):
    fake_llm.answer = summarizer_answer
    return MethodContext(repo=repo, tok=tok, settings=get_settings(), llm=fake_llm, embedder=fake_embedder)


def build(mctx, name, scope, B=None, **params):
    m = get_method(name, mctx, **params)
    return m, m.build(scope, B)


def test_registry_has_all_methods():
    assert set(ALL) == set(REGISTRY)


@pytest.mark.parametrize("name", BUDGETED)
@pytest.mark.parametrize("B", [40, 120, 400])
def test_budgeted_methods_respect_B_and_charge_rendered_text(mctx, scope, tok, name, B):
    m, v = build(mctx, name, scope, B)
    assert v.status == VersionStatus.READY and v.storage_budget_b == B
    snap = mctx.repo.render_snapshot(v.version_id, m.render)
    assert v.stored_tokens == sum(tok.count(t) for t in snap.texts.values()) <= B


@pytest.mark.parametrize("name", ["uncompacted", "full_history"])
def test_reference_methods_ignore_B(mctx, scope, name):
    _, v = build(mctx, name, scope, 10)
    assert v.storage_budget_b is None and v.stored_tokens > 10


@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("R", [15, 60, 300])
def test_retrieval_respects_R_exactly(mctx, scope, tok, name, R):
    m, v = build(mctx, name, scope, 300)
    ctx = m.retrieve(v.version_id, "What is the validation accuracy?", R)
    assert ctx.tokens == tok.count(ctx.text) <= R
    if ctx.unit_keys:
        assert ctx.text.startswith("[1] ")
    snap = mctx.repo.render_snapshot(v.version_id, m.render)
    assert set(ctx.unit_keys) <= set(snap.texts)  # only retained units can be shown


def test_full_history_and_truncation(mctx, scope, repo):
    _, full = build(mctx, "full_history", scope)
    all_eps = repo.list_episodes(scope_id=scope)
    assert len(repo.snapshot(full.version_id).episodes) == len(all_eps) == 10
    m, tr = build(mctx, "truncation", scope, 60)
    kept = [e.episode.episode_id for e in repo.snapshot(tr.version_id).episodes]
    assert kept and kept == [e.episode_id for e in all_eps][-len(kept):]  # newest contiguous suffix
    ctx = m.retrieve(tr.version_id, "anything", 1000)
    assert "Mixup" in ctx.text and "ResNet-18" not in ctx.text


def test_m1_semantic_dedup_and_plain_text(mctx, scope, repo):
    m, v = build(mctx, "M-I", scope, 1000)
    snap = repo.render_snapshot(v.version_id, m.render)
    texts = list(snap.texts.values())
    assert sum("0.912" in t for t in texts) == 1  # near-duplicate removed
    assert sum("AdamW" in t for t in texts) == 1  # exact duplicate removed too (cos = 1)
    assert not any(t.startswith("[") for t in texts)  # no type/validity labels stored
    reasons = {d["reason"] for d in repo.list_decisions(v.version_id)}
    assert "semantic near-duplicate" in reasons


def test_m2_types_exact_dedup_and_scoring(mctx, scope, repo):
    m, v = build(mctx, "M-II", scope, 1000)
    texts = list(repo.render_snapshot(v.version_id, m.render).texts.values())
    assert sum("AdamW" in t for t in texts) == 1  # exact dup removed
    assert sum("0.912" in t for t in texts) == 2  # near-dup kept: M-II has no semantic dedup
    assert "[Fact|historical] Dropout was 0.5." in texts
    assert "[Question|unresolved] Should we try label smoothing?" in texts
    # Tight budget keeps the Decision over the older Hypothesis
    m, v = build(mctx, "M-II", scope, 25)
    kept = " ".join(repo.render_snapshot(v.version_id, m.render).texts.values())
    assert "AdamW" in kept and "warmup" not in kept


def test_naive_summary_truncation_provenance_and_cache(mctx, scope, repo, fake_llm, tok):
    m, v = build(mctx, "naive_summary", scope, 50)
    snap = repo.snapshot(v.version_id)
    (s,) = [x.summary for x in snap.summaries]
    assert s.kind == "rolling" and s.truncated and s.token_count <= 50
    src = repo.summary_sources(s.summary_id)
    assert ("summary", s.summary_id) not in src and any(k == "summary" for k, _ in src)  # chained over sessions
    assert any(k == "episode" for k, _ in src)
    calls = len(fake_llm.calls)
    build(mctx, "naive_summary", scope, 50)  # identical inputs -> served from cache
    assert len(fake_llm.calls) == calls
    with pytest.raises(DatabaseError):  # summaries are write-once
        with repo.db.engine.begin() as c:
            c.execute(text(f"UPDATE summaries SET content='x' WHERE summary_id='{s.summary_id}'"))


def test_m3_levels_budget_split_and_retrieval(mctx, scope, repo, fake_llm):
    m, v = build(mctx, "M-III", scope, 1000)  # L2 target 150; at B=90 it is the 64 minimum
    snap = repo.render_snapshot(v.version_id, m.render)
    kinds = [x.summary.kind for x in snap.summaries]
    assert kinds.count("project") == 1 and 1 <= kinds.count("session") <= 3
    assert any(k.startswith("m:") for k in snap.texts)  # L0 claims fill the rest
    ctx = m.retrieve(v.version_id, "label smoothing", 200)
    assert ctx.text.startswith("[1] [project overview]")
    # Tight B: older sessions' L1 dropped, L2 kept; L1 summaries reused from cache
    calls = len(fake_llm.calls)
    m2, v2 = build(mctx, "M-III", scope, 90)
    kinds2 = [x.summary.kind for x in repo.snapshot(v2.version_id).summaries]
    assert "project" in kinds2 and kinds2.count("session") < 3
    assert len(fake_llm.calls) - calls == 1  # only the B-dependent L2 overview was regenerated
    assert v2.stored_tokens <= 90


def test_faiss_index_rebuilt_from_authoritative_store(mctx, scope, repo, tok, fake_embedder):
    m, v = build(mctx, "M-II", scope, 1000)
    a = m.retrieve(v.version_id, "dropout", 80)
    fresh = get_method("M-II", MethodContext(repo=repo, tok=tok, embedder=fake_embedder))  # empty index
    b = fresh.retrieve(v.version_id, "dropout", 80)
    assert a.text == b.text and "Dropout" in b.text.split("\n")[0]


def test_versions_record_reproducibility_metadata(mctx, scope, repo):
    _, v1 = build(mctx, "M-I", scope, 200)
    _, v2 = build(mctx, "M-II", scope, 200)
    _, v3 = build(mctx, "truncation", scope, 200)
    assert v1.config_hash != v2.config_hash != v3.config_hash
    assert v1.config["budget_b"] == 200 and v1.embedding_model == "fake-bow@test"
    assert v3.embedding_model is None and "embedding_model" not in v3.config
    assert v2.prompt_versions["extraction"] == "extraction@v1#test"
    assert {d["action"] for d in repo.list_decisions(v2.version_id)} >= {"keep", "drop"}


def test_all_methods_share_the_same_input_pool(mctx, scope, repo):
    pool = {m.memory_id for m in repo.list_memories(scope_id=scope)}
    for name in ("uncompacted", "M-I", "M-II", "M-III"):
        _, v = build(mctx, name, scope, 1000)
        assert {m.memory_id for m in repo.list_members(v.version_id)} <= pool


def test_unknown_params_rejected(mctx):
    with pytest.raises(TypeError):
        get_method("M-I", mctx, nonsense=1)


def test_agent_uses_configured_method(repo, tok, fake_llm, fake_embedder):
    from memcomp.agent import ResearchAgent
    from tests.test_agent import scripted_extract

    fake_llm.extract = scripted_extract
    agent = ResearchAgent(repo, fake_llm, tok, memory_method="M-II", embedder=fake_embedder)
    s1 = agent.start_session("p")
    agent.ask(s1.session_id, "Our validation accuracy is 0.912.")
    v = agent.end_session(s1.session_id)
    assert v.strategy == "M-II" and v.storage_budget_b == get_settings().storage_budget_b
    s2 = agent.start_session("p")
    t = agent.ask(s2.session_id, "What was the accuracy?")
    assert t.context.provider == "M-II" and "[Fact|current] Validation accuracy is 0.912." in t.context.text


@pytest.mark.parametrize("B", [40, 120, 400])
def test_dated_m2_respects_B_and_shows_earliest_evidence_date(mctx, scope, tok, B):
    m, v = build(mctx, "M-II", scope, B, dates="first_md")
    snap = mctx.repo.render_snapshot(v.version_id, m.render)
    assert v.stored_tokens == sum(tok.count(t) for t in snap.texts.values()) <= B
    date = re.compile(r" \([A-Z][a-z]{2} \d{1,2}\)$")
    assert snap.texts and all(date.search(t) for t in snap.texts.values())


def test_plain_m2_is_unchanged_by_the_dates_option(mctx, scope):
    m, v = build(mctx, "M-II", scope, 400)
    snap = mctx.repo.render_snapshot(v.version_id, m.render)
    by_id = {mm.memory.memory_id: mm for mm in snap.members}
    assert snap.texts == {k: f"[{by_id[k[2:]].memory.type.value}|{by_id[k[2:]].validity}] {by_id[k[2:]].memory.content}"
                          for k in snap.texts}
    assert m.mem_dates([mm.memory for mm in snap.members]) == {}


@pytest.mark.parametrize("B", [40, 120, 400])
def test_compact_dated_m2_respects_B_and_uses_m4v2_unit_format(mctx, scope, tok, B):
    m, v = build(mctx, "M-II", scope, B, dates="first_md", render="compact")
    snap = mctx.repo.render_snapshot(v.version_id, m.render)
    assert v.stored_tokens == sum(tok.count(t) for t in snap.texts.values()) <= B
    for mm in snap.members:
        t = snap.texts["m:" + mm.memory.memory_id]
        assert "|" not in t.split(" ")[0] and not t.startswith("Fact:")
        assert ("[" + mm.validity + "]" in t) == (mm.validity != "current")
        assert re.search(r" \([A-Z][a-z]{2} \d{1,2}\)$", t)
