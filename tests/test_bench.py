"""P5 benchmark/evaluation tests (FakeLLM + FakeEmbedder; no Ollama)."""
import json
import re
from datetime import datetime

import pytest

from memcomp.bench import locomo, longmemeval as L, metrics as MX
from memcomp.bench.ingest import ingest
from memcomp.bench.report import write_report
from memcomp.bench.rmb import generate
from memcomp.bench.runner import RunConfig, Runner, score
from memcomp.config import get_settings
from memcomp.extraction import MemoryExtractor
from memcomp.graph import NetworkXGraphStore
from memcomp.methods import MethodContext


# ---------------------------------------------------------------- metrics
@pytest.mark.parametrize("key,text,ok", [
    ("0.1", "dropout is now 0.10", True), ("0.1", "lr 0.15", False), ("94.2", "accuracy 94.2%", True),
    ("10000", "a held-out set of 10,000 examples", True), ("AdamW", "we use adamw.", True),
    ("Adam", "we use AdamW", False), ("level 100", "Your previous goal was Level 100.", True),
])
def test_key_present(key, text, ok):
    assert MX.key_present(key, text) is ok


def test_scoring_primitives():
    assert MX.key_match([["0.05"], ["0.0005"]], "it used 0.05; now 0.0005") and not MX.key_match([], "x")
    assert MX.stale_answer(["0.05"], [["0.0005"]], "We use 0.05.") and not MX.stale_answer(["0.05"], [["0.0005"]],
                                                                                              "0.0005 (was 0.05)")
    assert MX.abstained("I don't know from memory.") and MX.abstained("This was not mentioned.")
    assert not MX.abstained("The optimizer is AdamW.")
    assert MX.token_f1("Business Administration", "business administration degree") == pytest.approx(0.8)
    assert MX.retention([["0.1"], ["AdamW"]], "[Fact] dropout 0.1") == (1, 2)


# ---------------------------------------------------------------- RMB
QTYPES = {"exact_recall", "current_value", "previous_value", "contradiction", "decision", "open_question",
          "resolved_question", "dependency", "temporal", "abstention"}


@pytest.mark.parametrize("seed", range(25))
def test_rmb_is_deterministic_self_consistent_and_complete(seed):
    a, b = generate(seed), generate(seed)
    assert a.model_dump_json() == b.model_dump_json()
    assert {q.qtype for q in a.questions} == QTYPES
    transcript = "\n".join(t.content for s in a.sessions for t in s.turns)
    sids = {s.session_id for s in a.sessions}
    for q in a.questions:
        if q.keys:
            assert MX.key_match(q.keys, q.answer), q.question_id  # gold satisfies its own keys
        assert set(q.evidence_sessions) <= sids
        for g in q.critical:  # every research-critical fact is actually in the source history
            assert any(MX.key_present(k, transcript) for k in g), (q.question_id, g)
        for s in q.stale:
            assert not MX.key_match(q.keys, s)
    assert [s.date for s in a.sessions] == sorted(s.date for s in a.sessions)


def test_rmb_distinct_across_seeds():
    assert len({generate(s).sessions[0].turns[2].content for s in range(10)}) > 5


# ---------------------------------------------------------------- adapters
LME_RECORD = {
    "question_id": "q1", "question_type": "knowledge-update", "question": "What is my current goal?",
    "answer": "level 150", "question_date": "2023/06/01 (Thu) 10:00",
    "haystack_session_ids": ["a", "b", "c", "d"],
    "haystack_dates": ["2023/05/20 (Sat) 02:21", "2023/05/02 (Tue) 09:00", "2023/05/25 (Thu) 12:00",
                       "2023/05/10 (Wed) 08:00"],
    "haystack_sessions": [[{"role": "user", "content": "goal is level 100"}],
                          [{"role": "user", "content": "unrelated"}],
                          [{"role": "user", "content": "new goal level 150"},
                           {"role": "assistant", "content": "great"}],
                          [{"role": "user", "content": "noise"}]],
    "answer_session_ids": ["a", "c"],
}


def test_longmemeval_adapter_subset_and_full():
    sub = L.to_instance(LME_RECORD, distractors=1, seed=0)
    assert {"a", "c"} <= {s.session_id for s in sub.sessions} and len(sub.sessions) == 3
    assert [s.date for s in sub.sessions] == sorted(s.date for s in sub.sessions)
    assert sub.meta["subset"].startswith("answer_sessions+1")
    full = L.to_instance(LME_RECORD, distractors=None)
    assert [s.session_id for s in full.sessions] == ["b", "d", "a", "c"] and full.meta["subset"] == "full"
    q = full.questions[0]
    assert q.keys == [["level 150"]] and q.question_date == datetime(2023, 6, 1, 10) and not q.abstention
    abs_rec = {**LME_RECORD, "question_id": "q1_abs"}
    assert L.to_instance(abs_rec).questions[0].abstention


def test_longmemeval_sample_is_stratified_and_seeded():
    data = [{**LME_RECORD, "question_id": f"{t}{i}", "question_type": t} for t in "xyz" for i in range(5)]
    s = L.sample(data, 6, seed=1)
    assert sorted(r["question_type"] for r in s) == list("xxyyzz") and s == L.sample(data, 6, seed=1)


def test_locomo_adapter_on_fixture_is_marked_unvalidated():
    raw = {"sample_id": "conv-x", "conversation": {
        "speaker_a": "Ann", "speaker_b": "Bo",
        "session_1": [{"speaker": "Ann", "dia_id": "D1:1", "text": "I adopted a cat named Miso."}],
        "session_1_date_time": "1:56 pm on 8 May, 2023",
        "session_2": [{"speaker": "Bo", "dia_id": "D2:1", "text": "Nice!"}],
        "session_2_date_time": "10:02 am on 3 June, 2023"},
        "qa": [{"question": "What is Ann's cat called?", "answer": "Miso", "evidence": ["D1:1"], "category": 4},
               {"question": "What is Bo's dog called?", "adversarial_answer": "Rex", "evidence": [], "category": 5}]}
    inst = locomo.to_instance(raw)
    assert not locomo.VALIDATED and inst.meta["validated"] is False
    assert inst.sessions[0].date == datetime(2023, 5, 8, 13, 56) and inst.sessions[0].turns[0].content.startswith("Ann:")
    assert inst.questions[0].evidence_sessions == ["session_1"] and inst.questions[1].abstention


# ---------------------------------------------------------------- ingest + runner (mocked LLM)
def sentence_extractor(text: str) -> dict:
    """Fake extraction: every user sentence becomes a Fact quoting itself."""
    if "NEW " in text.split("\n")[0]:  # relation-classifier call (M-IV)
        return {"judgments": []}
    body = text.split("<<<", 1)[-1].rsplit(">>>", 1)[0]
    sents = [s.strip() for s in re.split(r"(?<=[.?!])\s+", body) if len(s.strip()) > 3]
    return {"memories": [{"type": "Fact", "content": s, "origin": "source_stated", "confidence": 0.9,
                          "evidence_quote": s, "relations": []} for s in sents]}


@pytest.fixture
def bench_ctx(repo, tok, fake_llm, fake_embedder):
    fake_llm.extract = sentence_extractor
    fake_llm.answer = lambda msgs: msgs[0]["content"].split("MEMORY:\n", 1)[-1].split("\n")[0]
    return MethodContext(repo=repo, tok=tok, settings=get_settings(), llm=fake_llm, embedder=fake_embedder,
                         graph=NetworkXGraphStore())


def test_ingest_is_idempotent_and_uses_source_time(bench_ctx, repo):
    inst = generate(3)
    ex = MemoryExtractor(bench_ctx.llm)
    a = ingest(repo, ex, inst, extract_assistant=False)
    assert not a.reused and a.memories > 0 and a.extraction_failures == 0
    eps = repo.list_episodes(scope_id=a.scope_id)
    assert eps[0].occurred_at == inst.sessions[0].date and len(eps) == sum(len(s.turns) for s in inst.sessions)
    b = ingest(repo, ex, inst, extract_assistant=False)
    assert b.reused and b.scope_id == a.scope_id and len(repo.list_episodes(scope_id=a.scope_id)) == len(eps)
    c = ingest(repo, ex, inst, extract_assistant=True)  # different config -> different scope
    assert c.scope_id != a.scope_id


def test_partial_ingest_never_reused(bench_ctx, repo):
    inst = generate(4)
    ex = MemoryExtractor(bench_ctx.llm)
    first = ingest(repo, ex, inst, extract_assistant=False)
    partial = first.scope_id.replace(":a0", ":a1")
    s = repo.create_session(partial)  # simulate a crashed attempt a1 on a different instance key
    repo.record_episode(s.session_id, "user", "half done")
    other = generate(5)
    r = ingest(repo, ex, other, extract_assistant=False)
    assert r.scope_id.endswith(":a0")


def test_runner_end_to_end_writes_raw_rows_and_report(bench_ctx, repo, tmp_path):
    inst = generate(1)
    runner = Runner(bench_ctx, out_root=tmp_path)
    cfg = RunConfig(name="t", methods=["full_history", "truncation", "M-I", "M-II", "M-IV"], budgets_b=[150, 600],
                    budgets_r=[200], extract_assistant=False)
    exp_id, out = runner.run([inst], cfg)
    rows = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()]
    nq = len(inst.questions)
    assert len(rows) == nq * (1 + 4 * 2)  # full_history once (ignores B), others per B
    assert all(r["context_tokens"] <= r["budget_r"] for r in rows)
    assert all(r["stored_tokens"] <= r["budget_b"] for r in rows if r["budget_b"] is not None)
    full = [r for r in rows if r["method"] == "full_history"]
    assert all(r["retention_matched"] == r["retention_total"] for r in full)  # verbatim history keeps everything
    assert all(r["evidence_retained"] in (None, 1.0) for r in full)
    exp = repo.get_experiment(exp_id)
    assert exp["config"]["prompts"]["extraction"].startswith("extraction@v2#") and exp["config"]["git"]["commit"]
    report = write_report(out)
    assert "acc_det" in report.read_text() and (out / "summary_by_qtype.csv").exists()


def test_score_rules():
    from memcomp.bench.schema import BenchQuestion

    q = BenchQuestion(question_id="x", qtype="current_value", question="?", answer="0.1", keys=[["0.1"]],
                      stale=["0.5"])
    assert score(q, "We use 0.1 now.")["correct_det"] is True
    s = score(q, "Dropout is 0.5.")
    assert s["correct_det"] is False and s["stale"] is True
    qa = BenchQuestion(question_id="y", qtype="abstention", question="?", answer="n/a", abstention=True)
    assert score(qa, "That was not mentioned.")["correct_det"] is True
    assert score(qa, "It was 3.")["correct_det"] is False


def test_m4_ablation_variants_change_behaviour(repo, tok, fake_llm, fake_embedder):
    from memcomp.methods import get_method
    from memcomp.methods.m4 import ABLATIONS
    from tests.test_m4_method import SESSIONS, classify  # noqa: F401
    from tests.test_m4_method import scope as _scope  # noqa: F401
    from memcomp.extraction import ExtractionOutcome, LocatedQuote, PreparedMemory
    from memcomp.schemas import EvidenceMatch, MemoryType, Origin, Validity

    for items in SESSIONS:  # same corpus as the M-IV method tests
        s = repo.create_session("abl")
        ep = repo.record_episode(s.session_id, "user", " ".join(c for _, c, _, _ in items))
        repo.save_extraction(ExtractionOutcome(ep.episode_id, [
            PreparedMemory(type=MemoryType(t), content=c, origin=Origin.SOURCE_STATED, confidence=0.9,
                           asserted_validity=Validity(v), relations=list(r),
                           evidence=LocatedQuote(c, ep.content.find(c), ep.content.find(c) + len(c),
                                                 EvidenceMatch.EXACT)) for t, c, v, r in items],
            [], "x", "fake", []))
    fake_llm.extract = classify
    ctx = MethodContext(repo=repo, tok=tok, settings=get_settings(), llm=fake_llm, embedder=fake_embedder,
                        graph=NetworkXGraphStore())
    base = dict(pair_min_cos=0.3, same_min_cos=0.3)

    def build(**kw):
        m = get_method("M-IV", ctx, **base, **kw)
        return m, m.build("abl", 2000)

    calls = len(fake_llm.calls)
    _, v = build(**ABLATIONS["no_relations"])
    assert len(fake_llm.calls) == calls  # no relation LLM calls at all
    assert not any(x.validity == "superseded" for x in repo.snapshot(v.version_id).members)
    _, v = build(**ABLATIONS["no_consolidation"])
    assert not any(x.memory.created_by == "consolidation" for x in repo.snapshot(v.version_id).members)
    m, v = build(**ABLATIONS["no_graph_expansion"])
    c = m.retrieve(v.version_id, "Dropout is 0.5", 400)
    assert c.unit_keys[0].startswith("m:")  # plain ranking, no bundle expansion
    full_m, full_v = build()
    assert full_m.retrieve(full_v.version_id, "Dropout is 0.5", 15).tokens <= 15


def test_runner_labels_variants_and_resumes(bench_ctx, repo, tmp_path):
    inst = generate(2)
    runner = Runner(bench_ctx, out_root=tmp_path)
    cfg = RunConfig(name="r", methods=["M-I", "M-IV@no_bundles"], budgets_b=[300], budgets_r=[200, 400],
                    extract_assistant=False)
    exp_id, out = runner.run([inst], cfg)
    lines = (out / "results.jsonl").read_text().splitlines()
    nq = len(inst.questions)
    assert len(lines) == nq * 2 * 2 and {json.loads(l)["method"] for l in lines} == {"M-I", "M-IV@no_bundles"}
    # Simulate a crash: keep only the first combination complete plus half of the next one
    (out / "results.jsonl").write_text("\n".join(lines[: nq + nq // 2]) + "\n")
    Runner(bench_ctx, out_root=tmp_path).run([inst], cfg, resume_dir=out)
    rows = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()]
    combos = {}
    for r in rows:
        combos.setdefault((r["method"], r["budget_r"]), []).append(r["question_id"])
    assert all(len(set(v)) == nq for v in combos.values())  # every combination complete
    assert len(combos[("M-I", 200)]) == nq  # the complete one was not re-run
    with pytest.raises(ValueError):
        runner.method_for("M-II@no_bundles", cfg)


def test_runner_stops_on_systemic_build_failures(bench_ctx, tmp_path, monkeypatch):
    from memcomp.bench.runner import SystemicFailureError
    from memcomp.methods.claims import VectorOnly

    def boom(self, scope_id, budget_b):
        raise RuntimeError("embedding worker is not running")

    monkeypatch.setattr(VectorOnly, "plan", boom)
    runner = Runner(bench_ctx, out_root=tmp_path / "res")
    cfg = RunConfig(name="f", methods=["truncation", "M-I"], budgets_b=[100, 200, 300], budgets_r=[200],
                    extract_assistant=False)
    with pytest.raises(SystemicFailureError):
        runner.run([generate(6)], cfg)
    out = next((tmp_path / "res").iterdir())
    kinds = [json.loads(l)["kind"] for l in (out / "builds.jsonl").read_text().splitlines()]
    assert kinds.count("build_failed") == 3 and kinds.count("build") == 3  # truncation done, then stop
