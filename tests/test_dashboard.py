"""Dashboard service layer and pages (FakeLLM, fake embedder, temp SQLite; no Ollama, no MySQL).

The service layer must only reuse the existing backend; these tests check that what it shows
matches what the backend stored, that it reports unavailable services instead of failing, and
that every page renders.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

from memcomp.config import get_settings
from memcomp.dashboard import compaction as K
from memcomp.dashboard import graphview as G
from memcomp.dashboard import queries as Q
from memcomp.dashboard import results as R
from memcomp.dashboard.runtime import Runtime, ServiceStatus, build_runtime, scrub
from tests.test_methods import CORPUS, mctx, scope, summarizer_answer  # noqa: F401  (fixtures)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def versions(mctx):  # noqa: F811
    from memcomp.versions import VersionManager

    return VersionManager(mctx)


# --------------------------------------------------------------------------- queries
def test_scope_listing_and_overview_match_the_store(repo, scope, versions):  # noqa: F811
    res = K.run_compaction(versions, repo, scope, "M-II", 120, activate=True)
    df = Q.list_scopes(repo)
    row = df[df.scope_id == scope].iloc[0]
    assert row.episodes == 10 and row.memories == sum(len(x[2]) for x in CORPUS)
    assert row.active_version == res.version_id
    ov = Q.scope_overview(repo, scope)
    assert ov.extracted == row.memories and ov.consolidated == 0
    assert ov.by_type["Fact"] == 5 and ov.by_type["Decision"] == 2 and set(ov.by_type) == set(Q.MEMORY_TYPES)
    assert ov.active.version_id == res.version_id and len(ov.activations) == 1
    v = ov.versions.iloc[0]
    assert v.stored_tokens <= 120 and v.utilization == pytest.approx(v.stored_tokens / 120)


def test_memory_frame_reports_version_membership_and_provenance(repo, scope, versions):  # noqa: F811
    res = K.run_compaction(versions, repo, scope, "M-II", 60, activate=False)
    members = {m.memory_id: m for m in repo.list_members(res.version_id)}
    df = Q.memory_frame(repo, scope, res.version_id)
    assert len(df) == len(repo.list_memories(scope_id=scope))
    kept = df[df.in_version]
    assert set(kept.memory_id) == set(members)
    for _, r in kept.iterrows():
        assert r.validity == members[r.memory_id].validity.value and r.importance == members[r.memory_id].importance
    assert df.source_episode.notna().all() and df.timestamp.notna().all()
    d = Q.memory_detail(repo, kept.iloc[0].memory_id)
    assert d.evidence and d.evidence[0]["episode"].episode_id == kept.iloc[0].source_episode
    assert res.version_id in set(d.memberships.version_id)


# --------------------------------------------------------------------------- compaction
def test_run_compaction_uses_the_existing_build_and_records_decisions(repo, scope, versions):  # noqa: F811
    res = K.run_compaction(versions, repo, scope, "M-II", 80, activate=True)
    assert res.status == "ready" and res.activated and res.stored_tokens <= 80
    assert repo.active_version(scope).version_id == res.version_id
    v = repo.get_version(res.version_id)
    assert v.strategy == "M-II" and v.config["strategy"] == "M-II"  # the method's own build wrote it
    dec = K.decisions_frame(repo, res.version_id)
    assert {"keep", "drop"} <= set(dec.action) and dec[dec.action == "keep"].content.notna().all()
    assert len(dec[dec.action == "keep"]) == len(repo.list_members(res.version_id))


def test_compare_versions_and_provenance(repo, scope, versions):  # noqa: F811
    a = K.run_compaction(versions, repo, scope, "M-II", 60, activate=True)
    b = K.run_compaction(versions, repo, scope, "M-II", 400, activate=True)
    assert repo.get_version(b.version_id).parent_version_id == a.version_id
    diff = K.compare_versions(repo, a.version_id, b.version_id)
    ma = {m.memory_id for m in repo.list_members(a.version_id)}
    mb = {m.memory_id for m in repo.list_members(b.version_id)}
    assert set(diff.added.memory_id) == mb - ma and set(diff.removed.memory_id) == ma - mb
    assert diff.kept == len(ma & mb)
    pf = K.provenance_frame(repo, b.version_id)
    assert set(pf.memory_id) == mb and (pf.evidence >= 1).all()


def test_failed_activation_is_reported_not_raised(repo, scope, versions, monkeypatch):  # noqa: F811
    def refuse(*a, **k):
        raise RuntimeError("store not verified")

    monkeypatch.setattr(versions, "activate", refuse)
    res = K.run_compaction(versions, repo, scope, "M-II", 80, activate=True)
    assert not res.activated and "store not verified" in res.activation_error
    assert repo.active_version(scope) is None


# --------------------------------------------------------------------------- graph
def test_graph_prefers_the_projection_and_falls_back_to_the_snapshot(repo, scope, mctx):  # noqa: F811
    from memcomp.graph import NetworkXGraphStore
    from memcomp.methods import get_method

    store = NetworkXGraphStore()
    mctx.graph = store
    v = get_method("M-IV2", mctx, relations=True).build(scope, 400)
    snap = repo.snapshot(v.version_id)
    gd = G.load_graph(repo, store, v.version_id)
    assert gd.source == "networkx"
    assert {n["memory_id"] for n in gd.nodes} == {m.memory.memory_id for m in snap.members}
    assert {(e["src"], e["dst"], e["rel"]) for e in gd.edges} == {(l.src_id, l.dst_id, l.rel.value) for l in snap.links}
    other = G.load_graph(repo, NetworkXGraphStore(), v.version_id)  # a store without this projection
    assert other.source == "mysql" and other.note
    assert {(e["src"], e["dst"], e["rel"]) for e in other.edges} == {(e["src"], e["dst"], e["rel"]) for e in gd.edges}
    if gd.edges:
        e = gd.edges[0]
        assert any(x["other_id"] == e["dst"] for x in G.neighbourhood(gd, e["src"]))
    assert set(G.layout(gd)) == {n["memory_id"] for n in gd.nodes}


# --------------------------------------------------------------------------- research agent
def test_chat_explains_retrieved_memories_with_validity_and_evidence(repo, tok, fake_llm, fake_embedder, scope):  # noqa: F811
    from memcomp.agent import ResearchAgent
    from memcomp.dashboard import chat

    agent = ResearchAgent(repo, fake_llm, tok, embedder=fake_embedder)
    v = K.run_compaction(agent.versions, repo, scope, "M-II", 400, activate=True)
    sess = agent.start_session(scope)
    t = chat.ask(agent, repo, sess.session_id, "What dropout do we use?")
    assert t.answer == "OK (fake answer)" and t.version_id == v.version_id
    assert t.units and all(u["kind"] == "memory" for u in t.units)
    members = {m.memory_id: m.validity.value for m in repo.list_members(v.version_id)}
    for u in t.units:
        assert u["validity"] == members[u["ref"]] and u["evidence"] and u["evidence"][0]["when"] is not None
    assert sum(t.validity_counts.values()) == len(t.units)
    assert repo.get_episode(t.user_episode_id).content == "What dropout do we use?"


# --------------------------------------------------------------------------- results
def _fake_results(root: Path) -> None:
    d = root / "exp_test"
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"run": {"name": "unit", "methods": ["M-II", "uncompacted"], "budgets_b": [100],
                                                       "budgets_r": [400]}, "instances": ["a"]}))
    pd.DataFrame([
        {"dataset": "x", "method": "M-II", "budget_b": 100, "budget_r": 400, "acc_det": 0.5, "stale_rate": 0.0,
         "retention": 0.6, "ev_recall_ctx": 0.7, "ev_retained": 0.7, "stored_tok": 90, "n": 10},
        {"dataset": "x", "method": "uncompacted", "budget_b": -1, "budget_r": 400, "acc_det": 0.4, "stale_rate": 0.1,
         "retention": 1.0, "ev_recall_ctx": 0.5, "ev_retained": 1.0, "stored_tok": 300, "n": 10},
    ]).to_csv(d / "summary.csv", index=False)
    (d / "builds.jsonl").write_text("\n".join(json.dumps(x) for x in [
        {"kind": "ingest"}, {"kind": "build", "method": "M-II", "budget_b": 100, "build_seconds": 2.0},
        {"kind": "build", "method": "M-II", "budget_b": 100, "build_seconds": 4.0},
        {"kind": "build", "method": "uncompacted", "budget_b": None, "build_seconds": 1.0}]))
    (d / "results.jsonl").write_text("\n".join(json.dumps({"method": "M-II", "budget_b": 100, "budget_r": 400,
                                                          "answer_seconds": s}) for s in (1.0, 3.0)))
    (root / "p9_manifest.json").write_text(json.dumps({"E1": "exp_test"}))


def test_results_not_yet_evaluated_and_derived_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "RESULTS_DIR", tmp_path / "results")
    assert R.list_experiments() == []  # -> "Not yet evaluated" in the UI
    _fake_results(tmp_path / "results")
    [e] = R.list_experiments()
    assert e.role == "P9 E1" and e.methods == ["M-II", "uncompacted"]
    s = R.summary(e).set_index("method")
    assert s.loc["M-II", "compression"] == pytest.approx(90 / 300)
    assert s.loc["M-II", "build_seconds"] == pytest.approx(3.0)
    assert s.loc["M-II", "answer_seconds"] == pytest.approx(2.0)
    assert s.loc["uncompacted", "build_seconds"] == pytest.approx(1.0)


def test_results_read_the_committed_analyses():
    an = R.analyses()
    if not an:
        pytest.skip("docs/p*_results not present")
    assert all(len(a.frame) for a in an) and an[0].path.stem == "h1_family"


# --------------------------------------------------------------------------- runtime
def test_runtime_reports_unavailable_services_without_leaking_secrets(monkeypatch):
    monkeypatch.setenv("DB_BACKEND", "mysql")
    monkeypatch.setenv("MYSQL_PORT", "1")
    monkeypatch.setenv("MYSQL_PASSWORD", "hunter2-secret")
    monkeypatch.setenv("GRAPH_BACKEND", "auto")
    monkeypatch.setenv("NEO4J_URI", "bolt://127.0.0.1:1")
    monkeypatch.setenv("NEO4J_PASSWORD", "neo-secret")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")
    get_settings.cache_clear()
    rt = build_runtime(with_embedder=False)
    st = {s.name: s for s in rt.statuses}
    assert st["database"].state == "down" and rt.repo is None and rt.agent is None
    assert st["llm"].state == "down"
    assert st["neo4j"].state == "fallback" and rt.graph.name == "networkx"
    assert st["faiss"].state == "off"
    text = json.dumps([s.__dict__ for s in rt.statuses], default=str)
    assert "hunter2-secret" not in text and "neo-secret" not in text
    assert scrub("login failed for hunter2-secret") == "login failed for ***"


# --------------------------------------------------------------------------- pages
@pytest.fixture
def page_runtime(repo, tok, fake_llm, fake_embedder, scope, mctx):  # noqa: F811
    from memcomp.agent import ResearchAgent
    from memcomp.graph import NetworkXGraphStore
    from memcomp.vector_index import FaissIndexStore

    graph = NetworkXGraphStore()
    vectors = FaissIndexStore(fake_embedder)
    agent = ResearchAgent(repo, fake_llm, tok, projectors=[graph], embedder=fake_embedder, vectors=vectors)
    K.run_compaction(agent.versions, repo, scope, "M-II", 200, activate=True)
    statuses = [ServiceStatus("database", "ok", "sqlite"), ServiceStatus("tokenizer", "ok", "qwen"),
                ServiceStatus("llm", "ok", "fake"), ServiceStatus("neo4j", "fallback", "networkx"),
                ServiceStatus("faiss", "ok", "fake")]
    rt = Runtime(get_settings(), statuses, repo.db, repo, tok, fake_llm, graph, fake_embedder, vectors, agent, agent.versions)
    import streamlit as st

    st.cache_data.clear()  # page caches are keyed by scope; each test has a fresh database
    mod = types.ModuleType("__memcomp_dashboard_test_rt__")
    mod.rt = rt
    sys.modules[mod.__name__] = mod
    yield rt
    sys.modules.pop(mod.__name__, None)
    st.cache_data.clear()


PAGE_SCRIPT = """
import sys
sys.path.insert(0, {dash!r})
import streamlit as st
import common
common.get_runtime = lambda: sys.modules["__memcomp_dashboard_test_rt__"].rt
st.markdown(common.CSS, unsafe_allow_html=True)
rt = common.runtime()
common.sidebar(rt)
from views import {page}
{page}.render()
"""


@pytest.mark.parametrize("page", ["overview", "agent", "explorer", "graph", "compaction", "evaluation"])
def test_every_page_renders(page_runtime, page):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string(PAGE_SCRIPT.format(dash=str(ROOT / "dashboard"), page=page), default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["scope"] == "proj"


def test_pages_show_an_error_state_when_the_store_is_down(page_runtime):
    from streamlit.testing.v1 import AppTest

    page_runtime.repo = None
    page_runtime.statuses[0] = ServiceStatus("database", "down", "mysql", "Access denied for user 'memcomp'")
    for page in ["overview", "explorer", "graph", "compaction", "agent"]:
        at = AppTest.from_string(PAGE_SCRIPT.format(dash=str(ROOT / "dashboard"), page=page), default_timeout=60)
        at.run()
        assert not at.exception, (page, [e.value for e in at.exception])
        assert any("not available" in e.value for e in at.error), page


def test_hosted_demo_renders_every_page_without_services_or_heavy_packages():
    """Runs in a fresh process: demo mode sets process-wide environment variables."""
    import subprocess

    script = f"""
import sys
from streamlit.testing.v1 import AppTest
at = AppTest.from_file({str(ROOT / "dashboard" / "demo.py")!r}, default_timeout=120).run()
assert not at.exception, [e.value for e in at.exception]
import common as C
rt = C.runtime()
assert rt.db.backend == "sqlite" and "memcomp_demo_" in str(rt.db.engine.url)
assert rt.agent is None and rt.embedder is None and rt.status("llm").state == "off"
page = "import sys; import common as C; C.sidebar(C.runtime()); from views import {{0}} as p; p.render()"
for name in ["overview", "agent", "explorer", "graph", "compaction", "evaluation"]:
    at = AppTest.from_string(page.format(name), default_timeout=120).run()
    assert not at.exception, (name, [e.value for e in at.exception])
    assert not at.error, (name, [e.value for e in at.error])
    assert not any("Run compaction" in b.label for b in at.button), name
    if name == "graph":
        assert int(next(m.value for m in at.metric if m.label == "Edges")) > 0
assert not {{"torch", "sentence_transformers", "neo4j", "pymysql"}} & set(sys.modules)
"""
    before = (ROOT / "demo" / "memcomp_demo.db").read_bytes()
    r = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    assert (ROOT / "demo" / "memcomp_demo.db").read_bytes() == before
