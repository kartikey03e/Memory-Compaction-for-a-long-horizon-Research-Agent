"""P4: hybrid retrieval, persisted FAISS, graph-store expansion, cross-store consistency, safe activation."""
import json

import numpy as np
import pytest

from memcomp.config import get_settings
from memcomp.graph import NetworkXGraphStore, graph_fingerprint
from memcomp.methods import MethodContext, get_method
from memcomp.retrieval import BM25, fuse, rrf, tokenize
from memcomp.vector_index import FaissIndexStore
from memcomp.versions import ActivationRefusedError, VersionManager
from tests.test_m4_method import SESSIONS, classify  # noqa: F401  (scope fixture reuse below)
from tests.test_m4_method import scope as m4_scope  # noqa: F401


class FlatEmbedder:
    """Dense retrieval that cannot discriminate (all vectors equal): isolates the sparse signal."""

    name, revision, dim = "flat", "test", 8

    def embed(self, texts):
        v = np.ones((len(texts), self.dim), dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture
def ctx(repo, tok, fake_llm, fake_embedder):
    fake_llm.extract = classify
    return MethodContext(repo=repo, tok=tok, settings=get_settings(), llm=fake_llm, embedder=fake_embedder,
                         graph=NetworkXGraphStore())


# ---------------------------------------------------------------- retrieval primitives
def test_tokenizer_keeps_exact_values():
    assert tokenize("ResNet-18 reached 0.912 on CIFAR-10 (lr=3e-4).") == [
        "resnet-18", "reached", "0.912", "on", "cifar-10", "lr", "3e-4"]


def test_bm25_and_rrf_deterministic():
    bm = BM25({"a": "accuracy is 0.912", "b": "accuracy is 0.915", "c": "dropout is 0.1"})
    assert bm.search("0.912")[0][0] == "a" and [k for k, _ in bm.search("0.912")] == ["a"]
    fused = rrf([[("a", 1), ("b", 0.5)], [("b", 3), ("c", 1)]])
    assert [k for k, _ in fused] == ["b", "a", "c"]
    assert [k for k, _ in fuse([("x", .9)], [], "dense", universe=["x", "y"])] == ["x", "y"]
    with pytest.raises(ValueError):
        fuse([], [], "nope")


def test_hybrid_rescues_exact_value_queries(repo, tok, fake_llm, m4_scope, monkeypatch):
    """Dense retrieval with a non-discriminating embedder is query-blind; hybrid ranks the exact value first."""
    tops = {}
    for mode in ("dense", "hybrid"):
        monkeypatch.setenv("RETRIEVAL_MODE", mode)
        get_settings.cache_clear()
        c = MethodContext(repo=repo, tok=tok, settings=get_settings(), llm=fake_llm, embedder=FlatEmbedder())
        m = get_method("M-II", c)
        v = m.build(m4_scope, 2000)
        tops[mode] = {q: m.retrieve(v.version_id, q, 60).unit_keys for q in ("93.1", "AdamW")}
    assert tops["dense"]["93.1"] == tops["dense"]["AdamW"]  # dense ranking ignores the query here
    hybrid_top = m.retrieve(v.version_id, "93.1", 60).text.split("\n")[0]
    assert "93.1" in hybrid_top


def test_version_config_independent_of_retrieval_settings(ctx, m4_scope, monkeypatch):
    a = get_method("M-II", ctx).build(m4_scope, 500)
    monkeypatch.setenv("RETRIEVAL_MODE", "dense")
    get_settings.cache_clear()
    ctx.settings = get_settings()
    b = get_method("M-II", ctx).build(m4_scope, 500)
    assert a.config_hash == b.config_hash and "retrieval_mode" not in a.config


# ---------------------------------------------------------------- FAISS persistence
def test_faiss_persisted_and_reused_across_processes(repo, tok, fake_embedder, m4_scope, tmp_path):
    d = tmp_path / "faiss"
    c1 = MethodContext(repo=repo, tok=tok, embedder=fake_embedder, vectors=FaissIndexStore(fake_embedder, d))
    m = get_method("M-II", c1)
    v = m.build(m4_scope, 2000)
    assert (d / f"{v.version_id}.faiss").exists()
    a = m.retrieve(v.version_id, "dropout", 100)

    vs2 = FaissIndexStore(fake_embedder, d)  # "new process": empty memory, same disk
    m2 = get_method("M-II", MethodContext(repo=repo, tok=tok, embedder=fake_embedder, vectors=vs2))
    assert m2.retrieve(v.version_id, "dropout", 100).text == a.text
    assert (vs2.loads, vs2.builds) == (1, 0)

    meta = d / f"{v.version_id}.meta.json"  # stale/tampered fingerprint -> rebuilt, never trusted
    j = json.loads(meta.read_text())
    j["fingerprint"] = "0" * 64
    meta.write_text(json.dumps(j))
    vs3 = FaissIndexStore(fake_embedder, d)
    get_method("M-II", MethodContext(repo=repo, tok=tok, embedder=fake_embedder, vectors=vs3)).retrieve(
        v.version_id, "dropout", 100)
    assert (vs3.loads, vs3.builds) == (0, 1)
    (d / f"{v.version_id}.faiss").write_bytes(b"garbage")  # corrupt file -> rebuilt
    vs4 = FaissIndexStore(fake_embedder, d)
    get_method("M-II", MethodContext(repo=repo, tok=tok, embedder=fake_embedder, vectors=vs4)).retrieve(
        v.version_id, "dropout", 100)
    assert vs4.builds == 1


# ---------------------------------------------------------------- graph store
def test_networkx_neighbors_both_directions(ctx, m4_scope, repo):
    m = get_method("M-IV", ctx, pair_min_cos=0.3, same_min_cos=0.3)
    v = m.build(m4_scope, 2000)
    snap = repo.snapshot(v.version_id)
    sup = [l for l in snap.links if l.rel.value == "SUPERSEDES"][0]
    edges = ctx.graph.neighbors(v.version_id, [sup.dst_id], ["SUPERSEDES"])
    assert (sup.src_id, sup.dst_id, "SUPERSEDES") in edges  # incoming edge found from the old node
    assert ctx.graph.fingerprint(v.version_id) == graph_fingerprint(repo.render_snapshot(v.version_id, m.render))


def test_m4_retrieval_reprojects_missing_graph(ctx, m4_scope):
    m = get_method("M-IV", ctx, pair_min_cos=0.3, same_min_cos=0.3)
    v = m.build(m4_scope, 2000)
    a = m.retrieve(v.version_id, "Dropout is 0.5", 400)
    ctx.graph.drop(v.version_id)
    b = get_method("M-IV", ctx, pair_min_cos=0.3, same_min_cos=0.3).retrieve(v.version_id, "Dropout is 0.5", 400)
    assert a.text == b.text and ctx.graph.has(v.version_id)
    assert "Dropout is 0.5." in b.text and "Dropout is now 0.1." in b.text


# ---------------------------------------------------------------- consistency + activation
def test_check_detects_missing_and_tampered_stores_and_repairs(ctx, m4_scope):
    vm = VersionManager(ctx)
    v = vm.method("M-IV").build(m4_scope, 2000)
    assert vm.check(v.version_id).ok
    ctx.vectors.drop(v.version_id)
    g = ctx.graph.graph(v.version_id)
    g.remove_edges_from(list(g.edges(keys=True)))  # tamper: fingerprint attribute still claims ok
    rep = vm.check(v.version_id)
    assert {c.store: c.status for c in rep.checks} == {"faiss": "missing", "networkx": "stale"}
    fixed = vm.repair(v.version_id)
    assert fixed.ok and set(fixed.repaired) == {"faiss", "networkx"}


def test_activation_refused_when_store_cannot_be_verified(ctx, m4_scope, repo):
    class Broken:
        name = "broken"

        def has(self, vid):
            return False

        def project(self, snap):
            raise RuntimeError("store down")

        def verify(self, snap):
            raise RuntimeError("store down")

    vm = VersionManager(ctx)
    good = vm.method("M-II").build(m4_scope, 2000)
    vm.activate(good.version_id)
    ctx.projectors = (Broken(),)
    vm2 = VersionManager(ctx)
    other = get_method("M-I", MethodContext(repo=repo, tok=ctx.tok, embedder=ctx.embedder)).build(m4_scope, 2000)
    with pytest.raises(ActivationRefusedError) as e:
        vm2.activate(other.version_id)
    assert "broken=" in str(e.value)
    assert repo.active_version(m4_scope).version_id == good.version_id  # pointer untouched


def test_rollback_reverifies_previous_version(ctx, m4_scope, repo):
    vm = VersionManager(ctx)
    v1 = vm.method("M-IV").build(m4_scope, 2000)
    vm.activate(v1.version_id)
    v2 = vm.method("M-II").build(m4_scope, 300)
    vm.activate(v2.version_id)
    ctx.vectors.drop(v1.version_id)
    ctx.graph.drop(v1.version_id)  # derived stores of the previous version lost
    back = vm.rollback(m4_scope)
    assert back.version_id == v1.version_id and vm.check(v1.version_id).ok
    assert [r["action"] for r in repo.activation_log(m4_scope)][-1] == "rollback"


def test_agent_activates_through_version_manager(repo, tok, fake_llm, fake_embedder):
    from memcomp.agent import ResearchAgent
    from tests.test_agent import scripted_extract

    fake_llm.extract = scripted_extract
    g = NetworkXGraphStore()
    agent = ResearchAgent(repo, fake_llm, tok, memory_method="M-II", embedder=fake_embedder, projectors=[g])
    s = agent.start_session("p")
    agent.ask(s.session_id, "Our validation accuracy is 0.912.")
    v = agent.end_session(s.session_id)
    assert agent.mctx.graph is g and g.has(v.version_id)
    assert agent.versions.check(v.version_id).ok
