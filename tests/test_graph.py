import pytest

from memcomp.config import get_settings
from memcomp.graph import NetworkXGraphStore, ProjectionMismatchError, connect_graph
from memcomp.schemas import NewMember, RelationType, Validity
from tests.test_repository import save


def build(repo):
    s = repo.create_session("p")
    ep = repo.record_episode(s.session_id, "user", "A holds. B holds. C holds.")
    ids = save(repo, ep, [("Evidence", "A holds", "A holds", [(RelationType.SUPPORTS, 1)]),
                          ("Hypothesis", "B holds", "B holds", [(RelationType.CONTRADICTS, 2)]),
                          ("Fact", "C holds", "C holds", [])])
    v = repo.create_version(scope_id="p", strategy="t", config={}, config_hash="h", storage_budget_b=None)
    repo.add_members(v.version_id, [NewMember(memory_id=i, validity=Validity.CURRENT) for i in ids])
    return v, ids


def test_networkx_projection_matches_relational(repo, tmp_path):
    g = NetworkXGraphStore(export_dir=tmp_path / "graphs")
    v, ids = build(repo)
    repo.finalize_version(v.version_id, [g])
    G = g.graph(v.version_id)
    assert set(G.nodes) == set(ids)
    assert {(a, b, k) for a, b, k in G.edges(keys=True)} == {(ids[0], ids[1], "SUPPORTS"), (ids[1], ids[2], "CONTRADICTS")}
    assert G.nodes[ids[1]]["type"] == "Hypothesis"
    assert (tmp_path / "graphs" / f"{v.version_id}.graphml").exists()


def test_projection_is_rebuildable_and_tamper_detected(repo):
    g = NetworkXGraphStore()
    v, ids = build(repo)
    repo.finalize_version(v.version_id, [g])
    snap = repo.snapshot(v.version_id)
    g.graph(v.version_id).remove_node(ids[2])
    with pytest.raises(ProjectionMismatchError):
        g.verify(snap)
    g.project(snap)  # rebuild from authoritative store
    g.verify(snap)


def test_only_member_links_are_projected(repo):
    g = NetworkXGraphStore()
    s = repo.create_session("p")
    ep = repo.record_episode(s.session_id, "user", "X. Y.")
    ids = save(repo, ep, [("Fact", "X", "X", [(RelationType.RELATED, 1)]), ("Fact", "Y", "Y", [])])
    v = repo.create_version(scope_id="p", strategy="t", config={}, config_hash="h", storage_budget_b=None)
    repo.add_members(v.version_id, [NewMember(memory_id=ids[0], validity=Validity.CURRENT)])
    repo.finalize_version(v.version_id, [g])
    assert g.graph(v.version_id).number_of_edges() == 0


def test_auto_graph_falls_back_to_networkx(monkeypatch):
    monkeypatch.setenv("GRAPH_BACKEND", "auto")
    monkeypatch.setenv("NEO4J_URI", "bolt://127.0.0.1:1")
    monkeypatch.setenv("NEO4J_PASSWORD", "x")
    get_settings.cache_clear()
    assert connect_graph().name == "networkx"


def test_neo4j_only_mode_raises(monkeypatch):
    monkeypatch.setenv("GRAPH_BACKEND", "neo4j")
    monkeypatch.setenv("NEO4J_URI", "bolt://127.0.0.1:1")
    monkeypatch.setenv("NEO4J_PASSWORD", "x")
    get_settings.cache_clear()
    with pytest.raises(Exception):
        connect_graph()
