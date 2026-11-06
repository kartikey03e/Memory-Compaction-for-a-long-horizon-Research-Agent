"""Live Neo4j 5 tests (opt-in: MEMCOMP_LIVE_NEO4J=1 with NEO4J_* in the environment).

Projections are derived data: each test removes the projections it created.
"""
import os
from dataclasses import replace

import pytest

from memcomp.config import Settings, get_settings
from memcomp.graph import Neo4jGraphStore, NetworkXGraphStore, ProjectionMismatchError, graph_fingerprint
from memcomp.methods import MethodContext, get_method
from memcomp.schemas import LinkOrigin, LinkRecord, RelationType
from memcomp.versions import VersionManager
from tests.conftest import REAL_ENV
from tests.test_m4_method import classify
from tests.test_m4_method import scope as m4_scope  # noqa: F401

pytestmark = [pytest.mark.neo4j,
              pytest.mark.skipif(os.environ.get("MEMCOMP_LIVE_NEO4J") != "1", reason="set MEMCOMP_LIVE_NEO4J=1")]


@pytest.fixture
def neo():
    s = Settings(**{k.lower(): v for k, v in REAL_ENV.items() if k.startswith("NEO4J_")})
    store = Neo4jGraphStore(s.neo4j_uri, s.neo4j_user, s.neo4j_password.get_secret_value())
    created: list[str] = []
    store._created = created
    yield store
    for vid in created:
        store.drop(vid)
    store.close()


@pytest.fixture
def ctx(repo, tok, fake_llm, fake_embedder, neo):
    fake_llm.extract = classify
    return MethodContext(repo=repo, tok=tok, settings=get_settings(), llm=fake_llm, embedder=fake_embedder, graph=neo)


def build_m4(ctx, scope, B=2000):
    v = get_method("M-IV", ctx, pair_min_cos=0.3, same_min_cos=0.3).build(scope, B)
    ctx.graph._created.append(v.version_id)
    return v


def test_neo4j_projection_matches_networkx(ctx, m4_scope, repo):
    v = build_m4(ctx, m4_scope)
    m = get_method("M-IV", ctx, pair_min_cos=0.3, same_min_cos=0.3)
    snap = repo.render_snapshot(v.version_id, m.render)
    nx_store = NetworkXGraphStore()
    nx_store.project(snap)
    ids = [x.memory.memory_id for x in snap.members]
    rels = ["SUPERSEDES", "CONTRADICTS", "DEPENDS_ON", "SUPPORTS"]
    assert ctx.graph.neighbors(v.version_id, ids, rels) == nx_store.neighbors(v.version_id, ids, rels)
    assert ctx.graph.fingerprint(v.version_id) == graph_fingerprint(snap)
    assert len(ctx.graph.neighbors(v.version_id, ids, rels)) >= 2  # supersession + contradiction present


def test_failed_projection_is_atomic(ctx, m4_scope, repo):
    v = build_m4(ctx, m4_scope)
    m = get_method("M-IV", ctx, pair_min_cos=0.3, same_min_cos=0.3)
    snap = repo.render_snapshot(v.version_id, m.render)
    before = ctx.graph.fingerprint(v.version_id)
    bad_link = LinkRecord(src_id=snap.members[0].memory.memory_id, dst_id="m_doesnotexist", rel=RelationType.SUPPORTS,
                          version_id=v.version_id, origin=LinkOrigin.DETERMINISTIC, confidence=1.0)
    with pytest.raises(ProjectionMismatchError):
        ctx.graph.project(replace(snap, links=snap.links + (bad_link,)))
    assert ctx.graph.fingerprint(v.version_id) == before  # previous projection untouched (tx rolled back)
    ctx.graph.verify(snap)


def test_tampering_detected_and_repaired(ctx, m4_scope):
    v = build_m4(ctx, m4_scope)
    vm = VersionManager(ctx)
    assert vm.check(v.version_id).ok
    with ctx.graph.driver.session() as s:  # delete one relationship behind the system's back
        s.run("MATCH (:Memory {version_id:$v})-[r:LINK]->() WITH r LIMIT 1 DELETE r", v=v.version_id).consume()
    rep = vm.check(v.version_id)
    assert {c.store: c.status for c in rep.checks}["neo4j"] == "stale"
    assert vm.repair(v.version_id).ok


def test_m4_retrieval_through_neo4j(ctx, m4_scope, tok):
    v = build_m4(ctx, m4_scope)
    m = get_method("M-IV", ctx, pair_min_cos=0.3, same_min_cos=0.3)
    c = m.retrieve(v.version_id, "Dropout is 0.5", 400)
    assert c.tokens == tok.count(c.text) <= 400
    assert "Dropout is 0.5." in c.text and "Dropout is now 0.1." in c.text  # bundle via Neo4j neighbors
