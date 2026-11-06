from datetime import datetime

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DatabaseError

from memcomp.extraction import ExtractionOutcome, LocatedQuote, PreparedMemory
from memcomp.repository import BudgetExceededError, VersionStateError
from memcomp.schemas import (EvidenceMatch, LinkOrigin, MemoryType, NewLink, NewMember, Origin,
                             RelationType, Validity, VersionStatus)


def save(repo, ep, items):
    """items: list of (type, content, quote, relations)"""
    pms = []
    for t, content, quote, rels in items:
        i = ep.content.find(quote)
        pms.append(PreparedMemory(type=MemoryType(t), content=content, origin=Origin.SOURCE_STATED, confidence=0.9,
                                  asserted_validity=Validity.CURRENT,
                                  evidence=LocatedQuote(quote, i, i + len(quote), EvidenceMatch.EXACT),
                                  relations=rels))
    return repo.save_extraction(ExtractionOutcome(ep.episode_id, pms, [], "extraction@v1#x", "fake", []))


def make_version(repo, scope, ids, budget=None, **kw):
    v = repo.create_version(scope_id=scope, strategy="test", config={"k": 1}, config_hash="h",
                            storage_budget_b=budget, **kw)
    repo.add_members(v.version_id, [NewMember(memory_id=i, validity=Validity.CURRENT) for i in ids])
    return v


def test_episodes_are_sequential_and_hashed(repo):
    s = repo.create_session("p")
    eps = [repo.record_episode(s.session_id, r, f"turn {i}") for i, r in enumerate(["user", "assistant", "user"])]
    assert [e.turn_idx for e in eps] == [0, 1, 2]
    assert all(len(e.content_hash) == 64 and e.token_count > 0 for e in eps)
    assert [e.episode_id for e in repo.list_episodes(session_id=s.session_id)] == [e.episode_id for e in eps]


def test_ended_session_rejects_new_episodes(repo):
    s = repo.create_session("p")
    repo.end_session(s.session_id)
    with pytest.raises(VersionStateError):
        repo.record_episode(s.session_id, "user", "late")


def test_sessions_are_independent(repo):
    a, b = repo.create_session("proj-A"), repo.create_session("proj-B")
    ea = repo.record_episode(a.session_id, "user", "A uses ResNet-50")
    eb = repo.record_episode(b.session_id, "user", "B uses ViT-B/16")
    save(repo, ea, [("Fact", "Project A uses ResNet-50.", "ResNet-50", [])])
    save(repo, eb, [("Fact", "Project B uses ViT-B/16.", "ViT-B/16", [])])
    assert ea.turn_idx == eb.turn_idx == 0
    assert [m.content for m in repo.list_memories(scope_id="proj-A")] == ["Project A uses ResNet-50."]
    assert [m.content for m in repo.list_memories(session_id=b.session_id)] == ["Project B uses ViT-B/16."]


def test_provenance_and_links_persist(repo):
    s = repo.create_session("p")
    ep = repo.record_episode(s.session_id, "user", "Accuracy was 0.91. So we keep dropout at 0.1.")
    ids = save(repo, ep, [("Evidence", "Accuracy was 0.91.", "Accuracy was 0.91", [(RelationType.SUPPORTS, 1)]),
                          ("Decision", "Keep dropout at 0.1.", "we keep dropout at 0.1", [])])
    m0, m1 = repo.get_memories(ids)
    ev = m0.evidence[0]
    assert ev.episode_id == ep.episode_id and ev.match == EvidenceMatch.EXACT
    assert ep.content[ev.span_start:ev.span_end] == "Accuracy was 0.91"
    assert m0.prompt_version == "extraction@v1#x" and m0.extraction_episode_id == ep.episode_id
    links = repo.list_links(ids)
    assert [(l.src_id, l.dst_id, l.rel, l.version_id) for l in links] == [(ids[0], ids[1], RelationType.SUPPORTS, None)]


def test_version_lifecycle_activation_and_rollback(repo):
    s = repo.create_session("p")
    ep = repo.record_episode(s.session_id, "user", "x=1. y=2.")
    ids = save(repo, ep, [("Fact", "x=1", "x=1", []), ("Fact", "y=2", "y=2", [])])

    v1 = make_version(repo, "p", ids[:1])
    with pytest.raises(VersionStateError):  # building versions cannot be activated
        repo.activate(v1.version_id)
    v1 = repo.finalize_version(v1.version_id)
    assert v1.status == VersionStatus.READY and v1.stored_tokens > 0
    assert v1.tokenizer_revision and v1.config_hash == "h"
    repo.activate(v1.version_id)

    v2 = make_version(repo, "p", ids, parent_version_id=v1.version_id)
    repo.add_version_links(v2.version_id, [NewLink(src_id=ids[1], dst_id=ids[0], rel=RelationType.DEPENDS_ON,
                                                   origin=LinkOrigin.DETERMINISTIC)])
    repo.finalize_version(v2.version_id)
    repo.activate(v2.version_id)
    assert repo.active_version("p").version_id == v2.version_id
    assert repo.get_version(v2.version_id).parent_version_id == v1.version_id

    assert repo.rollback("p").version_id == v1.version_id
    assert repo.active_version("p").version_id == v1.version_id
    assert [r["action"] for r in repo.activation_log("p")] == ["activate", "activate", "rollback"]
    # Version-scoped link only visible within v2
    assert len(repo.list_links(ids, v2.version_id)) == 1 and len(repo.list_links(ids, v1.version_id)) == 0


def test_sealed_versions_are_immutable(repo, db):
    s = repo.create_session("p")
    ep = repo.record_episode(s.session_id, "user", "a. b.")
    ids = save(repo, ep, [("Fact", "a", "a", []), ("Fact", "b", "b", [])])
    v = make_version(repo, "p", ids[:1])
    repo.finalize_version(v.version_id)
    with pytest.raises(VersionStateError):
        repo.add_members(v.version_id, [NewMember(memory_id=ids[1], validity=Validity.CURRENT)])
    for stmt in (f"INSERT INTO version_members VALUES ('{v.version_id}','{ids[1]}','current',0.5,1)",
                 f"UPDATE version_members SET validity='superseded' WHERE version_id='{v.version_id}'",
                 f"UPDATE memory_versions SET storage_budget_b=1 WHERE version_id='{v.version_id}'"):
        with pytest.raises(DatabaseError):
            with db.engine.begin() as c:
                c.execute(text(stmt))


def test_budget_exceeded_marks_failed_and_never_activates(repo):
    s = repo.create_session("p")
    ep = repo.record_episode(s.session_id, "user", "a long fact about the experiment configuration")
    ids = save(repo, ep, [("Fact", "a long fact about the experiment configuration", "a long fact", [])])
    v = make_version(repo, "p", ids, budget=5)
    with pytest.raises(BudgetExceededError):
        repo.finalize_version(v.version_id)
    v = repo.get_version(v.version_id)
    assert v.status == VersionStatus.FAILED and "B=5" in v.error and v.stored_tokens > 5
    with pytest.raises(VersionStateError):
        repo.activate(v.version_id)
    assert repo.active_version("p") is None


def test_failed_projection_never_activates(repo):
    class Broken:
        name = "broken"

        def project(self, snap):
            raise RuntimeError("graph store down")

        def verify(self, snap):
            pass

    s = repo.create_session("p")
    ep = repo.record_episode(s.session_id, "user", "z=3")
    ids = save(repo, ep, [("Fact", "z=3", "z=3", [])])
    v = make_version(repo, "p", ids)
    with pytest.raises(RuntimeError):
        repo.finalize_version(v.version_id, [Broken()])
    assert repo.get_version(v.version_id).status == VersionStatus.FAILED
    with pytest.raises(VersionStateError):
        repo.activate(v.version_id)


def test_cross_scope_membership_rejected(repo):
    s = repo.create_session("A")
    ep = repo.record_episode(s.session_id, "user", "q=1")
    ids = save(repo, ep, [("Fact", "q=1", "q=1", [])])
    v = repo.create_version(scope_id="B", strategy="t", config={}, config_hash="h", storage_budget_b=None)
    with pytest.raises(VersionStateError):
        repo.add_members(v.version_id, [NewMember(memory_id=ids[0], validity=Validity.CURRENT)])


def test_storage_tokens_match_canonical_text(repo, tok):
    s = repo.create_session("p")
    ep = repo.record_episode(s.session_id, "user", "lr 3e-4. batch 256.")
    ids = save(repo, ep, [("Fact", "lr is 3e-4", "lr 3e-4", [(RelationType.RELATED, 1)]),
                          ("Fact", "batch is 256", "batch 256", [])])
    v = repo.finalize_version(make_version(repo, "p", ids).version_id)
    snap = repo.snapshot(v.version_id)
    texts = repo.storage_text(snap)  # canonical renderer (keys "m:<id>")
    assert v.stored_tokens == sum(tok.count(t) for t in texts.values()) == sum(m.storage_tokens for m in snap.members)
    assert "RELATED->" in texts["m:" + ids[0]] and ep.episode_id in texts["m:" + ids[0]]


def test_source_time_orders_and_dates_episodes(repo):
    from datetime import datetime

    from memcomp.methods.baselines import render_episode

    s1, s2 = repo.create_session("t"), repo.create_session("t")
    late = repo.record_episode(s1.session_id, "user", "later in source time", occurred_at=datetime(2023, 6, 1))
    early = repo.record_episode(s2.session_id, "user", "earlier in source time", occurred_at=datetime(2023, 5, 1))
    assert [e.episode_id for e in repo.list_episodes(scope_id="t")] == [early.episode_id, late.episode_id]
    assert render_episode(early).startswith("[2023-05-01 00:00 user]")
    assert repo.episode_times([late.episode_id])[late.episode_id][0] == datetime(2023, 6, 1)
    plain = repo.record_episode(s1.session_id, "user", "no source time")
    assert plain.occurred_at is None and plain.when == plain.created_at
