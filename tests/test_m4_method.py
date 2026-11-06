"""M-IV method with a scripted relation classifier (FakeLLM) and FakeEmbedder. No Ollama."""
import json
import re

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DatabaseError

from memcomp.config import get_settings
from memcomp.extraction import ExtractionOutcome, LocatedQuote, PreparedMemory
from memcomp.methods import MethodContext, get_method
from memcomp.schemas import EvidenceMatch, MemoryType, Origin, RelationType, Validity, VersionStatus

# session -> list of (type, content, asserted, [(rel, local_index)])
SESSIONS = [
    [("Fact", "Dropout is 0.5.", "current", []),
     ("Fact", "Test accuracy is 94.2 with dropout 0.5.", "current", [(RelationType.DEPENDS_ON, 0)]),
     ("Decision", "We use AdamW as the optimizer.", "current", []),
     ("Question", "Does label smoothing help?", "current", [])],
    [("Fact", "Dropout is now 0.1.", "current", []),
     ("Fact", "Test accuracy is 93.1 in the rerun.", "current", [])],
    [("Decision", "The optimizer is AdamW.", "current", []),
     ("Evidence", "Mixup gave +0.6 points.", "current", [])],
]


def classify(user_text: str) -> dict:
    """Scripted relation labels keyed on topic words; mirrors what we expect Qwen to do."""
    new = user_text.split("\n")[0].lower()
    out = []
    for m in re.finditer(r"^\[(\d+)\] (.*)$", user_text, re.M):
        k, old = int(m.group(1)), m.group(2).lower()
        if "dropout is" in new and "dropout is" in old:
            lab = "update"
        elif "accuracy" in new and "accuracy" in old:
            lab = "contradiction"
        elif "adamw" in new and "adamw" in old:
            lab = "same"
        else:
            lab = "unrelated"
        out.append({"candidate": k, "relation": lab, "confidence": 0.9})
    return {"judgments": out}


@pytest.fixture
def scope(repo):
    for items in SESSIONS:
        s = repo.create_session("p4")
        ep = repo.record_episode(s.session_id, "user", " ".join(c for _, c, _, _ in items))
        pms = [PreparedMemory(type=MemoryType(t), content=c, origin=Origin.SOURCE_STATED, confidence=0.9,
                              asserted_validity=Validity(v), relations=list(rels),
                              evidence=LocatedQuote(c, ep.content.find(c), ep.content.find(c) + len(c),
                                                    EvidenceMatch.EXACT))
               for t, c, v, rels in items]
        repo.save_extraction(ExtractionOutcome(ep.episode_id, pms, [], "extraction@v1#test", "fake", []))
        repo.end_session(s.session_id)
    return "p4"


@pytest.fixture
def mctx(repo, tok, fake_llm, fake_embedder):
    fake_llm.extract = classify  # structured calls -> relation judgments
    return MethodContext(repo=repo, tok=tok, settings=get_settings(), llm=fake_llm, embedder=fake_embedder)


def m4(mctx, **kw):
    # FakeEmbedder is bag-of-words, not semantic: thresholds calibrated for it here only.
    return get_method("M-IV", mctx, pair_min_cos=0.3, same_min_cos=0.3, **kw)


def by_content(repo, version_id):
    snap = repo.snapshot(version_id)
    return {m.memory.content: m for m in snap.members}, snap


def test_supersession_contradiction_consolidation_and_outdated(mctx, scope, repo):
    m = m4(mctx)
    v = m.build(scope, 2000)
    assert v.status == VersionStatus.READY and v.stored_tokens <= 2000
    mem, snap = by_content(repo, v.version_id)
    # update: newer dropout supersedes older; nothing deleted, old kept as superseded
    assert mem["Dropout is 0.5."].validity == "superseded" and mem["Dropout is now 0.1."].validity == "current"
    rels = {(l.src_id, l.dst_id, l.rel) for l in snap.links}
    assert (mem["Dropout is now 0.1."].memory.memory_id, mem["Dropout is 0.5."].memory.memory_id,
            RelationType.SUPERSEDES) in rels
    # dependency on a superseded setting -> outdated (not deleted)
    assert mem["Test accuracy is 94.2 with dropout 0.5."].validity in ("outdated", "unresolved")
    # contradiction: both sides kept, unresolved
    assert mem["Test accuracy is 93.1 in the rerun."].validity == "unresolved"
    # paraphrase: one consolidated node with union provenance + lineage; parents untouched
    adam = [x for c, x in mem.items() if "AdamW" in c]
    assert len(adam) == 1 and adam[0].memory.created_by == "consolidation"
    assert len({e.episode_id for e in adam[0].memory.evidence}) == 2
    parents = [l for l in repo.list_links([adam[0].memory.memory_id] + [x.memory_id for x in repo.list_memories(
        scope_id=scope, created_by="extraction") if "AdamW" in x.content]) if l.rel == RelationType.DERIVED_FROM]
    assert len(parents) == 2
    texts = m.render(repo.snapshot(v.version_id))
    joined = "\n".join(texts.values())
    assert "SUPERSEDES" in joined and joined.count("CONTRADICTS") == 1 and "(src 20" in joined


def test_dependency_outdated_precedence(mctx, scope, repo):
    """94.2 depends on superseded dropout AND contradicts 93.1 -> contradiction wins (unresolved), never deleted."""
    v = m4(mctx).build(scope, 2000)
    mem, _ = by_content(repo, v.version_id)
    assert mem["Test accuracy is 94.2 with dropout 0.5."].validity == "unresolved"
    decisions = repo.list_decisions(v.version_id)
    assert any(d["action"] == "validity" for d in decisions)


@pytest.mark.parametrize("B", [30, 60, 120, 250])
def test_budget_and_bundle_constraints_hold(mctx, scope, repo, tok, B):
    m = m4(mctx)
    v = m.build(scope, B)
    snap = repo.render_snapshot(v.version_id, m.render)
    assert v.stored_tokens == sum(tok.count(t) for t in snap.texts.values()) <= B
    members = {x.memory.memory_id: x.validity for x in snap.members}
    all_links = repo.list_links(list(members), v.version_id)
    # A superseded member must have its superseder in the version.
    for mid, val in members.items():
        if val == "superseded":
            assert any(l.rel == RelationType.SUPERSEDES and l.dst_id == mid for l in snap.links), mid
    contra = [l for l in snap.links if l.rel == RelationType.CONTRADICTS]
    assert all(l.src_id in members and l.dst_id in members for l in contra + all_links)


def test_llm_cannot_merge_different_numbers(mctx, scope, repo, fake_llm):
    fake_llm.extract = lambda t: {"judgments": [{"candidate": int(k), "relation": "same", "confidence": 0.99}
                                                for k in re.findall(r"^\[(\d+)\]", t, re.M)]}
    v = m4(mctx).build(scope, 2000)
    mem, _ = by_content(repo, v.version_id)
    assert "Dropout is 0.5." in mem and "Dropout is now 0.1." in mem  # not merged despite label "same"
    assert mem["Dropout is 0.5."].validity == "unresolved"


def test_judgments_and_consolidations_are_cached(mctx, scope, repo, fake_llm):
    m4(mctx).build(scope, 2000)
    calls, n_mem = len(fake_llm.calls), len(repo.list_memories(scope_id=scope))
    m4(mctx).build(scope, 120)  # budget sweep: no new LLM calls, no new consolidated memories
    assert len(fake_llm.calls) == calls and len(repo.list_memories(scope_id=scope)) == n_mem
    with pytest.raises(DatabaseError):
        with repo.db.engine.begin() as c:
            c.execute(text("UPDATE relation_judgments SET label='same'"))


def test_other_methods_never_see_consolidated_memories(mctx, scope, repo):
    m4(mctx).build(scope, 2000)
    assert any(x.created_by == "consolidation" for x in repo.list_memories(scope_id=scope))
    v = get_method("M-II", mctx).build(scope, 2000)
    ids = {x.memory_id for x in repo.list_members(v.version_id)}
    pool = {x.memory_id for x in repo.list_memories(scope_id=scope, created_by="extraction")}
    assert ids <= pool


def test_retrieval_keeps_bundles_together(mctx, scope, repo, tok):
    m = m4(mctx)
    v = m.build(scope, 2000)
    ctx = m.retrieve(v.version_id, "Dropout is 0.5", 400)
    assert ctx.tokens == tok.count(ctx.text) <= 400
    assert "Dropout is 0.5." in ctx.text and "Dropout is now 0.1." in ctx.text  # stale never alone
    # Very small R: a superseded claim may not appear without its replacement
    for R in (15, 25, 40):
        c = m.retrieve(v.version_id, "Dropout is 0.5", R)
        assert c.tokens <= R
        if "Dropout is 0.5." in c.text:
            assert "Dropout is now 0.1." in c.text


def test_decision_ledger_and_metadata(mctx, scope, repo):
    v = m4(mctx).build(scope, 120)
    acts = {d["action"] for d in repo.list_decisions(v.version_id)}
    assert {"relate", "merge", "keep", "drop", "stats", "validity"} <= acts
    stats = [d for d in repo.list_decisions(v.version_id) if d["action"] == "stats"][0]["details"]
    assert stats["judgments_llm_calls"] >= 1 and stats["exact_tokens"] == v.stored_tokens
    assert v.config["link_scope"] == "version" and v.prompt_versions["relation"].startswith("relation@v1#")
    assert json.dumps(v.config["params"])  # params recorded for reproducibility


def test_failed_relation_batches_are_not_fabricated(mctx, scope, repo, fake_llm):
    fake_llm.raw_queue = ["not json"] * 100
    v = m4(mctx).build(scope, 2000)
    stats = [d for d in repo.list_decisions(v.version_id) if d["action"] == "stats"][0]["details"]
    assert stats["judgments_failed_batches"] >= 1
    with repo.db.engine.connect() as c:
        assert c.execute(text("SELECT count(*) FROM relation_judgments")).scalar() == 0
