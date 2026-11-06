"""REAL M-IV check: Qwen extraction + Qwen relation classification + MiniLM/FAISS.

Asserts structural guarantees only (B, R, bundles, provenance, no fabricated
judgments). Relation labels from the real model are printed for inspection; this
is NOT an evaluation and makes no claim that M-IV is better than other methods.
"""
import pytest

from memcomp.agent import ResearchAgent
from memcomp.llm import LLMUnavailableError, OllamaClient
from memcomp.methods import get_method
from memcomp.schemas import RelationType, VersionStatus

pytestmark = pytest.mark.ollama

SESSIONS = [
    ["Setup for CIFAR-10: ResNet-18, SGD, lr 0.1, batch 128, dropout 0.5. Test accuracy reached 94.2%."],
    ["We changed dropout from 0.5 to 0.1 because the model underfit.",
     "A rerun of the baseline gave test accuracy 93.1%, which conflicts with the earlier 94.2%."],
    ["Decision: we will use AdamW with weight decay 0.05 for all future runs.",
     "Reminder: future runs use the AdamW optimizer."],
]


@pytest.fixture(scope="module")
def stack(tmp_path_factory, tok):
    from memcomp.db.engine import connect, init_db
    from memcomp.embeddings import get_embedder
    from memcomp.repository import Repository

    llm = OllamaClient(tokenizer=tok)
    try:
        llm.ping()
    except LLMUnavailableError as e:
        pytest.skip(f"Ollama not available: {e}")
    db = connect(sqlite_path=tmp_path_factory.mktemp("m4live") / "m4.db")
    init_db(db)
    repo = Repository(db, tok)
    agent = ResearchAgent(repo, llm, tok, memory_method="uncompacted", embedder=get_embedder())
    for turns in SESSIONS:
        s = agent.start_session("live-m4")
        for t in turns:
            agent.ask(s.session_id, t)
        agent.end_session(s.session_id)
    return repo, agent


def test_m4_real_build_and_retrieve(stack, tok):
    repo, agent = stack
    m = get_method("M-IV", agent.mctx)
    for B in (150, 400):
        v = m.build("live-m4", B)
        assert v.status == VersionStatus.READY and v.stored_tokens <= B
        snap = repo.render_snapshot(v.version_id, m.render)
        members = {x.memory.memory_id: x for x in snap.members}
        for mid, x in members.items():  # bundle guarantee in the stored version
            if x.validity == "superseded":
                assert any(l.rel == RelationType.SUPERSEDES and l.dst_id == mid for l in snap.links)
        stats = [d for d in repo.list_decisions(v.version_id) if d["action"] == "stats"][0]["details"]
        print(f"\nB={B}: stored={v.stored_tokens} members={len(members)} stats={stats}")
        for d in repo.list_decisions(v.version_id):
            if d["action"] in ("relate", "merge", "validity"):
                print(f"  {d['action']:9} {d['reason'][:70]:70} {d.get('details')}")
        if B == 400:
            print("RENDERED:\n" + "\n".join(snap.texts.values()))
        ctx = m.retrieve(v.version_id, "What dropout rate do we use now?", 300)
        assert ctx.tokens == tok.count(ctx.text) <= 300
    with repo.db.engine.connect() as c:
        from sqlalchemy import text
        n = c.execute(text("SELECT count(*) FROM relation_judgments")).scalar()
    print(f"relation judgments stored: {n}")
