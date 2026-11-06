"""REAL end-to-end P2 check: Qwen extraction + Qwen summaries + MiniLM/FAISS retrieval.

Asserts structural invariants (B, R, provenance, READY) for every method on one
shared memory pool. Answers are printed for inspection only: this is a smoke
test, NOT an evaluation — no claim about which method is better is made here.
"""
import pytest

from memcomp.agent import ResearchAgent, answer_messages
from memcomp.llm import LLMUnavailableError, OllamaClient
from memcomp.methods import REGISTRY, get_method
from memcomp.prompts import ANSWER, load_prompt
from memcomp.schemas import VersionStatus

pytestmark = pytest.mark.ollama

SESSIONS = [
    ["We are studying CIFAR-10 image classification. Baseline: ResNet-18, SGD, lr 0.1, batch 128, dropout 0.5. "
     "Test accuracy reached 94.2%."],
    ["We changed dropout from 0.5 to 0.1 because the model underfit. Test accuracy is now 95.1%.",
     "Open question: does label smoothing help at this scale?"],
    ["Decision: we will switch the optimizer to AdamW with weight decay 0.05 for all future runs. "
     "Mixup gave +0.6 points in a quick test."],
]
QUESTIONS = [("What dropout rate do we use now?", "0.1"), ("Which optimizer will future runs use?", "AdamW")]
B, R = 300, 400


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
    db = connect(sqlite_path=tmp_path_factory.mktemp("live") / "live.db")
    init_db(db)
    repo = Repository(db, tok)
    agent = ResearchAgent(repo, llm, tok, memory_method="uncompacted", embedder=get_embedder())
    for turns in SESSIONS:
        s = agent.start_session("live-p2")
        for t in turns:
            agent.ask(s.session_id, t)
        agent.end_session(s.session_id)
    return repo, agent


def test_all_methods_on_shared_pool(stack, tok):
    repo, agent = stack
    assert len(repo.list_memories(scope_id="live-p2")) >= 6
    prompt = load_prompt(*ANSWER).text
    rows = []
    for name in REGISTRY:
        m = get_method(name, agent.mctx)
        v = m.build("live-p2", B)
        assert v.status == VersionStatus.READY
        if not m.ignores_budget:
            assert v.stored_tokens <= B
        for q, expected in QUESTIONS:
            ctx = m.retrieve(v.version_id, q, R)
            assert ctx.tokens == tok.count(ctx.text) <= R
            ans = agent.llm.chat(answer_messages(prompt, ctx, q)).text
            rows.append((name, v.stored_tokens, ctx.tokens, q, expected in ans, ans.replace("\n", " ")[:110]))
    print(f"\n{'method':14}{'stored':>7}{'ctx':>5}  hit  question / answer")
    for r in rows:
        print(f"{r[0]:14}{r[1]:>7}{r[2]:>5}  {'Y' if r[4] else '-'}    {r[3]} -> {r[5]}")
    # Pipeline sanity only: with R large enough to hold the WHOLE history, the keep-everything reference
    # must answer. (At R=400 full_history is R-limited and may legitimately miss older sessions.)
    m = get_method("full_history", agent.mctx)
    v = m.build("live-p2", None)
    for q, expected in QUESTIONS:
        ctx = m.retrieve(v.version_id, q, v.stored_tokens + 200)
        assert ctx.tokens <= v.stored_tokens + 200 and len(ctx.unit_keys) == len(repo.snapshot(v.version_id).episodes)
        ans = agent.llm.chat(answer_messages(prompt, ctx, q)).text
        assert expected in ans, ans
