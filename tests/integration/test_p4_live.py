"""REAL end-to-end P4: M-IV agent (Qwen) + MiniLM/FAISS persisted + Neo4j (if MEMCOMP_LIVE_NEO4J=1,
else NetworkX). Structural checks only; answers printed for inspection, not evaluated."""
import os

import pytest

from memcomp.agent import ResearchAgent
from memcomp.config import Settings
from memcomp.graph import Neo4jGraphStore, NetworkXGraphStore
from memcomp.llm import LLMUnavailableError, OllamaClient
from memcomp.methods import MethodContext, get_method
from memcomp.vector_index import FaissIndexStore
from memcomp.versions import VersionManager
from tests.conftest import REAL_ENV

pytestmark = pytest.mark.ollama


def test_m4_agent_end_to_end_with_persistence_and_rollback(repo, tok, tmp_path):
    from memcomp.embeddings import get_embedder

    llm = OllamaClient(tokenizer=tok)
    try:
        llm.ping()
    except LLMUnavailableError as e:
        pytest.skip(f"Ollama not available: {e}")
    use_neo = os.environ.get("MEMCOMP_LIVE_NEO4J") == "1"
    if use_neo:
        s = Settings(**{k.lower(): v for k, v in REAL_ENV.items() if k.startswith("NEO4J_")})
        graph = Neo4jGraphStore(s.neo4j_uri, s.neo4j_user, s.neo4j_password.get_secret_value())
    else:
        graph = NetworkXGraphStore()
    emb, fdir = get_embedder(), tmp_path / "faiss"
    created = []
    try:
        agent = ResearchAgent(repo, llm, tok, memory_method="M-IV", embedder=emb, projectors=[graph],
                              vectors=FaissIndexStore(emb, fdir))
        s1 = agent.start_session("p4live")
        agent.ask(s1.session_id, "Setup: ResNet-18 on CIFAR-10, SGD lr 0.1, dropout 0.5. Test accuracy 94.2%.")
        created.append(agent.end_session(s1.session_id).version_id)
        s2 = agent.start_session("p4live")
        agent.ask(s2.session_id, "We changed dropout from 0.5 to 0.1. A rerun gave 93.1%, conflicting with 94.2%.")
        v2 = agent.end_session(s2.session_id)
        created.append(v2.version_id)
        assert agent.versions.check(v2.version_id).ok
        print(f"\ngraph={graph.name}  v2 stored={v2.stored_tokens}")

        # "Restart": fresh stores; FAISS must come from disk (fingerprint-checked), graph from Neo4j/rebuild
        vs2 = FaissIndexStore(emb, fdir)
        ctx2 = MethodContext(repo=repo, tok=tok, llm=llm, embedder=emb, vectors=vs2, graph=graph)
        m = get_method("M-IV", ctx2)
        c = m.retrieve(v2.version_id, "What dropout rate do we use now?", 300)
        print("CONTEXT:\n" + c.text)
        assert c.tokens == tok.count(c.text) <= 300 and vs2.loads == 1 and vs2.builds == 0
        from memcomp.agent import answer_messages
        from memcomp.prompts import ANSWER, load_prompt
        ans = llm.chat(answer_messages(load_prompt(*ANSWER).text, c, "What dropout rate do we use now?")).text
        print("ANSWER:", ans)

        back = VersionManager(ctx2).rollback("p4live")
        assert back.version_id == created[0] and VersionManager(ctx2).check(created[0]).ok
    finally:
        if use_neo:
            for vid in created:
                graph.drop(vid)
            graph.close()
