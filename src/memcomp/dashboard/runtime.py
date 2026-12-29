"""Connect every component the way ``memcomp chat`` does, but never fail as a whole.

Each component is connected and verified for real; a failure is recorded as a status with the
reason (secrets scrubbed) and the dashboard keeps working with whatever is available.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from memcomp.config import PROJECT_ROOT, Settings, get_settings
from memcomp.logging_setup import get_logger

log = get_logger("dashboard.runtime")
FAISS_DIR = PROJECT_ROOT / "data" / "faiss"


@dataclass
class ServiceStatus:
    name: str
    state: str  # "ok" | "fallback" | "down" | "off"
    backend: str = ""
    detail: str = ""
    seconds: float | None = None

    @property
    def ok(self) -> bool:
        return self.state in ("ok", "fallback")


@dataclass
class Runtime:
    settings: Settings
    statuses: list[ServiceStatus] = field(default_factory=list)
    db: Any = None
    repo: Any = None
    tok: Any = None
    llm: Any = None
    graph: Any = None
    embedder: Any = None
    vectors: Any = None
    agent: Any = None
    versions: Any = None  # VersionManager: the agent's when the LLM is up, else one without an LLM

    def status(self, name: str) -> ServiceStatus | None:
        return next((s for s in self.statuses if s.name == name), None)


def scrub(text: str, settings: Settings | None = None) -> str:
    """Remove any configured secret from an error message before it is shown."""
    s = settings or get_settings()
    out = str(text)
    for secret in (s.mysql_password, getattr(s, "mysql_root_password", None), s.neo4j_password):
        if secret is not None:
            val = secret.get_secret_value() if hasattr(secret, "get_secret_value") else str(secret)
            if val:
                out = out.replace(val, "***")
    return out.splitlines()[0][:400] if out else out


def _timed(fn):
    t0 = time.perf_counter()
    return fn(), time.perf_counter() - t0


def build_runtime(settings: Settings | None = None, *, with_embedder: bool = True,
                  with_llm: bool = True) -> Runtime:
    """Connect database, tokenizer, LLM, graph store and embedder; build the agent if possible."""
    s = settings or get_settings()
    rt = Runtime(settings=s)

    # Relational store (authoritative)
    try:
        from memcomp.db.engine import connect, init_db

        db, secs = _timed(connect)
        init_db(db)
        rt.db = db
        rt.statuses.append(ServiceStatus("database", "fallback" if db.fell_back else "ok", db.backend,
                                         db.engine.url.render_as_string(hide_password=True), secs))
    except Exception as e:  # noqa: BLE001
        rt.statuses.append(ServiceStatus("database", "down", s.db_backend, scrub(e, s)))

    # Tokenizer (needed by the repository for token accounting)
    try:
        from memcomp.tokenizer import get_tokenizer

        rt.tok, secs = _timed(get_tokenizer)
        rt.statuses.append(ServiceStatus("tokenizer", "ok", rt.tok.info.name,
                                         f"revision {rt.tok.info.revision}", secs))
    except Exception as e:  # noqa: BLE001
        rt.statuses.append(ServiceStatus("tokenizer", "down", s.tokenizer_name, scrub(e, s)))

    # LLM (local Ollama)
    if with_llm:
        try:
            from memcomp.llm import OllamaClient

            rt.llm = OllamaClient(tokenizer=rt.tok) if rt.tok else None
            if rt.llm is None:
                raise RuntimeError("tokenizer unavailable")
            info, secs = _timed(rt.llm.ping)
            rt.statuses.append(ServiceStatus("llm", "ok", f"{info['model']} via Ollama {info['ollama_version']}",
                                             f"{info.get('parameter_size') or ''} {info.get('quantization') or ''}".strip(),
                                             secs))
        except Exception as e:  # noqa: BLE001
            rt.statuses.append(ServiceStatus("llm", "down", s.llm_model, scrub(e, s)))
    else:
        rt.statuses.append(ServiceStatus("llm", "off", s.llm_model, "not started"))

    # Graph store (derived): Neo4j if reachable, else the existing NetworkX fallback
    from memcomp.graph import connect_graph

    try:
        rt.graph, secs = _timed(connect_graph)
        if rt.graph.name == "neo4j":
            rt.statuses.append(ServiceStatus("neo4j", "ok", "neo4j", s.neo4j_uri, secs))
        else:
            reason = "GRAPH_BACKEND=networkx" if s.graph_backend == "networkx" else "Neo4j not reachable or rejected the login"
            rt.statuses.append(ServiceStatus("neo4j", "fallback", "networkx", f"{reason}; using the in-process NetworkX store"))
    except Exception as e:  # noqa: BLE001  (GRAPH_BACKEND=neo4j and unreachable)
        from memcomp.graph import NetworkXGraphStore

        rt.graph = NetworkXGraphStore()
        rt.statuses.append(ServiceStatus("neo4j", "down", "neo4j", scrub(e, s)))

    # Embeddings + FAISS (derived vector store)
    if with_embedder:
        try:
            from memcomp.embeddings import get_embedder
            from memcomp.vector_index import FaissIndexStore

            rt.embedder, secs = _timed(get_embedder)
            rt.vectors = FaissIndexStore(rt.embedder, export_dir=FAISS_DIR)
            n = len(list(FAISS_DIR.glob("*.faiss"))) if FAISS_DIR.exists() else 0
            rt.statuses.append(ServiceStatus("faiss", "ok", f"faiss + {rt.embedder.name.split('/')[-1]}",
                                             f"{n} persisted indexes in data/faiss", secs))
        except Exception as e:  # noqa: BLE001
            rt.statuses.append(ServiceStatus("faiss", "down", "faiss", scrub(e, s)))
    else:
        rt.statuses.append(ServiceStatus("faiss", "off", "faiss", "embedder not started"))

    if rt.db is not None and rt.tok is not None:
        from memcomp.repository import Repository

        rt.repo = Repository(rt.db, rt.tok)
        llm_ok = rt.status("llm").ok
        if llm_ok:
            from memcomp.agent import ResearchAgent

            rt.agent = ResearchAgent(rt.repo, rt.llm, rt.tok, projectors=[rt.graph], embedder=rt.embedder,
                                     vectors=rt.vectors)
            rt.versions = rt.agent.versions
        else:  # compaction with methods that need no LLM still works
            from memcomp.methods import MethodContext
            from memcomp.versions import VersionManager

            rt.versions = VersionManager(MethodContext(repo=rt.repo, tok=rt.tok, settings=s, llm=None,
                                                       embedder=rt.embedder, vectors=rt.vectors,
                                                       projectors=(rt.graph,), graph=rt.graph))
    return rt


def faiss_dir() -> Path:
    return FAISS_DIR
