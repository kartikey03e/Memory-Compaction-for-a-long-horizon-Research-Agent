"""Command-line entry point: ``memcomp check | init-db | chat | memories | versions | verify | repair | rollback``."""
from __future__ import annotations

import argparse
import json
import sys

from memcomp.config import get_settings
from memcomp.logging_setup import configure_logging


def _runtime():
    from memcomp.agent import ResearchAgent
    from memcomp.db.engine import connect, init_db
    from memcomp.graph import connect_graph
    from memcomp.llm import OllamaClient
    from memcomp.repository import Repository
    from memcomp.tokenizer import get_tokenizer

    db = connect()
    init_db(db)
    tok = get_tokenizer()
    repo = Repository(db, tok)
    llm = OllamaClient(tokenizer=tok)
    graph = connect_graph()
    from memcomp.config import PROJECT_ROOT
    from memcomp.embeddings import get_embedder
    from memcomp.vector_index import FaissIndexStore

    emb = get_embedder()
    vectors = FaissIndexStore(emb, export_dir=PROJECT_ROOT / "data" / "faiss")  # persisted, fingerprint-checked
    return db, repo, ResearchAgent(repo, llm, tok, projectors=[graph], embedder=emb, vectors=vectors), graph


def cmd_check(_: argparse.Namespace) -> int:
    """Verify every component for real and report what is actually in use."""
    from memcomp.db.engine import connect, init_db
    from memcomp.graph import connect_graph
    from memcomp.llm import OllamaClient
    from memcomp.tokenizer import get_tokenizer

    s = get_settings()
    ok = True
    report: dict[str, object] = {"config_hash": s.config_hash(), "B": s.storage_budget_b, "R": s.retrieval_budget_r}
    try:
        db = connect()
        report["database"] = {"backend": db.backend, "fallback": db.fell_back, "revision": init_db(db),
                              "url": db.engine.url.render_as_string(hide_password=True)}
    except Exception as e:  # noqa: BLE001
        ok, report["database"] = False, f"ERROR {e}"
    g = connect_graph()
    report["graph"] = g.name
    try:
        tok = get_tokenizer()
        report["tokenizer"] = {"name": tok.info.name, "revision": tok.info.revision, "vocab": tok.info.vocab_size}
        report["llm"] = OllamaClient(tokenizer=tok).ping()
    except Exception as e:  # noqa: BLE001
        ok, report["llm"] = False, f"ERROR {e}"
    print(json.dumps(report, indent=2, default=str))
    return 0 if ok else 1


def cmd_init_db(_: argparse.Namespace) -> int:
    from memcomp.db.engine import connect, init_db, table_names

    db = connect()
    print(f"{db.describe()} -> revision {init_db(db)}; tables: {', '.join(table_names(db))}")
    return 0


def cmd_chat(a: argparse.Namespace) -> int:
    _, repo, agent, _ = _runtime()
    sess = agent.start_session(a.scope, a.title)
    print(f"Session {sess.session_id} (scope {sess.scope_id}). Type /quit to end and snapshot memory.")
    try:
        while True:
            try:
                text = input("you> ").strip()
            except EOFError:
                break
            if text in ("/quit", "/exit"):
                break
            if not text:
                continue
            t = agent.ask(sess.session_id, text)
            print(f"agent> {t.answer}\n  [context {t.context.tokens} tok / R={get_settings().retrieval_budget_r}, "
                  f"+{len(t.extracted_memory_ids)} memories{', issues: ' + str(len(t.extraction_issues)) if t.extraction_issues else ''}]")
    finally:
        v = agent.end_session(sess.session_id)
        if v:
            print(f"Snapshot version {v.version_id} active ({v.stored_tokens} stored tokens).")
    return 0


def cmd_memories(a: argparse.Namespace) -> int:
    _, repo, _, _ = _runtime()
    for m in repo.list_memories(scope_id=a.scope):
        ev = m.evidence[0] if m.evidence else None
        print(f"{m.memory_id} [{m.type.value}|{m.origin.value}|{m.confidence:.2f}] {m.content}")
        if ev:
            print(f"    <- {ev.episode_id}[{ev.span_start}:{ev.span_end}] ({ev.match.value}) \"{ev.quote[:80]}\"")
    return 0


def cmd_versions(a: argparse.Namespace) -> int:
    _, repo, _, _ = _runtime()
    act = repo.active_version(a.scope)
    print(f"active: {act.version_id if act else None}")
    for row in repo.activation_log(a.scope):
        print(row)
    return 0


def _target_version(agent, a: argparse.Namespace) -> str | None:
    if a.version:
        return a.version
    v = agent.repo.active_version(a.scope)
    return v.version_id if v else None


def cmd_verify(a: argparse.Namespace) -> int:
    """Compare derived stores (FAISS, graph) with MySQL for a version (default: the active one)."""
    _, _, agent, _ = _runtime()
    vid = _target_version(agent, a)
    if vid is None:
        print("no version to verify")
        return 1
    rep = agent.versions.check(vid)
    print(f"{vid} [{rep.strategy}]: {'CONSISTENT' if rep.ok else 'INCONSISTENT'} -> {rep.summary()}")
    return 0 if rep.ok else 2


def cmd_repair(a: argparse.Namespace) -> int:
    _, _, agent, _ = _runtime()
    vid = _target_version(agent, a)
    if vid is None:
        print("no version to repair")
        return 1
    rep = agent.versions.repair(vid)
    print(f"{vid}: repaired {rep.repaired or 'nothing'} -> {rep.summary()}")
    return 0 if rep.ok else 2


def cmd_rollback(a: argparse.Namespace) -> int:
    _, _, agent, _ = _runtime()
    v = agent.versions.rollback(a.scope, reason="cli rollback")
    print(f"scope {a.scope}: active version is now {v.version_id} ({v.strategy})")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="memcomp")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="verify DB, graph, tokenizer and Ollama").set_defaults(fn=cmd_check)
    sub.add_parser("init-db", help="apply migrations").set_defaults(fn=cmd_init_db)
    c = sub.add_parser("chat", help="interactive research session")
    c.add_argument("--scope", default=None)
    c.add_argument("--title", default=None)
    c.set_defaults(fn=cmd_chat)
    for name, fn in (("memories", cmd_memories), ("versions", cmd_versions), ("rollback", cmd_rollback)):
        q = sub.add_parser(name)
        q.add_argument("--scope", default=get_settings().default_scope)
        q.set_defaults(fn=fn)
    for name, fn in (("verify", cmd_verify), ("repair", cmd_repair)):
        q = sub.add_parser(name, help=f"{name} derived stores of a version against MySQL")
        q.add_argument("--scope", default=get_settings().default_scope)
        q.add_argument("--version", default=None)
        q.set_defaults(fn=fn)
    a = p.parse_args(argv)
    configure_logging()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
