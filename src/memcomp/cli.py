"""Command-line entry point: ``memcomp check | init-db | chat | memories | versions | verify | repair | rollback``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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


def _bench_runner():
    from memcomp.bench.runner import Runner
    from memcomp.methods import MethodContext

    _, repo, agent, graph = _runtime()
    m = agent.mctx
    return Runner(MethodContext(repo=repo, tok=m.tok, settings=m.settings, llm=m.llm, embedder=m.embedder,
                                vectors=m.vectors, graph=graph))


def _ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x]


def _methods(s: str) -> list[str]:
    from memcomp.methods import REGISTRY
    return sorted(REGISTRY) if s == "all" else s.split(",")


def cmd_bench(a: argparse.Namespace) -> int:
    from memcomp.bench.report import write_report
    from memcomp.bench.runner import RunConfig

    if a.dataset == "report":
        print(write_report(Path(a.results_dir)))
        return 0
    if a.dataset == "rmb":
        from memcomp.bench.rmb import generate
        instances = [generate(seed, a.sessions) for seed in _ints(a.seeds)]
    else:
        from memcomp.bench import longmemeval as L
        data = L.load(a.file)
        instances = [L.to_instance(r, None if a.distractors < 0 else a.distractors, a.seed)
                     for r in L.sample(data, a.n, a.seed)]
    cfg = RunConfig(name=a.name or f"{a.dataset}-pilot", methods=_methods(a.methods), budgets_b=_ints(a.B),
                    budgets_r=_ints(a.R), judge=a.judge, extract_assistant=not a.no_assistant, notes=a.notes)
    exp_id, out = _bench_runner().run(instances, cfg)
    print(f"experiment {exp_id}: {write_report(out)}")
    return 0


def cmd_dashboard(a: argparse.Namespace) -> int:
    """Start the Streamlit dashboard (dashboard/app.py) with the project's settings."""
    import os
    import subprocess

    from memcomp.config import PROJECT_ROOT

    app = PROJECT_ROOT / "dashboard" / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(a.port),
           "--server.address", a.address, "--server.headless", "true" if a.headless else "false"]
    return subprocess.call(cmd, cwd=PROJECT_ROOT, env=os.environ.copy())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="memcomp")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="verify DB, graph, tokenizer and Ollama").set_defaults(fn=cmd_check)
    d = sub.add_parser("dashboard", help="start the web dashboard (Streamlit)")
    d.add_argument("--port", type=int, default=8501)
    d.add_argument("--address", default="localhost", help="bind address (default: local machine only)")
    d.add_argument("--headless", action="store_true", help="do not open a browser")
    d.set_defaults(fn=cmd_dashboard)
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
    b = sub.add_parser("bench", help="run benchmarks (rmb | longmemeval) or build a report")
    bs = b.add_subparsers(dest="dataset", required=True)
    for ds in ("rmb", "longmemeval"):
        x = bs.add_parser(ds)
        x.add_argument("--methods", default="all", help="comma list or 'all'")
        x.add_argument("--B", default="300,800", help="storage budgets, comma list")
        x.add_argument("--R", default="400", help="retrieval budgets, comma list")
        x.add_argument("--judge", action="store_true", help="also score with the LLM judge")
        x.add_argument("--no-assistant", action="store_true", help="do not extract from assistant turns")
        x.add_argument("--name", default=None)
        x.add_argument("--notes", default=None)
        x.set_defaults(fn=cmd_bench)
        if ds == "rmb":
            x.add_argument("--seeds", default="0")
            x.add_argument("--sessions", type=int, default=6)
        else:
            x.add_argument("--file", default="data/datasets/longmemeval/longmemeval_s_cleaned.json")
            x.add_argument("--n", type=int, default=2, help="questions (stratified by type)")
            x.add_argument("--distractors", type=int, default=2, help="-1 = full haystack (official setting)")
            x.add_argument("--seed", type=int, default=0)
    r = bs.add_parser("report")
    r.add_argument("results_dir")
    r.set_defaults(fn=cmd_bench)
    a = p.parse_args(argv)
    configure_logging()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
