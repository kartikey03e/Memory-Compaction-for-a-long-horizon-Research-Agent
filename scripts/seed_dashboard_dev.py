"""Fill a development database for the dashboard through the REAL pipeline.

Generates RMB dev instances (dev seeds only, never a test seed range), ingests them with the
real Qwen extractor, then builds and activates memory versions with the existing methods.
Nothing is fabricated: every memory, link, decision and version comes from the project's code.

Use a separate SQLite file so the research database is never touched:

    DB_BACKEND=sqlite SQLITE_PATH=data/dashboard_dev.db GRAPH_BACKEND=networkx \
        .venv/bin/python scripts/seed_dashboard_dev.py --seeds 3

Writes are append-only, like everywhere else in the project; re-running reuses a finished ingest.
"""
from __future__ import annotations

import argparse
import sys

DEV_SEEDS = range(0, 20)  # P6/P7 test ranges start at 100 and are never used here


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", default="3", help="comma list of RMB dev seeds (0-19)")
    p.add_argument("--methods", default="M-II,M-IV2", help="methods to build, comma list; the last one is activated")
    p.add_argument("--B", type=int, default=400, help="storage budget for the builds")
    a = p.parse_args(argv)

    seeds = [int(x) for x in a.seeds.split(",") if x]
    if any(s not in DEV_SEEDS for s in seeds):
        print("refusing: only RMB dev seeds 0-19 may be used for the dashboard dev database", file=sys.stderr)
        return 2

    from memcomp.bench.ingest import ingest
    from memcomp.bench.rmb import generate
    from memcomp.dashboard.runtime import build_runtime

    rt = build_runtime()
    if rt.agent is None:
        print("runtime not available:", file=sys.stderr)
        for st in rt.statuses:
            print(f"  {st.name}: {st.state} {st.detail}", file=sys.stderr)
        return 1
    print(f"database: {rt.db.describe()}; graph: {rt.graph.name}")
    methods = [m for m in a.methods.split(",") if m]
    for seed in seeds:
        inst = generate(seed)
        res = ingest(rt.repo, rt.agent.extractor, inst, extract_assistant=False)
        print(f"seed {seed}: scope {res.scope_id} ({'reused' if res.reused else 'ingested'}; "
              f"{res.episodes} episodes, {res.memories} memories, {res.extraction_failures} extraction failures)")
        for name in methods:
            parent = rt.repo.active_version(res.scope_id)
            v = rt.agent.versions.method(name).build(res.scope_id, a.B,
                                                    parent_version_id=parent.version_id if parent else None)
            rt.agent.versions.activate(v.version_id, reason=f"dashboard dev seed: {name} B={a.B}")
            print(f"  built + activated {v.version_id} [{name}] {v.stored_tokens}/{a.B} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
