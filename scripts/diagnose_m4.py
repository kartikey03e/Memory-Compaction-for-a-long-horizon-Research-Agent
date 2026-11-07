"""Diagnose M-IV's low retention at small B (P6 follow-up). DEV SEEDS ONLY (0-19).

For each dev seed: ingest (reused if present), run the M-IV planner (full and a variant) at one
budget, and for every research-critical key group record whether the node that carries it was kept,
and if not: its validity, score, bundle (closure) size and estimated bundle cost, and the relation
judgments that touched it. Only planning runs here: no version is sealed or activated.

Usage:  .venv/bin/python scripts/diagnose_m4.py [--seeds 0-4] [--budget 400] [--variant no_relations]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

from memcomp.bench import metrics as MX
from memcomp.bench.ingest import ingest
from memcomp.bench.rmb import generate
from memcomp.bench.runner import RunConfig
from memcomp.config import PROJECT_ROOT
from memcomp.logging_setup import configure_logging

OUT = PROJECT_ROOT / "data" / "diagnostics"
TEST_SEEDS = set(range(100, 120))


def seeds(s: str) -> list[int]:
    a, _, b = s.partition("-")
    out = list(range(int(a), int(b or a) + 1))
    if set(out) & TEST_SEEDS:
        sys.exit("refusing: test seeds 100-119 are reserved for confirmatory runs")
    return out


def analyse(runner, inst, ing, spec: str, budget: int) -> dict:
    m = runner.method_for(spec, RunConfig(name="diag", methods=[spec], budgets_b=[budget], budgets_r=[400]))
    plan = m.plan(ing.scope_id, budget)
    mems = {x.memory_id: x for x in runner.repo.list_memories(scope_id=ing.scope_id)}
    d = plan.decisions
    kd = {x["memory_id"]: x for x in d if x.get("action") in ("keep", "drop")}
    from memcomp.methods.base import default_validity
    validity = {k: default_validity(mems[k].type, mems[k].asserted_validity).value for k in kd if k in mems}
    validity.update({x["memory_id"]: x["details"]["validity"] for x in d if x.get("action") == "validity"})
    vreason = {x["memory_id"]: x["reason"] for x in d if x.get("action") == "validity"}
    rel = collections.defaultdict(list)
    for x in d:
        if x.get("action") == "relate":
            for k in (x["memory_id"], x["details"]["old"]):
                rel[k].append(f'{x["details"]["label"]}->{x["details"]["outcome"]}: {x["reason"]}')
    stats = next(x["details"] for x in d if x.get("action") == "stats")
    est = {k: v["details"]["est_tokens"] for k, v in kd.items()}

    facts = []
    for q in inst.questions:
        for g in q.critical:
            carriers = [k for k in kd if k in mems and any(MX.key_present(a, mems[k].content) for a in g)]
            kept = [k for k in carriers if kd[k]["action"] == "keep"]
            row = {"qtype": q.qtype, "question": q.question, "group": g, "retained": bool(kept),
                   "n_carriers": len(carriers)}
            if carriers:
                row["carriers"] = [{"kept": kd[k]["action"] == "keep",
                    "content": mems[k].content[:120], "type": mems[k].type.value,
                    "validity": validity.get(k, "default"), "validity_reason": vreason.get(k, "")[:120],
                    "score": kd[k]["score"], "est_tokens": est[k], "bundle_size": len(kd[k]["details"]["bundle"]),
                    "bundle_tokens": sum(est.get(b, 0) for b in kd[k]["details"]["bundle"]),
                    "relations": rel.get(k, [])[:6]} for k in carriers]
            facts.append(row)
    sel = [k for k in kd if kd[k]["action"] == "keep"]
    by_v = collections.Counter(validity.get(k, "default") for k in kd)
    bundles = [len(kd[k]["details"]["bundle"]) for k in kd]
    return {"spec": spec, "stats": stats, "selected": len(sel), "nodes": len(kd),
            "tokens_per_selected": round(stats["exact_tokens"] / max(len(sel), 1), 1),
            "mean_est_tokens_all": round(sum(est.values()) / max(len(est), 1), 1),
            "validity_counts": dict(by_v), "max_bundle": max(bundles, default=0),
            "mean_bundle": round(sum(bundles) / max(len(bundles), 1), 2),
            "retained": sum(f["retained"] for f in facts), "facts_total": len(facts), "facts": facts}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--budget", type=int, default=400)
    ap.add_argument("--specs", default="M-IV,M-IV@no_relations")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    configure_logging()
    from memcomp.cli import _bench_runner

    runner = _bench_runner()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for s in seeds(a.seeds):
        inst = generate(s)
        ing = ingest(runner.repo, runner.extractor, inst, extract_assistant=False)
        for spec in a.specs.split(","):
            r = analyse(runner, inst, ing, spec, a.budget)
            r["seed"] = s
            (OUT / f"m4_seed{s}_B{a.budget}_{spec.replace('@', '_')}{a.tag}.json").write_text(json.dumps(r, indent=2))
            summary.append({k: v for k, v in r.items() if k != "facts"})
            print(json.dumps(summary[-1]))
    (OUT / f"m4_summary_B{a.budget}{a.tag}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
