"""P6 experiment driver (design pre-registered in docs/P6_preregistration.md).

Runs E1 -> E5 -> E2 -> E3 -> E4 sequentially. Each experiment is resumable: its
experiment id is stored in data/results/p6_manifest.json and an interrupted run
continues where it stopped (complete combinations are skipped).

Usage:  .venv/bin/python scripts/run_p6.py [E1 E5 E2 E3 E4]
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

from memcomp.bench import longmemeval as LME
from memcomp.bench.report import load_rows, write_report
from memcomp.bench.rmb import generate
from memcomp.bench.runner import RunConfig, Runner
from memcomp.bench.schema import BenchQuestion
from memcomp.bench.stats import cohen_kappa
from memcomp.config import PROJECT_ROOT
from memcomp.logging_setup import configure_logging, get_logger

RESULTS = PROJECT_ROOT / "data" / "results"
MANIFEST = RESULTS / "p6_manifest.json"
LME_FILE = PROJECT_ROOT / "data" / "datasets" / "longmemeval" / "longmemeval_s_cleaned.json"
ALL_METHODS = ["truncation", "naive_summary", "M-I", "M-II", "M-III", "M-IV", "uncompacted", "full_history"]
ABLATION_METHODS = ["M-IV", "M-IV@no_consolidation", "M-IV@no_relations", "M-IV@no_bundles",
                    "M-IV@no_graph_expansion", "M-IV@no_update_guards"]
TEST_SEEDS = list(range(100, 120))  # dev seeds 0-19 are reserved; pilot used seed 0
PILOT_LME_IDS = {"9bbe84a2", "55241a1f"}
log = get_logger("p6")


def rmb(seeds):
    return [generate(s) for s in seeds]


def lme_instances():
    data = [r for r in LME.load(LME_FILE) if r["question_id"] not in PILOT_LME_IDS]
    return [LME.to_instance(r, distractors=2, seed=1) for r in LME.sample(data, 18, seed=1)]


EXPERIMENTS = {
    "E1": lambda: (rmb(TEST_SEEDS), RunConfig(
        name="P6-E1-rmb-B-sweep", methods=ALL_METHODS, budgets_b=[150, 400, 1000], budgets_r=[400],
        extract_assistant=False, notes="Primary: RMB test seeds 100-119, B sweep, R=400, deterministic scoring")),
    "E2": lambda: (rmb(TEST_SEEDS[:10]), RunConfig(
        name="P6-E2-rmb-R-sweep", methods=ALL_METHODS, budgets_b=[400], budgets_r=[150, 800],
        extract_assistant=False, notes="Secondary: R sweep at B=400 (R=400 is in E1)")),
    "E3": lambda: (rmb(TEST_SEEDS[:10]), RunConfig(
        name="P6-E3-m4-ablations", methods=ABLATION_METHODS, budgets_b=[400], budgets_r=[400],
        extract_assistant=False, notes="Exploratory: M-IV component ablations")),
    "E4": lambda: (lme_instances(), RunConfig(
        name="P6-E4-longmemeval", methods=ALL_METHODS, budgets_b=[1500], budgets_r=[600], judge=True,
        extract_assistant=False,
        notes="Secondary: LongMemEval S, 18 q (3/type, seed 1, pilot ids excluded), answer sessions + 2 "
              "distractors, user-turn extraction only; NOT the official LongMemEval_S setting")),
}


def manifest() -> dict:
    return json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}


def save_manifest(m: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(m, indent=2))


def run_experiment(runner: Runner, key: str) -> None:
    instances, cfg = EXPERIMENTS[key]()
    man = manifest()
    resume = RESULTS / man[key] if key in man and (RESULTS / man[key]).exists() else None
    t0 = time.time()
    if resume is None:  # register (full config) before running so a crash is resumable
        exp_id, out = runner.register(instances, cfg)
        man[key] = exp_id
        save_manifest(man)
        resume = out
    exp_id, out = runner.run(instances, cfg, resume_dir=resume)
    write_report(out)
    log.info("%s (%s) finished in %.1f h", key, exp_id, (time.time() - t0) / 3600)


def run_e5(runner: Runner, n: int = 300) -> None:
    """Judge-vs-deterministic agreement on a seeded random sample of E1 rows."""
    man = manifest()
    df = load_rows(RESULTS / man["E1"])
    df = df[df["correct_det"].notna() & ~df["qtype"].isin(["abstention"])]
    rows = df.sample(n=min(n, len(df)), random_state=0)
    out = RESULTS / f"{man['E1']}_E5_judge_agreement.jsonl"
    done = {json.loads(l)["key"] for l in out.read_text().splitlines()} if out.exists() else set()
    with out.open("a") as f:
        for _, r in rows.iterrows():
            key = f"{r['instance_id']}|{r['method']}|{r['budget_b']}|{r['question_id']}"
            if key in done:
                continue
            q = BenchQuestion(question_id=r["question_id"], qtype=r["qtype"], question=r["question"], answer=r["gold"])
            f.write(json.dumps({"key": key, "det": bool(r["correct_det"]), "judge": runner.judge(q, r["answer"])}) + "\n")
            f.flush()
    res = [json.loads(l) for l in out.read_text().splitlines()]
    pairs = [(x["det"], x["judge"]) for x in res if x["judge"] is not None]
    kappa = cohen_kappa([a for a, _ in pairs], [b for _, b in pairs])
    agree = sum(a == b for a, b in pairs) / max(len(pairs), 1)
    summary = {"n": len(pairs), "agreement": round(agree, 4), "cohen_kappa": round(kappa, 4),
               "judge_failures": sum(x["judge"] is None for x in res)}
    (RESULTS / f"{man['E1']}_E5_summary.json").write_text(json.dumps(summary, indent=2))
    man["E5"] = f"{man['E1']}_E5"
    save_manifest(man)
    log.info("E5: %s", summary)


def main(keys: list[str]) -> None:
    configure_logging()
    random.seed(0)
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from memcomp.cli import _bench_runner

    runner = _bench_runner()
    for k in keys:
        log.info("=== %s ===", k)
        run_e5(runner) if k == "E5" else run_experiment(runner, k)


if __name__ == "__main__":
    main(sys.argv[1:] or ["E1", "E5", "E2", "E3", "E4"])
