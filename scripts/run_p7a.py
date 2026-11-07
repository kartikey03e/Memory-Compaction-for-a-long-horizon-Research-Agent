"""P7a experiment driver (design pre-registered in docs/P7a_preregistration.md).

Fresh RMB test seeds 120-139 (never used before P7a). Runs E1 then S2, each resumable: experiment ids
are stored in data/results/p7a_manifest.json and an interrupted run continues where it stopped.

Usage:  .venv/bin/python scripts/run_p7a.py [E1 S2]
"""
from __future__ import annotations

import json
import random
import sys
import time

from memcomp.bench.report import write_report
from memcomp.bench.rmb import generate
from memcomp.bench.runner import RunConfig, Runner
from memcomp.config import PROJECT_ROOT
from memcomp.logging_setup import configure_logging, get_logger

RESULTS = PROJECT_ROOT / "data" / "results"
MANIFEST = RESULTS / "p7a_manifest.json"
BASELINES = ["truncation", "naive_summary", "M-I", "M-II", "M-III"]
TARGET = "M-IV2"
E1_METHODS = BASELINES + [TARGET, "M-IV2@with_relations", "M-IV", "uncompacted", "full_history"]
TEST_SEEDS = list(range(120, 140))  # fresh; dev 0-19 used for M-IV' development, 100-119 used by P6
log = get_logger("p7a")

EXPERIMENTS = {
    "E1": lambda: ([generate(s) for s in TEST_SEEDS], RunConfig(
        name="P7a-E1-rmb-B-sweep", methods=E1_METHODS, budgets_b=[150, 400, 1000], budgets_r=[400],
        extract_assistant=False, notes="Primary: M-IV' on fresh RMB seeds 120-139, B sweep, R=400, det scoring")),
    "S2": lambda: ([generate(s) for s in TEST_SEEDS[:10]], RunConfig(
        name="P7a-S2-render-ablation", methods=["M-IV2@m4_render"], budgets_b=[400], budgets_r=[400],
        extract_assistant=False, notes="Secondary: M-IV' with M-IV's renderer (paired with E1 M-IV2 rows)")),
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
    if resume is None:  # register before running so a crash is resumable
        exp_id, out = runner.register(instances, cfg)
        man[key] = exp_id
        save_manifest(man)
        resume = out
    exp_id, out = runner.run(instances, cfg, resume_dir=resume)
    write_report(out)
    log.info("%s (%s) finished in %.1f h", key, exp_id, (time.time() - t0) / 3600)


def main(keys: list[str]) -> None:
    configure_logging()
    random.seed(0)
    from memcomp.cli import _bench_runner

    runner = _bench_runner()
    for k in keys:
        log.info("=== %s ===", k)
        run_experiment(runner, k)


if __name__ == "__main__":
    main(sys.argv[1:] or ["E1", "S2"])
