"""P7b experiment driver (design pre-registered in docs/P7b_preregistration.md).

Fresh RMB test seeds 140-159 (never used before P7b). Runs E1, resumable: experiment ids
are stored in data/results/p7b_manifest.json and an interrupted run continues where it stopped.

Usage:  .venv/bin/python scripts/run_p7b.py [E1]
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
MANIFEST = RESULTS / "p7b_manifest.json"
METHODS = ["M-II@compact_dated", "M-IV2", "M-II@dated", "M-II", "M-III", "naive_summary"]
TEST_SEEDS = list(range(140, 160))  # fresh; dev 0-19, P6 100-119, P7a 120-139 already used
log = get_logger("p7b")

EXPERIMENTS = {
    "E1": lambda: ([generate(s) for s in TEST_SEEDS], RunConfig(
        name="P7b-E1-dated-baseline", methods=METHODS, budgets_b=[150, 400, 1000], budgets_r=[400],
        extract_assistant=False, notes="Primary: M-II@compact_dated vs M-IV' on fresh RMB seeds 140-159, R=400, det scoring")),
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
    main(sys.argv[1:] or ["E1"])
