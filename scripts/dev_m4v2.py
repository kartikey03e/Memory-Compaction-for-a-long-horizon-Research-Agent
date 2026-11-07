"""Development runs for M-IV' (M-IV2). DEV SEEDS ONLY (0-19); results go to data/dev_runs/.

These runs choose M-IV2's configuration before a new pre-registration. They are not confirmatory
and are never pooled with P6 or later test-seed results.

Usage:  .venv/bin/python scripts/dev_m4v2.py [seed_from seed_to]
"""
from __future__ import annotations

import sys

from memcomp.bench.report import write_report
from memcomp.bench.rmb import generate
from memcomp.bench.runner import RunConfig, Runner
from memcomp.config import PROJECT_ROOT
from memcomp.logging_setup import configure_logging, get_logger

# Round 1 (seeds 0-9, B 150/400, exp_59992c0db018) ran, under the names in use then:
#   M-II, naive_summary, M-IV, M-IV2 (relations on), M-IV2@no_relations, M-IV2@no_attr_pairs,
#   M-IV2@hard_contradictions.  It selected relations=False as M-IV2's default.
# Round 2 (seeds 10-19): held-out dev check of the chosen configuration against every P6 baseline.
METHODS = ["truncation", "naive_summary", "M-I", "M-II", "M-III", "M-IV2", "M-IV2@with_relations"]
BUDGETS = [150, 400, 1000]
log = get_logger("dev_m4v2")


def main(a: int = 0, b: int = 9) -> None:
    if not (0 <= a <= b <= 19):
        sys.exit("dev seeds only: 0-19")
    configure_logging()
    from memcomp.cli import _bench_runner

    base = _bench_runner()
    runner = Runner(base.mctx, out_root=PROJECT_ROOT / "data" / "dev_runs")
    cfg = RunConfig(name=f"DEV-M4v2-seeds{a}-{b}", methods=METHODS, budgets_b=BUDGETS, budgets_r=[400],
                    extract_assistant=False, notes="Development only (M-IV' design selection); not confirmatory")
    exp_id, out = runner.run([generate(s) for s in range(a, b + 1)], cfg)
    write_report(out)
    log.info("dev run %s done -> %s", exp_id, out)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:3])) if len(sys.argv) > 2 else main()
