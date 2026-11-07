"""P7b development check (DEV SEEDS 0-19 ONLY; results in data/dev_runs/).

Checks that M-II@dated works as intended before P7b is pre-registered. Nothing is tuned: M-II@dated is
M-II plus the earliest-evidence date in M-IV2's display format. Not confirmatory, never pooled.

Usage:  .venv/bin/python scripts/dev_p7b.py [seed_from seed_to [round]]
"""
from __future__ import annotations

import sys

from memcomp.bench.report import write_report
from memcomp.bench.rmb import generate
from memcomp.bench.runner import RunConfig, Runner
from memcomp.config import PROJECT_ROOT
from memcomp.logging_setup import configure_logging, get_logger

# Round 1 (exp_7e97ad7dd024): M-II, M-II@dated, M-IV2, M-III. Round 2 adds M-II@compact_dated (same seeds).
METHODS = ["M-II", "M-II@dated", "M-IV2", "M-III"]
METHODS_R2 = ["M-II@compact_dated"]
log = get_logger("dev_p7b")


def main(a: int = 0, b: int = 19, rnd: int = 2) -> None:
    if not (0 <= a <= b <= 19):
        sys.exit("dev seeds only: 0-19")
    configure_logging()
    from memcomp.cli import _bench_runner

    base = _bench_runner()
    runner = Runner(base.mctx, out_root=PROJECT_ROOT / "data" / "dev_runs")
    cfg = RunConfig(name=f"DEV-P7b-r{rnd}-seeds{a}-{b}", methods=METHODS if rnd == 1 else METHODS_R2, budgets_b=[150, 400, 1000], budgets_r=[400],
                    extract_assistant=False, notes="Development only (P7b sanity check); not confirmatory")
    exp_id, out = runner.run([generate(s) for s in range(a, b + 1)], cfg)
    write_report(out)
    log.info("dev run %s done -> %s", exp_id, out)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:4])) if len(sys.argv) > 2 else main()
