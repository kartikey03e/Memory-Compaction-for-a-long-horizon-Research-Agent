"""P7b analysis, as pre-registered in docs/P7b_preregistration.md.

Reads experiment ids from data/results/p7b_manifest.json (void runs are never read) and writes tables
and figures to docs/p7b_results/. Nothing here changes the data.

Usage:  .venv/bin/python scripts/analyze_p7b.py
        .venv/bin/python scripts/analyze_p7b.py --dry-run DIR OUT   # check the code on a dev run only
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from memcomp.bench import plots
from memcomp.bench.report import load_rows
from memcomp.bench.stats import equivalence_bootstrap, holm, mean_ci, paired_cluster_bootstrap
from memcomp.config import PROJECT_ROOT

RESULTS = PROJECT_ROOT / "data" / "results"
OUT = PROJECT_ROOT / "docs" / "p7b_results"
DATED, TARGET, PLAIN, NAIVE_DATED = "M-II@compact_dated", "M-IV2", "M-II", "M-II@dated"
METHODS = [DATED, TARGET, NAIVE_DATED, PLAIN, "M-III", "naive_summary"]
BUDGETS_B = [150, 400, 1000]
R = 400
MARGIN = 0.05
ALPHA = 0.05
N_BOOT, SEED = 10000, 0


def load(d: Path) -> pd.DataFrame:
    df = load_rows(d)
    for c in ("correct_det", "abstained", "stale"):
        if c in df:
            df[c] = df[c].map(lambda v: None if v is None or (isinstance(v, float) and pd.isna(v)) else float(v))
    return df


def diff_family(df, metric, pairs, budgets) -> pd.DataFrame:
    t = pd.DataFrame([c.__dict__ for b in budgets for a, x in pairs
                      if (c := paired_cluster_bootstrap(df, metric, a, x, b, R, N_BOOT, SEED)) is not None])
    if len(t):
        t["p_holm"] = holm(t["p"].tolist())
        t["significant"] = t["p_holm"] < ALPHA
    return t


def verdict(row_d, row_e) -> str:
    """Pre-registered reading of one budget (docs/P7b_preregistration.md, 'Interpretation')."""
    if row_e["equivalent"]:
        return "equivalent"
    if row_d["significant"]:
        return "M-IV' better" if row_d["diff"] > 0 else f"{DATED} better"
    return "inconclusive"


def analyse(e1: pd.DataFrame, out_dir: Path, ids: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    out: dict = {"experiments": ids, "margin": MARGIN}

    # ---- primary P1: difference M-IV' - M-II@dated (two-sided, Holm over 3) -------------------
    p1 = diff_family(e1, "correct_det", [(TARGET, DATED)], BUDGETS_B)
    # ---- primary P2: equivalence within +/- MARGIN (bootstrap TOST, Holm over 3) --------------
    p2 = pd.DataFrame([equivalence_bootstrap(e1, "correct_det", TARGET, DATED, b, R, MARGIN, N_BOOT, SEED)
                       for b in BUDGETS_B])
    p2["p_tost_holm"] = holm(p2["p_tost"].tolist())
    p2["equivalent"] = p2["p_tost_holm"] < ALPHA
    p1.round(4).to_csv(out_dir / "p1_difference.csv", index=False)
    p2.round(4).to_csv(out_dir / "p2_equivalence.csv", index=False)
    out["p1"], out["p2"] = p1.round(4).to_dict("records"), p2.round(4).to_dict("records")
    out["verdicts"] = {int(b): verdict(p1.iloc[i], p2.iloc[i]) for i, b in enumerate(BUDGETS_B)}

    # ---- secondary S1: decomposition M-II -> +dates -> +compact rendering (Holm over 6), and the
    #      effect of dates on temporal questions only (Holm over 3) ------------------------------
    s1 = diff_family(e1, "correct_det", [(NAIVE_DATED, PLAIN), (DATED, NAIVE_DATED)], BUDGETS_B)
    s1t = diff_family(e1[e1["qtype"] == "temporal"], "correct_det", [(NAIVE_DATED, PLAIN)], BUDGETS_B)
    s1.insert(0, "subset", "all")
    s1t.insert(0, "subset", "temporal only")
    s1 = pd.concat([s1, s1t])
    s1.round(4).to_csv(out_dir / "s1_dates_effect.csv", index=False)
    out["s1"] = s1.round(4).to_dict("records")

    # ---- secondary S2: M-II@dated vs the other baselines (Holm over 6) ------------------------
    s2 = diff_family(e1, "correct_det", [(DATED, "M-III"), (DATED, "naive_summary")], BUDGETS_B)
    s2.round(4).to_csv(out_dir / "s2_dated_vs_others.csv", index=False)
    out["s2"] = s2.round(4).to_dict("records")

    # ---- descriptive + exploratory --------------------------------------------------------
    desc = []
    for metric in ("correct_det", "retention", "stale", "abstained", "stored_tokens", "context_tokens"):
        t = mean_ci(e1, metric, ["method", "budget_b"], n_boot=2000, seed=SEED)
        t.insert(0, "metric", metric)
        desc.append(t)
    pd.concat(desc).round(4).to_csv(out_dir / "e1_descriptive.csv", index=False)
    for b in BUDGETS_B:
        sub = e1[e1["budget_b"] == b]
        tab = sub.groupby(["qtype", "method"])["correct_det"].mean().unstack()
        tab[[m for m in METHODS if m in tab.columns]].round(4).to_csv(out_dir / f"qtype_B{b}.csv")
        plots.qtype_heatmap(sub, "correct_det", out_dir / f"fig_qtype_B{b}.png", f"P7b accuracy by question type, B={b}")
    plots.budget_curve(e1, "correct_det", "budget_b", f"P7b RMB accuracy vs B (R={R})", out_dir / "fig_acc_vs_B.png",
                       {"budget_r": R})

    (out_dir / "summary.json").write_text(json.dumps(out, indent=2, default=float))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", nargs=2, metavar=("RUN_DIR", "OUT_DIR"))
    a = ap.parse_args()
    if a.dry_run:
        run, od = map(Path, a.dry_run)
        assert "dev_runs" in str(run), "dry runs are for dev data only"
        out = analyse(load(run), od, {"E1": run.name, "dry_run": True})
    else:
        man = json.loads((RESULTS / "p7b_manifest.json").read_text())
        void = set(man.get("void", {}).values())
        assert man["E1"] not in void, "a void run is listed as an analysis run"
        e1 = load(RESULTS / man["E1"])
        assert set(e1["instance_id"].str.extract(r"seed(\d+)$")[0].astype(int)) <= set(range(140, 160))
        out = analyse(e1, OUT, {"E1": man["E1"], "void_excluded": sorted(void)})
    print("verdicts:", out["verdicts"])


if __name__ == "__main__":
    main()
