"""P7a analysis, as pre-registered in docs/P7a_preregistration.md.

Reads experiment ids from data/results/p7a_manifest.json (void runs are never read) and writes tables
and figures to docs/p7a_results/. Nothing here changes the data.

Usage:  .venv/bin/python scripts/analyze_p7a.py
        .venv/bin/python scripts/analyze_p7a.py --dry-run DIR OUT   # check the code on a dev run only
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from memcomp.bench import plots
from memcomp.bench.report import load_rows
from memcomp.bench.stats import family, holm, mean_ci, paired_cluster_bootstrap
from memcomp.config import PROJECT_ROOT

RESULTS = PROJECT_ROOT / "data" / "results"
OUT = PROJECT_ROOT / "docs" / "p7a_results"
BASELINES = ["truncation", "naive_summary", "M-I", "M-II", "M-III"]
TARGET = "M-IV2"
METHODS = BASELINES + [TARGET, "M-IV2@with_relations", "M-IV", "uncompacted", "full_history"]
BUDGETS_B = [150, 400, 1000]
R = 400
N_BOOT, SEED = 10000, 0


def load(d: Path) -> pd.DataFrame:
    df = load_rows(d)
    for c in ("correct_det", "abstained", "stale"):
        if c in df:
            df[c] = df[c].map(lambda v: None if v is None or (isinstance(v, float) and pd.isna(v)) else float(v))
    return df


def comps(df, metric, pairs, budgets) -> pd.DataFrame:
    rows = [c.__dict__ for b in budgets for a, x in pairs
            if (c := paired_cluster_bootstrap(df, metric, a, x, b, R, N_BOOT, SEED)) is not None]
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = holm(t["p"].tolist())
    return t


def r4(t):
    return t.round(4)


def analyse(e1: pd.DataFrame, s2: pd.DataFrame | None, out_dir: Path, ids: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    out: dict = {"experiments": ids}
    have = set(e1["method"])

    # ---- H1' (confirmatory): 15 comparisons, Holm --------------------------------------------
    h1 = family(e1, "correct_det", TARGET, BASELINES, BUDGETS_B, R, N_BOOT, SEED)
    h1["reject_H0_holm_0.05"] = h1["p_holm"] < 0.05
    h1["favours_target"] = h1["reject_H0_holm_0.05"] & (h1["diff"] > 0)
    r4(h1).to_csv(out_dir / "h1_family.csv", index=False)
    out["h1"] = r4(h1).to_dict("records")
    out["h1_supported"] = bool(len(h1) == 15 and h1["favours_target"].all())
    out["h1_counts"] = {"favour": int(h1["favours_target"].sum()),
                        "against": int((h1["reject_H0_holm_0.05"] & (h1["diff"] < 0)).sum()),
                        "ns": int((~h1["reject_H0_holm_0.05"]).sum())}

    # ---- descriptive --------------------------------------------------------------------------
    desc = []
    for metric in ("correct_det", "retention", "stale", "evidence_recall_context", "abstained",
                   "stored_tokens", "context_tokens", "build_seconds"):
        t = mean_ci(e1, metric, ["method", "budget_b"], n_boot=2000, seed=SEED)
        t.insert(0, "metric", metric)
        desc.append(t)
    r4(pd.concat(desc)).to_csv(out_dir / "e1_descriptive.csv", index=False)

    # ---- S1: relation-graph contribution ------------------------------------------------------
    if "M-IV2@with_relations" in have:
        s1 = comps(e1, "correct_det", [(TARGET, "M-IV2@with_relations")], BUDGETS_B)
        r4(s1).to_csv(out_dir / "s1_relations.csv", index=False)
        out["s1"] = r4(s1).to_dict("records")

    # ---- S2: rendering contribution (S2 rows paired with E1 M-IV2 rows, B=400, seeds 120-129) ----
    if s2 is not None and len(s2):
        seeds10 = set(s2["instance_id"])
        base = e1[(e1["method"] == TARGET) & e1["instance_id"].isin(seeds10)]
        s2c = comps(pd.concat([s2, base], ignore_index=True), "correct_det", [(TARGET, "M-IV2@m4_render")], [400])
        r4(s2c).to_csv(out_dir / "s2_rendering.csv", index=False)
        out["s2"] = r4(s2c).to_dict("records")

    # ---- other metrics (secondary, Holm within each metric family) ---------------------------
    sec = []
    for metric in ("retention", "stale", "evidence_recall_context"):
        t = comps(e1, metric, [(TARGET, b) for b in BASELINES], BUDGETS_B)
        t.insert(0, "family", f"secondary: {metric}")
        sec.append(t)
    sec = pd.concat(sec)
    r4(sec).to_csv(out_dir / "secondary_metrics.csv", index=False)
    out["secondary"] = r4(sec).to_dict("records")

    # ---- references (no tests) ---------------------------------------------------------------
    refs = [m for m in ("M-IV", "uncompacted", "full_history") if m in have]
    ref = e1[e1["method"].isin(refs + [TARGET])].groupby(["method", "budget_b"])["correct_det"].mean()
    out["references"] = {f"{m}|{b}": round(float(v), 4) for (m, b), v in ref.items()}

    # ---- exploratory: question types, temporal-free family ------------------------------------
    for b in BUDGETS_B:
        sub = e1[e1["budget_b"].isin([b, -1])]
        tab = sub.groupby(["qtype", "method"])["correct_det"].mean().unstack()
        r4(tab[[m for m in METHODS if m in tab.columns]]).to_csv(out_dir / f"qtype_B{b}.csv")
        plots.qtype_heatmap(sub, "correct_det", out_dir / f"fig_qtype_B{b}.png",
                            f"P7a accuracy by question type, B={b}, R={R} (references ignore B)")
    nt = family(e1[e1["qtype"] != "temporal"], "correct_det", TARGET, BASELINES, BUDGETS_B, R, N_BOOT, SEED)
    r4(nt).to_csv(out_dir / "exploratory_no_temporal.csv", index=False)
    out["exploratory_no_temporal"] = r4(nt).to_dict("records")

    plots.budget_curve(e1, "correct_det", "budget_b", f"P7a RMB accuracy vs B (R={R})",
                       out_dir / "fig_acc_vs_B.png", {"budget_r": R})
    plots.budget_curve(e1, "retention", "budget_b", "P7a retention of critical facts vs B",
                       out_dir / "fig_retention_vs_B.png", {"budget_r": R})

    (out_dir / "summary.json").write_text(json.dumps(out, indent=2, default=float))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", nargs=2, metavar=("RUN_DIR", "OUT_DIR"))
    a = ap.parse_args()
    if a.dry_run:
        run, od = map(Path, a.dry_run)
        assert "dev_runs" in str(run), "dry runs are for dev data only"
        out = analyse(load(run), None, od, {"E1": run.name, "dry_run": True})
    else:
        man = json.loads((RESULTS / "p7a_manifest.json").read_text())
        void = set(man.get("void", {}).values())
        ids = {k: man[k] for k in ("E1", "S2") if k in man}
        assert not void & set(ids.values()), "a void run is listed as an analysis run"
        e1 = load(RESULTS / ids["E1"])
        assert set(e1["instance_id"].str.extract(r"seed(\d+)$")[0].astype(int)) <= set(range(120, 140))
        s2 = load(RESULTS / ids["S2"]) if "S2" in ids else None
        out = analyse(e1, s2, OUT, ids | {"void_excluded": sorted(void)})
    print("H1' supported:", out["h1_supported"], out["h1_counts"])


if __name__ == "__main__":
    main()
