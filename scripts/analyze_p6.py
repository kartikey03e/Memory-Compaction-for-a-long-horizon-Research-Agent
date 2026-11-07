"""P6 analysis, as pre-registered in docs/P6_preregistration.md.

Reads the experiment ids from data/results/p6_manifest.json. Void runs are never read.
Writes tables (CSV + JSON) and figures to docs/p6_results/. Nothing here changes the data.

Usage:  .venv/bin/python scripts/analyze_p6.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from memcomp.bench import plots
from memcomp.bench.report import load_rows
from memcomp.bench.stats import cohen_kappa, family, holm, mean_ci, paired_cluster_bootstrap
from memcomp.config import PROJECT_ROOT

RESULTS = PROJECT_ROOT / "data" / "results"
OUT = PROJECT_ROOT / "docs" / "p6_results"
BASELINES = ["truncation", "naive_summary", "M-I", "M-II", "M-III"]
METHODS = BASELINES + ["M-IV", "uncompacted", "full_history"]
BUDGETS_B = [150, 400, 1000]
N_BOOT, SEED = 10000, 0


def load(exp_id: str) -> pd.DataFrame:
    df = load_rows(RESULTS / exp_id)
    for c in ("correct_det", "judge_correct", "abstained", "stale"):
        if c in df:
            df[c] = df[c].map(lambda v: None if v is None or (isinstance(v, float) and pd.isna(v)) else float(v))
    return df


def secondary_family(df, metric, budgets, r, target="M-IV", baselines=BASELINES, budget_key="budget_b"):
    rows = []
    for b in budgets:
        for base in baselines:
            if budget_key == "budget_b":
                c = paired_cluster_bootstrap(df, metric, target, base, b, r, N_BOOT, SEED)
            else:  # R sweep: B fixed at 400, vary R
                c = paired_cluster_bootstrap(df, metric, target, base, 400, b, N_BOOT, SEED)
            if c is not None:
                rows.append(c.__dict__)
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = holm(t["p"].tolist())
    return t


def fmt(t: pd.DataFrame) -> pd.DataFrame:
    return t.round(4)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    man = json.loads((RESULTS / "p6_manifest.json").read_text())
    void = set(man.get("void", {}).values())
    ids = {k: man[k] for k in ("E1", "E2", "E3", "E4")}
    assert not void & set(ids.values()), "a void run is listed as an analysis run"
    e1, e2, e3, e4 = (load(ids[k]) for k in ("E1", "E2", "E3", "E4"))
    out: dict = {"experiments": ids, "void_excluded": sorted(void)}

    # ---- H1 (confirmatory) ------------------------------------------------------------------
    h1 = family(e1, "correct_det", "M-IV", BASELINES, BUDGETS_B, 400, N_BOOT, SEED)
    h1["reject_H0_holm_0.05"] = h1["p_holm"] < 0.05
    fmt(h1).to_csv(OUT / "h1_family.csv", index=False)
    out["h1"] = fmt(h1).to_dict("records")

    # ---- E1 descriptive table + secondary metrics --------------------------------------------
    desc = []
    for metric in ("correct_det", "retention", "stale", "evidence_recall_context", "abstained",
                   "stored_tokens", "context_tokens", "build_seconds"):
        t = mean_ci(e1, metric, ["method", "budget_b"], n_boot=2000, seed=SEED)
        t.insert(0, "metric", metric)
        desc.append(t)
    desc = pd.concat(desc)
    fmt(desc).to_csv(OUT / "e1_descriptive.csv", index=False)

    sec = []
    for metric in ("retention", "stale", "evidence_recall_context"):
        t = secondary_family(e1, metric, BUDGETS_B, 400)
        t.insert(0, "family", f"E1 secondary: {metric}")
        sec.append(t)
    sec = pd.concat(sec)
    fmt(sec).to_csv(OUT / "e1_secondary.csv", index=False)
    out["e1_secondary"] = fmt(sec).to_dict("records")

    # reference methods (ignore B), not in H1
    ref = []
    for b in BUDGETS_B:
        for refm in ("uncompacted", "full_history"):
            c = paired_cluster_bootstrap(e1, "correct_det", "M-IV", refm, b, 400, N_BOOT, SEED)
            ref.append(c.__dict__)
    ref = pd.DataFrame(ref)
    fmt(ref).to_csv(OUT / "e1_vs_references.csv", index=False)
    out["e1_vs_references"] = fmt(ref).to_dict("records")

    qt = e1[e1["budget_b"].isin([400, -1])]
    qt_tab = qt.groupby(["qtype", "method"])["correct_det"].mean().unstack()[
        [m for m in METHODS if m in set(qt["method"])]]
    fmt(qt_tab).to_csv(OUT / "e1_qtype_B400.csv")
    for b in BUDGETS_B:
        sub = e1[e1["budget_b"].isin([b, -1])]
        plots.qtype_heatmap(sub, "correct_det", OUT / f"fig_e1_qtype_B{b}.png",
                            f"E1 accuracy by question type, B={b}, R=400 (references ignore B)")

    plots.budget_curve(e1, "correct_det", "budget_b", "E1 RMB accuracy vs B (R=400)", OUT / "fig_e1_acc_vs_B.png",
                       {"budget_r": 400})
    plots.budget_curve(e1, "retention", "budget_b", "E1 retention of critical facts vs B",
                       OUT / "fig_e1_retention_vs_B.png", {"budget_r": 400})

    # ---- E2: R sweep (B=400, seeds 100-109); R=400 comes from E1 -----------------------------
    seeds10 = sorted(e2["instance_id"].unique())
    e1_r400 = e1[(e1["instance_id"].isin(seeds10)) & (e1["budget_b"].isin([400, -1]))]
    e2a = pd.concat([e2, e1_r400], ignore_index=True)
    e2a.loc[e2a["method"].isin(["uncompacted", "full_history"]), "budget_b"] = 400  # plot along R
    plots.budget_curve(e2a, "correct_det", "budget_r", "E2 RMB accuracy vs R (B=400)", OUT / "fig_e2_acc_vs_R.png",
                       {"budget_b": 400})
    e2d = mean_ci(e2a, "correct_det", ["method", "budget_r"], n_boot=2000, seed=SEED)
    fmt(e2d).to_csv(OUT / "e2_descriptive.csv", index=False)
    e2c = secondary_family(e2a, "correct_det", [150, 400, 800], None, budget_key="budget_r")
    fmt(e2c).to_csv(OUT / "e2_m4_vs_baselines.csv", index=False)
    out["e2"] = fmt(e2c).to_dict("records")

    # ---- E3: ablations (exploratory) ----------------------------------------------------------
    abl = []
    for m in sorted(set(e3["method"]) - {"M-IV"}):
        for metric in ("correct_det", "retention"):
            c = paired_cluster_bootstrap(e3, metric, m, "M-IV", 400, 400, N_BOOT, SEED)
            abl.append(c.__dict__)
    abl = pd.DataFrame(abl)
    fmt(abl).to_csv(OUT / "e3_ablations.csv", index=False)
    out["e3"] = fmt(abl).to_dict("records")
    plots.ablation_bars(e3, "correct_det", OUT / "fig_e3_ablations.png", "E3 M-IV ablations, B=400, R=400")
    # reproducibility: E3's full M-IV re-run vs E1's M-IV on the same 10 seeds
    k = ["instance_id", "question_id"]
    a = e3[e3["method"] == "M-IV"][k + ["correct_det", "stored_tokens"]]
    b = e1[(e1["method"] == "M-IV") & (e1["budget_b"] == 400) & e1["instance_id"].isin(seeds10)][
        k + ["correct_det", "stored_tokens"]]
    mm = a.merge(b, on=k, suffixes=("_e3", "_e1"))
    out["e3_rerun_reproducibility"] = {
        "n": len(mm), "same_correct": float((mm["correct_det_e3"] == mm["correct_det_e1"]).mean()),
        "same_stored_tokens": float((mm["stored_tokens_e3"] == mm["stored_tokens_e1"]).mean()),
        "acc_e3": float(mm["correct_det_e3"].mean()), "acc_e1": float(mm["correct_det_e1"].mean())}

    # ---- E4: LongMemEval (judge-scored) -------------------------------------------------------
    e4["ssa"] = e4["qtype"] == "single-session-assistant"
    e4d = []
    for label, sub in (("all 18", e4), ("excl. single-session-assistant (15)", e4[~e4["ssa"]]),
                       ("single-session-assistant (3)", e4[e4["ssa"]])):
        t = mean_ci(sub, "judge_correct", ["method"], n_boot=2000, seed=SEED)
        t.insert(0, "subset", label)
        e4d.append(t)
    e4d = pd.concat(e4d)
    fmt(e4d).to_csv(OUT / "e4_descriptive.csv", index=False)
    e4c = []
    for label, sub in (("all 18", e4), ("excl. SSA (15)", e4[~e4["ssa"]])):
        t = secondary_family(sub, "judge_correct", [1500], 600)
        t.insert(0, "subset", label)
        e4c.append(t)
    e4c = pd.concat(e4c)
    fmt(e4c).to_csv(OUT / "e4_m4_vs_baselines.csv", index=False)
    out["e4"] = fmt(e4c).to_dict("records")
    e4q = e4.pivot_table(index="qtype", columns="method", values="judge_correct", aggfunc="mean")[
        [m for m in METHODS if m in set(e4["method"])]]
    fmt(e4q).to_csv(OUT / "e4_qtype.csv")
    out["e4_tokens"] = fmt(e4.groupby("method")[["stored_tokens", "context_tokens"]].mean()).to_dict("index")

    # ---- E5: judge agreement ------------------------------------------------------------------
    j = [json.loads(l) for l in (RESULTS / f"{ids['E1']}_E5_judge_agreement.jsonl").read_text().splitlines()
         if l.strip()]
    jd = pd.DataFrame(j)
    out["e5"] = json.loads((RESULTS / f"{ids['E1']}_E5_summary.json").read_text())
    ok = jd.dropna(subset=["judge", "det"])
    out["e5"]["kappa_recomputed"] = cohen_kappa(ok["judge"].astype(bool).tolist(), ok["det"].astype(bool).tolist())
    out["e5"]["judge_yes_det_no"] = int((ok["judge"].astype(bool) & ~ok["det"].astype(bool)).sum())
    out["e5"]["judge_no_det_yes"] = int((~ok["judge"].astype(bool) & ok["det"].astype(bool)).sum())
    out["e5"]["det_acc"], out["e5"]["judge_acc"] = float(ok["det"].mean()), float(ok["judge"].mean())

    (OUT / "summary.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=1, default=float)[:200])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
