"""Figures 2-4 of the paper, drawn only from the committed analysis outputs in docs/p*_results/.

    .venv/bin/python scripts/paper_figures.py            # writes docs/paper_figures/
    .venv/bin/python scripts/paper_figures.py OUT_DIR

Fig. 2  fig2_accuracy.png     accuracy vs storage budget B, (a) P6 and (b) P7a, with 95% cluster-bootstrap bands
                              <- docs/p6_results/e1_descriptive.csv, docs/p7a_results/e1_descriptive.csv
Fig. 3  fig3_effects.png      change in accuracy from single design changes, 95% CIs
                              <- docs/p7a_results/s1_relations.csv, docs/p7a_results/s2_rendering.csv,
                                 docs/p7b_results/s1_dates_effect.csv
Fig. 4  fig4_equivalence.png  P7b difference test (95% CI) and TOST (90% CI) against the +-0.05 margin
                              <- docs/p7b_results/p1_difference.csv, docs/p7b_results/p2_equivalence.csv

Fig. 1 (architecture) is drawn by scripts/architecture_diagram.py.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "paper_figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
                     "savefig.dpi": 300})
W = 3.45  # IEEE column width in inches

STYLE = {  # method -> (label, colour, marker, linestyle, emphasised)
    "M-I": ("M-I (vector)", "#6c8ebf", "s", "-", False),
    "M-II": ("M-II (typed flat)", "#1f3a93", "o", "-", False),
    "M-III": ("M-III (hierarchical)", "#7b5ea7", "^", "-", False),
    "M-IV": ("M-IV (graph)", "#c0392b", "D", "-", True),
    "M-IV2": ("M-IV′ (redesign)", "#e67e22", "P", "-", True),
    "naive_summary": ("Naive summary", "#7f8c8d", "v", "--", False),
    "truncation": ("Truncation", "#b0b0b0", "x", ":", False),
}


def acc_panel(ax, csv, methods, title):
    d = pd.read_csv(csv)
    d = d[(d.metric == "correct_det") & (d.budget_b > 0)]
    xs = {150: 0, 400: 1, 1000: 2}
    for m in methods:
        r = d[d.method == m].sort_values("budget_b")
        if not len(r):
            continue
        lab, c, mk, ls, emph = STYLE[m]
        x = [xs[b] for b in r.budget_b]
        ax.fill_between(x, r.ci_low, r.ci_high, color=c, alpha=0.12, lw=0)
        ax.plot(x, r["mean"], ls=ls, marker=mk, color=c, ms=4.5 if emph else 3.5,
                lw=1.8 if emph else 1.0, label=lab, zorder=3 if emph else 2)
    ref = pd.read_csv(csv)
    ref = ref[(ref.metric == "correct_det") & (ref.method == "uncompacted")]
    if len(ref):
        ax.axhline(ref["mean"].iloc[0], color="#555", lw=0.7, ls=(0, (4, 2)), zorder=1)
        ax.text(2.02, ref["mean"].iloc[0] + 0.015, "uncompacted", fontsize=6, color="#555", ha="right")
    ax.set_xticks([0, 1, 2], ["150", "400", "1000"])
    ax.set_xlim(-0.15, 2.15)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Accuracy")
    ax.set_title(title, loc="left", fontsize=8)
    ax.grid(axis="y", lw=0.3, alpha=0.6)


# ---------------------------------------------------------------- Fig. 2: accuracy vs B (P6 and P7a)
fig, axes = plt.subplots(2, 1, figsize=(W, 4.3), sharex=True)
acc_panel(axes[0], ROOT / "docs/p6_results/e1_descriptive.csv",
          ["truncation", "naive_summary", "M-I", "M-II", "M-III", "M-IV"], "(a) P6, test seeds 100–119")
acc_panel(axes[1], ROOT / "docs/p7a_results/e1_descriptive.csv",
          ["truncation", "naive_summary", "M-I", "M-II", "M-III", "M-IV", "M-IV2"], "(b) P7a, test seeds 120–139")
axes[1].set_xlabel("Storage budget B (Qwen tokens)")
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.005), columnspacing=0.9,
           handlelength=1.8)
fig.tight_layout(rect=(0, 0.10, 1, 1))
fig.savefig(OUT / "fig2_accuracy.png")
plt.close(fig)

# ---------------------------------------------------------------- Fig. 3: component effects (forest plot)
s1 = pd.read_csv(ROOT / "docs/p7a_results/s1_relations.csv")
s2 = pd.read_csv(ROOT / "docs/p7a_results/s2_rendering.csv")
dt = pd.read_csv(ROOT / "docs/p7b_results/s1_dates_effect.csv")
dt = dt[dt.subset == "all"]
rows = []
for _, r in s1.iterrows():
    rows.append(("Remove relation labels (M-IV′, P7a)", r.budget_b, r["diff"], r.ci_low, r.ci_high, r.p_holm))
for _, r in s2.iterrows():
    rows.append(("Compact units vs M-IV renderer (P7a)", r.budget_b, r["diff"], r.ci_low, r.ci_high, r.p_holm))
for _, r in dt[dt.method_a == "M-II@dated"].iterrows():
    rows.append(("Add dates, verbose units (M-II, P7b)", r.budget_b, r["diff"], r.ci_low, r.ci_high, r.p_holm))
for _, r in dt[dt.method_a == "M-II@compact_dated"].iterrows():
    rows.append(("Compact units for dated M-II (P7b)", r.budget_b, r["diff"], r.ci_low, r.ci_high, r.p_holm))
eff = pd.DataFrame(rows, columns=["group", "B", "diff", "lo", "hi", "p"])
fig, ax = plt.subplots(figsize=(W, 3.0))
y, ticks, labels, heads = 0, [], [], []
for g in dict.fromkeys(eff.group):
    heads.append((y, g))
    y -= 0.85
    for _, r in eff[eff.group == g].sort_values("B").iterrows():
        sig = r.p < 0.05
        c = ("#1f3a93" if r["diff"] > 0 else "#c0392b") if sig else "#9a9a9a"
        ax.plot([r.lo, r.hi], [y, y], color=c, lw=1.4, solid_capstyle="round")
        ax.plot(r["diff"], y, "o", color=c, ms=4, mfc=c if sig else "white")
        val = r["diff"] if abs(r["diff"]) >= 5e-4 else 0.0
        ax.text(0.47, y, f"{val:+.3f}".replace("+0.000", "0.000"), va="center", ha="right", fontsize=6.5, color="#333")
        ticks.append(y)
        labels.append(f"B={int(r.B)}")
        y -= 0.75
    y -= 0.35
for yy, g in heads:
    ax.text(-0.193, yy, g, fontsize=7, fontweight="bold", va="center", ha="left",
            bbox=dict(fc="white", ec="none", pad=0.6), zorder=5)
ax.axvline(0, color="#444", lw=0.7)
ax.set_yticks(ticks, labels)
ax.set_ylim(y + 0.3, 0.6)
ax.set_xlim(-0.2, 0.48)
ax.set_xlabel("Change in accuracy (95% bootstrap CI); filled = Holm p < 0.05")
ax.grid(axis="x", lw=0.3, alpha=0.6)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "fig3_effects.png")
plt.close(fig)

# ---------------------------------------------------------------- Fig. 4: P7b equivalence test
p1 = pd.read_csv(ROOT / "docs/p7b_results/p1_difference.csv")
p2 = pd.read_csv(ROOT / "docs/p7b_results/p2_equivalence.csv")
m = float(p2.margin.iloc[0])
fig, ax = plt.subplots(figsize=(W, 1.6))
ax.axvspan(-m, m, color="#2f9e44", alpha=0.12, lw=0)
ax.axvline(0, color="#444", lw=0.7)
for i, (_, a) in enumerate(p1.sort_values("budget_b").iterrows()):
    b = p2[p2.budget_b == a.budget_b].iloc[0]
    yy = -i
    eq = bool(b.equivalent)
    c = "#2f9e44" if eq else "#1f3a93"
    ax.plot([a.ci_low, a.ci_high], [yy, yy], color=c, lw=1.0)
    ax.plot([b.ci90_low, b.ci90_high], [yy, yy], color=c, lw=5, alpha=0.35, solid_capstyle="round")
    ax.plot(a["diff"], yy, "o", color=c, ms=4)
    ax.text(0.125, yy, "equivalent" if eq else "inconclusive", va="center", fontsize=6.5, color=c)
ax.set_yticks([0, -1, -2], [f"B={b}" for b in sorted(p1.budget_b)])
ax.set_xlim(-0.13, 0.175)
ax.set_ylim(-2.6, 0.95)
ax.set_xlabel("M-IV′ − M-II@compact_dated (accuracy)")
ax.text(-m + 0.003, 0.62, f"margin ±{m:g}", ha="left", fontsize=6, color="#2f7a3a",
        bbox=dict(fc="white", ec="none", pad=0.5))
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "fig4_equivalence.png")
plt.close(fig)

print(f"wrote fig2_accuracy.png, fig3_effects.png, fig4_equivalence.png to {OUT}")
