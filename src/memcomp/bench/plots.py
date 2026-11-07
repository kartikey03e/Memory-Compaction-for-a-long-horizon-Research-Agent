"""P6 figures (matplotlib, Agg backend). Every figure shows cluster-bootstrap 95% CIs and n."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from memcomp.bench.stats import mean_ci  # noqa: E402

ORDER = ["truncation", "naive_summary", "M-I", "M-II", "M-III", "M-IV", "uncompacted", "full_history"]
STYLE = {"M-IV": dict(lw=2.6, color="#d1495b"), "M-III": dict(color="#00798c"), "M-II": dict(color="#edae49"),
         "M-I": dict(color="#66a182"), "naive_summary": dict(color="#8d6a9f"), "truncation": dict(color="#555555"),
         "uncompacted": dict(color="#999999", ls="--"), "full_history": dict(color="#bbbbbb", ls=":")}


def budget_curve(df: pd.DataFrame, metric: str, x: str, title: str, path: Path, fixed: dict) -> Path:
    sub = df.copy()
    for k, v in fixed.items():
        sub = sub[sub[k] == v]
    xs = sorted(v for v in sub[x].unique() if v != -1)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for m in [m for m in ORDER if m in set(sub["method"])]:
        g = sub[sub["method"] == m]
        if (g[x] == -1).all():  # reference ignoring this budget: horizontal band
            r = mean_ci(g, metric, ["method"]).iloc[0]
            ax.axhline(r["mean"], label=f"{m} (ignores {x})", **STYLE.get(m, {}))
            continue
        t = mean_ci(g, metric, [x]).sort_values(x)
        ax.plot(t[x], t["mean"], marker="o", label=m, **STYLE.get(m, {}))
        ax.fill_between(t[x], t["ci_low"], t["ci_high"], alpha=0.12, color=STYLE.get(m, {}).get("color"))
    ax.set_xscale("log")
    ax.set_xticks(xs, [str(v) for v in xs])
    ax.set_xticks([], minor=True)
    ax.set_xlabel(x.replace("budget_b", "storage budget B (tokens)").replace("budget_r", "retrieval budget R (tokens)"))
    ax.set_ylabel(metric)
    ax.set_ylim(-0.02, 1.02)
    n = sub["instance_id"].nunique()
    ax.set_title(f"{title}  (n={n} instances, 95% cluster-bootstrap CI)", fontsize=10)
    ax.legend(fontsize=7, ncol=2, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def ablation_bars(df: pd.DataFrame, metric: str, path: Path, title: str) -> Path:
    t = mean_ci(df, metric, ["method"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    colors = ["#d1495b" if m == "M-IV" else "#7a7a7a" for m in t["method"]]
    ax.barh(t["method"], t["mean"], xerr=[t["mean"] - t["ci_low"], t["ci_high"] - t["mean"]], color=colors,
            capsize=3)
    ax.set_xlim(0, 1)
    ax.set_xlabel(metric)
    ax.set_title(f"{title}  (n={df['instance_id'].nunique()} instances)", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def qtype_heatmap(df: pd.DataFrame, metric: str, path: Path, title: str) -> Path:
    piv = df.groupby(["method", "qtype"])[metric].apply(lambda s: s.astype(float).mean()).unstack()
    piv = piv.reindex([m for m in ORDER if m in piv.index])
    fig, ax = plt.subplots(figsize=(1.0 + 0.75 * piv.shape[1], 0.5 + 0.42 * piv.shape[0]))
    im = ax.imshow(piv.to_numpy(dtype=float), vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(piv.shape[0]), piv.index, fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v < 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.03)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
