"""Statistical analysis for P6 (pre-registered in docs/P6_preregistration.md).

* Paired, cluster bootstrap: questions are nested in instances (one research project = one
  cluster), so instances are resampled with replacement and the per-instance mean
  difference (method A - method B on the SAME questions) is averaged. 95% percentile CI.
* Two-sided bootstrap p-value: 2 * min(P(diff <= 0), P(diff >= 0)) under resampling,
  floored at 1/n_boot and capped at 1 (identical arms give p = 1).
* Holm-Bonferroni correction over a pre-specified family of comparisons.
* Cohen's kappa for judge-vs-deterministic agreement.
Reference methods that ignore B (budget_b == -1) are compared at every B.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Comparison:
    metric: str
    method_a: str
    method_b: str
    budget_b: int
    budget_r: int
    n_instances: int
    n_questions: int
    mean_a: float
    mean_b: float
    diff: float
    ci_low: float
    ci_high: float
    p: float
    p_holm: float | None = None


def _at_budget(df: pd.DataFrame, method: str, b: int, r: int) -> pd.DataFrame:
    sub = df[(df["method"] == method) & (df["budget_r"] == r)]
    own = sub[sub["budget_b"] == b]
    return own if len(own) else sub[sub["budget_b"] == -1]  # reference methods ignore B


def paired_cluster_bootstrap(df: pd.DataFrame, metric: str, a: str, b: str, budget_b: int, budget_r: int,
                             n_boot: int = 10000, seed: int = 0) -> Comparison | None:
    da, db = _at_budget(df, a, budget_b, budget_r), _at_budget(df, b, budget_b, budget_r)
    key = ["instance_id", "question_id"]
    m = da[key + [metric]].merge(db[key + [metric]], on=key, suffixes=("_a", "_b"))
    m = m.dropna()
    if m.empty:
        return None
    m[f"{metric}_a"] = m[f"{metric}_a"].astype(float)
    m[f"{metric}_b"] = m[f"{metric}_b"].astype(float)
    per = m.groupby("instance_id").agg(a=(f"{metric}_a", "mean"), b=(f"{metric}_b", "mean"))
    d = (per["a"] - per["b"]).to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return Comparison(metric, a, b, budget_b, budget_r, len(d), len(m), float(per["a"].mean()),
                      float(per["b"].mean()), float(d.mean()), float(np.percentile(boots, 2.5)),
                      float(np.percentile(boots, 97.5)), min(1.0, max(float(p), 1.0 / n_boot)))


def equivalence_bootstrap(df: pd.DataFrame, metric: str, a: str, b: str, budget_b: int, budget_r: int,
                          margin: float, n_boot: int = 10000, seed: int = 0) -> dict | None:
    """Bootstrap TOST: is |mean(a - b)| < margin?  Same paired cluster resampling (and seed) as
    ``paired_cluster_bootstrap``. p_tost = max(P(diff >= margin), P(diff <= -margin)) under resampling,
    floored at 1/n_boot; equivalence is claimed when p_tost (after any correction) < alpha."""
    c = paired_cluster_bootstrap(df, metric, a, b, budget_b, budget_r, n_boot, seed)
    if c is None:
        return None
    da, db = _at_budget(df, a, budget_b, budget_r), _at_budget(df, b, budget_b, budget_r)
    key = ["instance_id", "question_id"]
    m = da[key + [metric]].merge(db[key + [metric]], on=key, suffixes=("_a", "_b")).dropna()
    per = m.groupby("instance_id").agg(a=(f"{metric}_a", "mean"), b=(f"{metric}_b", "mean"))
    d = (per["a"].astype(float) - per["b"].astype(float)).to_numpy()
    boots = d[np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    p_tost = max((boots >= margin).mean(), (boots <= -margin).mean())
    return {**c.__dict__, "margin": margin, "ci90_low": float(np.percentile(boots, 5)),
            "ci90_high": float(np.percentile(boots, 95)), "p_tost": max(float(p_tost), 1.0 / n_boot)}


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1)."""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def family(df: pd.DataFrame, metric: str, target: str, baselines: list[str], budgets_b: list[int], budget_r: int,
           n_boot: int = 10000, seed: int = 0) -> pd.DataFrame:
    comps = [c for b in budgets_b for base in baselines
             if (c := paired_cluster_bootstrap(df, metric, target, base, b, budget_r, n_boot, seed)) is not None]
    for c, ph in zip(comps, holm([c.p for c in comps])):
        c.p_holm = ph
    return pd.DataFrame([c.__dict__ for c in comps])


def mean_ci(df: pd.DataFrame, metric: str, by: list[str], n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Mean of ``metric`` with a cluster-bootstrap 95% CI (over instances) per group."""
    out = []
    rng = np.random.default_rng(seed)
    for keys, g in df.dropna(subset=[metric]).groupby(by):
        per = g.groupby("instance_id")[metric].apply(lambda s: s.astype(float).mean()).to_numpy()
        boots = per[rng.integers(0, len(per), size=(n_boot, len(per)))].mean(axis=1)
        keys = keys if isinstance(keys, tuple) else (keys,)
        out.append({**dict(zip(by, keys)), "mean": per.mean(), "ci_low": np.percentile(boots, 2.5),
                    "ci_high": np.percentile(boots, 97.5), "n_instances": len(per), "n_questions": len(g)})
    return pd.DataFrame(out)


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    a_, b_ = np.asarray(a, bool), np.asarray(b, bool)
    po = (a_ == b_).mean()
    pe = a_.mean() * b_.mean() + (1 - a_.mean()) * (1 - b_.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0
