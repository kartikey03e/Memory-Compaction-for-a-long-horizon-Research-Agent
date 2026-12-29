"""Experiment outputs for the dashboard, read from what the evaluation framework wrote.

* ``data/results/<exp>/``: ``config.json``, ``summary.csv`` and ``summary_by_qtype.csv`` (from
  ``memcomp.bench.report``), ``builds.jsonl`` and ``results.jsonl`` (from the runner)
* ``data/results/p*_manifest.json``: which experiment is which pre-registered run, and which are void
* ``docs/p*_results/*.csv``: the pre-registered statistical analyses

Nothing is computed that the files do not support; a metric the runner never recorded is
reported as missing rather than estimated.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pandas as pd

from memcomp.config import PROJECT_ROOT

RESULTS_DIR = Path(os.environ.get("MEMCOMP_RESULTS_DIR") or PROJECT_ROOT / "data" / "results")  # set by the hosted demo
DOCS_DIR = PROJECT_ROOT / "docs"

# Display names; the stored method ids are kept everywhere else.
DISPLAY = {"M-IV2": "M-IV′", "M-IV2@with_relations": "M-IV′ + relations", "M-IV2@m4_render": "M-IV′ with M-IV renderer"}
CORE = ["M-I", "M-II", "M-III", "M-IV"]

METRICS = {
    "acc_det": ("Task completion (accuracy)", "Share of long-horizon questions answered correctly (deterministic key scorer)."),
    "retention": ("Fact retention", "Share of research-critical facts present in the stored memory."),
    "ev_recall_ctx": ("Provenance: evidence recall in context", "Share of gold evidence sessions reached by the retrieved context."),
    "ev_retained": ("Provenance: evidence retained", "Share of gold evidence sessions still linked from stored memory."),
    "stale_rate": ("Stale-memory rate", "Share of value questions answered with an outdated value (lower is better)."),
    "compression": ("Compression ratio", "Stored tokens ÷ stored tokens of the uncompacted version of the same scopes."),
    "build_seconds": ("Compaction cost (s)", "Mean wall-clock seconds to build one version (from builds.jsonl)."),
    "answer_seconds": ("Answer latency (s)", "Mean seconds for retrieval + Qwen answer per question. Retrieval alone is not recorded."),
    "stored_tok": ("Stored tokens", "Mean tokens the version keeps (≤ B)."),
}
LOWER_IS_BETTER = {"stale_rate", "compression", "build_seconds", "answer_seconds", "stored_tok"}


def display(method: str) -> str:
    return DISPLAY.get(method, method)


@dataclass
class Experiment:
    exp_id: str
    name: str
    path: Path
    methods: list[str]
    budgets_b: list[int]
    budgets_r: list[int]
    instances: int
    role: str = ""  # e.g. "P6 E1", "void (P6 E1_attempt1)"
    git: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        tag = f" · {self.role}" if self.role else ""
        return f"{self.name}{tag} ({self.exp_id})"


def _roles() -> dict[str, str]:
    roles: dict[str, str] = {}
    for f in sorted(RESULTS_DIR.glob("p*_manifest.json")):
        s0 = f.stem.split("_")[0]
        study = s0[:1].upper() + s0[1:]
        try:
            data = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for k, v in data.items():
            if k == "void" and isinstance(v, dict):
                for kk, vv in v.items():
                    roles[vv] = f"void ({study} {kk})"
            elif isinstance(v, str):
                roles.setdefault(v, f"{study} {k}")
    return roles


def list_experiments() -> list[Experiment]:
    if not RESULTS_DIR.exists():
        return []
    roles = _roles()
    out = []
    for d in sorted(p for p in RESULTS_DIR.iterdir() if p.is_dir() and (p / "config.json").exists()):
        try:
            c = json.loads((d / "config.json").read_text())
        except (OSError, json.JSONDecodeError):
            continue
        run = c.get("run", {})
        out.append(Experiment(d.name, run.get("name", d.name), d, list(run.get("methods", [])),
                              list(run.get("budgets_b", [])), list(run.get("budgets_r", [])),
                              len(c.get("instances", []) or []), roles.get(d.name, ""), c.get("git", {})))
    order = {"P6": 0, "P7a": 1, "P7b": 2}
    out.sort(key=lambda e: (e.role.startswith("void") or not e.role, order.get(e.role.split(" ")[0], 9), e.role, e.name))
    return out


@lru_cache(maxsize=32)
def _read_csv(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


def read_csv(path: Path) -> pd.DataFrame | None:
    return _read_csv(str(path), path.stat().st_mtime).copy() if path.exists() else None


@lru_cache(maxsize=16)
def _jsonl_means(path: str, mtime: float, key: str, by: tuple[str, ...]) -> pd.DataFrame:
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if key in r and r.get(key) is not None:
                rows.append({**{b: r.get(b) for b in by}, key: r[key]})
    df = pd.DataFrame(rows)
    return df.groupby(list(by), as_index=False, dropna=False)[key].mean() if len(df) else df


def summary(exp: Experiment) -> pd.DataFrame | None:
    """The runner's summary.csv plus compression ratio, compaction cost and answer latency."""
    df = read_csv(exp.path / "summary.csv")
    if df is None:
        return None
    unc = df[df["method"] == "uncompacted"].groupby("budget_r")["stored_tok"].mean()
    df["compression"] = df.apply(lambda r: r["stored_tok"] / unc[r["budget_r"]] if r["budget_r"] in unc and unc[r["budget_r"]]
                                 else float("nan"), axis=1)
    b = exp.path / "builds.jsonl"
    if b.exists():
        builds = _jsonl_means(str(b), b.stat().st_mtime, "build_seconds", ("method", "budget_b"))
        if len(builds):
            builds["budget_b"] = builds["budget_b"].fillna(-1).astype(int)
            df = df.merge(builds, on=["method", "budget_b"], how="left")
    r = exp.path / "results.jsonl"
    if r.exists():
        lat = _jsonl_means(str(r), r.stat().st_mtime, "answer_seconds", ("method", "budget_b", "budget_r"))
        if len(lat):
            lat["budget_b"] = lat["budget_b"].fillna(-1).astype(int)
            df = df.merge(lat, on=["method", "budget_b", "budget_r"], how="left")
    df["display"] = df["method"].map(display)
    return df


def by_qtype(exp: Experiment) -> pd.DataFrame | None:
    df = read_csv(exp.path / "summary_by_qtype.csv")
    if df is not None:
        df["display"] = df["method"].map(display)
    return df


@dataclass
class Analysis:
    study: str
    name: str
    path: Path
    frame: pd.DataFrame


ANALYSIS_TITLES = {
    "h1_family": "Confirmatory family: target method vs each baseline",
    "e3_ablations": "M-IV ablations",
    "s1_relations": "M-IV′ without vs with relation labels",
    "s2_rendering": "M-IV′ compact units vs M-IV renderer",
    "p1_difference": "P7b difference test",
    "p2_equivalence": "P7b equivalence test (TOST)",
    "s1_dates_effect": "Effect of dates and compact format on M-II",
    "s2_dated_vs_others": "M-II compact+dated vs other baselines",
    "exploratory_no_temporal": "Without temporal questions (exploratory)",
    "e2_m4_vs_baselines": "M-IV vs baselines across R",
    "e4_m4_vs_baselines": "LongMemEval: M-IV vs baselines",
    "secondary_metrics": "Secondary metrics",
    "e1_secondary": "Secondary metrics",
    "e1_vs_references": "Against reference baselines",
}


def analyses() -> list[Analysis]:
    out = []
    for d in sorted(DOCS_DIR.glob("p*_results")):
        s0 = d.name.split("_")[0]
        study = s0[:1].upper() + s0[1:]
        for f in sorted(d.glob("*.csv")):
            if f.stem in ANALYSIS_TITLES:
                df = read_csv(f)
                if df is not None and len(df):
                    out.append(Analysis(study, ANALYSIS_TITLES[f.stem], f, df))
    prio = list(ANALYSIS_TITLES)  # confirmatory families first, then secondary analyses
    out.sort(key=lambda a: (a.study, prio.index(a.path.stem)))
    return out


def ablations(exps: list[Experiment]) -> pd.DataFrame | None:
    """Every ablation variant (method ids with '@') next to its base method, from the same experiment."""
    rows = []
    for e in exps:
        if e.role.startswith("void"):
            continue
        s = summary(e)
        if s is None:
            continue
        for _, r in s[s["method"].str.contains("@")].iterrows():
            base = r["method"].split("@")[0]
            ref = s[(s["method"] == base) & (s["budget_b"] == r["budget_b"]) & (s["budget_r"] == r["budget_r"])]
            rows.append({"experiment": e.label, "variant": display(r["method"]), "base": display(base),
                         "budget_b": r["budget_b"], "acc_variant": r["acc_det"],
                         "acc_base": ref["acc_det"].iloc[0] if len(ref) else float("nan"),
                         "retention_variant": r.get("retention"), "n": r["n"]})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df["delta"] = df["acc_variant"] - df["acc_base"]
    return df
