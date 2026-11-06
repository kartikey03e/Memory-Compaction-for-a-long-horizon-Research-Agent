"""Aggregate raw results (JSONL) into tables. Descriptive only: no significance testing here (P6).

Every cell reports n (questions) so small pilots are not mistaken for findings.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

METRICS = {
    "correct_det": "acc_det", "judge_correct": "acc_judge", "stale": "stale_rate", "abstained": "abstain_rate",
    "token_f1": "f1", "evidence_recall_context": "ev_recall_ctx", "evidence_retained": "ev_retained",
    "context_tokens": "ctx_tok", "stored_tokens": "stored_tok",
}


def load_rows(results_dir: Path) -> pd.DataFrame:
    rows = [json.loads(l) for l in (results_dir / "results.jsonl").read_text().splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # A resumed (crashed) combination leaves partial rows in the raw log; analysis counts each
    # (instance, method, B, R, question) once, keeping the last (complete) attempt.
    key = ["experiment_id", "instance_id", "method", "budget_b", "budget_r", "question_id"]
    df = df.drop_duplicates(subset=key, keep="last").reset_index(drop=True)
    df["budget_b"] = df["budget_b"].fillna(-1).astype(int)  # -1 = method ignores B (reference)
    df["retention"] = df.apply(lambda r: r["retention_matched"] / r["retention_total"]
                               if r["retention_total"] else None, axis=1)
    return df


def summarize(df: pd.DataFrame, by=("dataset", "method", "budget_b", "budget_r")) -> pd.DataFrame:
    cols = [c for c in METRICS if c in df] + ["retention"]
    agg = df.groupby(list(by), dropna=False)[cols].agg(lambda s: pd.to_numeric(s, errors="coerce").mean())
    agg = agg.rename(columns=METRICS)
    agg["n"] = df.groupby(list(by), dropna=False).size()
    return agg.round(3).reset_index()


def write_report(results_dir: Path) -> Path:
    df = load_rows(results_dir)
    overall = summarize(df)
    by_type = summarize(df, ("dataset", "qtype", "method", "budget_b", "budget_r"))
    overall.to_csv(results_dir / "summary.csv", index=False)
    by_type.to_csv(results_dir / "summary_by_qtype.csv", index=False)
    md = ["# Results (descriptive; budget_b = -1 means the method ignores B)", "",
          f"Rows: {len(df)}  ·  experiment: {df['experiment_id'].iloc[0] if len(df) else '-'}", "",
          overall.to_markdown(index=False), "", "## By question type", "", by_type.to_markdown(index=False)]
    path = results_dir / "report.md"
    path.write_text("\n".join(md))
    return path
