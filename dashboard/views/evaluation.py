"""Page 6: Evaluation and results (read from the evaluation framework's outputs)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import common as C
from memcomp.dashboard import results as R

CORE_DISPLAY = {"M-I": "M-I · vector-only", "M-II": "M-II · typed flat", "M-III": "M-III · hierarchical",
                "M-IV": "M-IV · provenance graph"}


def _color(m: str) -> str:
    return C.METHOD_COLORS.get(R.display(m), C.METHOD_COLORS.get(m, "#ADB5BD"))


def _metric_chart(s: pd.DataFrame, metric: str, methods: list[str], highlight: set[str], r: int) -> go.Figure | None:
    d = s[(s["budget_r"] == r) & s["method"].isin(methods) & (s["budget_b"] > 0)]
    if metric not in d or d[metric].isna().all():
        return None
    fig = go.Figure()
    for m in methods:
        dm = d[d["method"] == m].sort_values("budget_b")
        if not len(dm) or dm[metric].isna().all():
            continue
        hl = m in highlight
        fig.add_trace(go.Scatter(x=dm["budget_b"].astype(str), y=dm[metric], mode="lines+markers", name=R.display(m),
                                 line=dict(color=_color(m) if hl else "#CED4DA", width=3 if hl else 1.5),
                                 marker=dict(size=8 if hl else 5), hovertemplate=f"{R.display(m)}<br>B=%{{x}}<br>%{{y:.3f}}<extra></extra>"))
    # references that ignore B as dashed lines
    refs = s[(s["budget_r"] == r) & (s["budget_b"] < 0) & s["method"].isin(methods)]
    for _, row in refs.iterrows():
        if pd.notna(row.get(metric)):
            fig.add_hline(y=row[metric], line_dash="dot", line_color="#ADB5BD",
                          annotation_text=f"{R.display(row['method'])} (no budget)", annotation_font_size=11)
    fig.update_layout(**C.PLOTLY_LAYOUT, height=380, xaxis_title="Storage budget B (tokens)",
                      yaxis_title=R.METRICS[metric][0], xaxis_type="category")
    return fig


def _cards(s: pd.DataFrame, b: int, r: int) -> None:
    d = s[(s["budget_b"] == b) & (s["budget_r"] == r)].set_index("method")
    cols = st.columns(4)
    for col, m in zip(cols, R.CORE):
        with col:
            if m not in d.index:
                C.card(CORE_DISPLAY[m], "Not yet evaluated", f"not in this experiment at B = {b}")
                continue
            row = d.loc[m]
            ret = f"retention {row['retention']:.2f}" if pd.notna(row.get("retention")) else "retention n/a"
            st.markdown(f'<div class="mc-card" style="border-top:4px solid {_color(m)}"><div class="lbl">{C.esc(CORE_DISPLAY[m])}</div>'
                        f'<div class="val">{row["acc_det"]:.3f}</div><div class="sub">accuracy at B = {b} · {ret} · '
                        f'stale {row["stale_rate"] if pd.notna(row["stale_rate"]) else float("nan"):.3f} · n = {int(row["n"])}</div></div>',
                        unsafe_allow_html=True)


def render() -> None:
    C.hero("Evaluation and results", "How the memory methods compare",
           "Everything here is read from the benchmark runner's outputs (data/results) and the pre-registered analyses (docs/p*_results).")
    exps = R.list_experiments()
    if not exps:
        C.empty("Not yet evaluated", "No experiment outputs were found in data/results. Run a benchmark first:",
                ".venv/bin/memcomp bench rmb --seeds 0 --methods M-I,M-II,M-III,M-IV --B 150,400,1000")
        return
    valid = [e for e in exps if not e.role.startswith("void")]
    show_void = st.toggle("Include void and pilot runs", value=False)
    pool = exps if show_void else [e for e in valid if e.role]
    pool = pool or exps
    exp = st.selectbox("Experiment", pool, format_func=lambda e: e.label)
    s = R.summary(exp)
    if s is None or not len(s):
        C.empty("Not yet evaluated", f"{exp.exp_id} has no summary.csv yet (the run may still be in progress).")
        return
    st.caption(f"{exp.instances} instances · methods {', '.join(R.display(m) for m in exp.methods)} · B {exp.budgets_b} · R {exp.budgets_r}"
               + (f" · git {exp.git.get('commit', '')[:8]}{' (dirty)' if exp.git.get('dirty') else ''}" if exp.git else ""))
    if exp.role.startswith("void"):
        st.warning("This run is marked void in the study manifest and is excluded from every analysis.")

    rs = sorted(s["budget_r"].unique())
    bs = sorted(b for b in s["budget_b"].unique() if b > 0)
    c1, c2 = st.columns(2)
    r = c1.selectbox("Retrieval budget R", rs, index=len(rs) - 1 if 400 not in rs else rs.index(400))
    b_card = c2.select_slider("Budget for the summary cards", bs, value=400 if 400 in bs else bs[len(bs) // 2]) if bs else None
    if b_card is not None:
        _cards(s, b_card, r)
    st.write("")

    tabs = st.tabs(["Methods across B", "Metric grid", "Question types", "Ablations", "Statistical tests"])
    all_methods = sorted(s["method"].unique(), key=lambda m: (m not in R.CORE, m))
    with tabs[0]:
        c1, c2 = st.columns([1.3, 2])
        metric = c1.selectbox("Metric", list(R.METRICS), format_func=lambda k: R.METRICS[k][0])
        chosen = c2.multiselect("Methods", all_methods, default=[m for m in all_methods if m in R.CORE or "IV2" in m or m == "naive_summary"],
                                format_func=R.display)
        st.caption(R.METRICS[metric][1] + (" Lower is better." if metric in R.LOWER_IS_BETTER else ""))
        fig = _metric_chart(s, metric, chosen, set(R.CORE) | {m for m in chosen if "IV2" in m}, r)
        if fig is None:
            C.empty("Not recorded in this experiment", f"{R.METRICS[metric][0]} is not available for these runs.")
        else:
            st.plotly_chart(fig, use_container_width=True)
        st.info("Retrieval latency on its own is not recorded by the runner. ‘Answer latency’ is retrieval plus Qwen generation.",
                icon=":material/timer:")
    with tabs[1]:
        grid = ["acc_det", "retention", "ev_recall_ctx", "stale_rate", "compression", "build_seconds"]
        core = [m for m in all_methods if m in R.CORE or "IV2" in m]
        for i in range(0, len(grid), 2):
            cols = st.columns(2)
            for col, metric in zip(cols, grid[i:i + 2]):
                with col:
                    st.markdown(f"**{R.METRICS[metric][0]}**")
                    fig = _metric_chart(s, metric, core, set(core), r)
                    if fig is None:
                        st.caption("Not recorded in this experiment.")
                    else:
                        fig.update_layout(height=280, showlegend=(i == 0 and col == cols[0]), yaxis_title=None)
                        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with tabs[2]:
        q = R.by_qtype(exp)
        if q is None or not len(q):
            st.caption("No per-question-type summary in this experiment.")
        else:
            qb = sorted(b for b in q["budget_b"].unique())
            bq = st.select_slider("Budget B", qb, value=400 if 400 in qb else qb[0], key="q_b")
            d = q[(q["budget_b"] == bq) & (q["budget_r"] == r)]
            focus = st.columns(2)
            for col, (qt, title) in zip(focus, [("contradiction", "Contradiction handling"), ("dependency", "Dependency preservation")]):
                with col:
                    dd = d[d["qtype"] == qt].sort_values("acc_det", ascending=False)
                    if not len(dd):
                        st.caption(f"{title}: not evaluated in this experiment.")
                        continue
                    fig = px.bar(dd, x="display", y="acc_det", color="display", text_auto=".2f",
                                 color_discrete_map={R.display(m): _color(m) for m in dd["method"]})
                    fig.update_layout(**C.PLOTLY_LAYOUT, showlegend=False, height=300, title=title, xaxis_title=None,
                                      yaxis_title="accuracy", yaxis_range=[0, 1.05])
                    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            heat = d.pivot_table(index="qtype", columns="display", values="acc_det")
            fig = px.imshow(heat, text_auto=".2f", color_continuous_scale=["#FFFFFF", "#DBE4FF", "#748FFC", "#3B5BDB"],
                            zmin=0, zmax=1, aspect="auto")
            fig.update_layout(**C.PLOTLY_LAYOUT, height=420, title=f"Accuracy by question type at B = {bq}", coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with tabs[3]:
        ab = R.ablations(valid)
        if ab is None:
            C.empty("No ablations found", "Ablation variants are method ids with ‘@’ in an experiment.")
        else:
            ab = ab.dropna(subset=["delta"])
            ab["label"] = ab["variant"] + " · B=" + ab["budget_b"].astype(str)
            fig = px.bar(ab.sort_values("delta"), x="delta", y="label", orientation="h", color="delta",
                         color_continuous_scale=["#FA5252", "#F1F3F5", "#4C6EF5"], color_continuous_midpoint=0,
                         hover_data=["experiment", "acc_variant", "acc_base", "n"], text_auto="+.3f")
            fig.update_layout(**C.PLOTLY_LAYOUT, height=60 + 28 * len(ab), coloraxis_showscale=False,
                              title="Accuracy change: ablation variant minus its base method (same experiment, same B)",
                              xaxis_title="Δ accuracy", yaxis_title=None)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.dataframe(ab.drop(columns=["label"]), hide_index=True, use_container_width=True)
    with tabs[4]:
        an = R.analyses()
        if not an:
            C.empty("No statistical analyses found", "The analysis scripts write them to docs/p*_results/.")
        else:
            choice = st.selectbox("Analysis", an, format_func=lambda a: f"{a.study} · {a.name} ({a.path.name})")
            st.caption(f"From {choice.path.relative_to(R.PROJECT_ROOT)} · paired cluster bootstrap, Holm-corrected where a p_holm column is present.")
            df = choice.frame
            for c in ("method_a", "method_b"):
                if c in df:
                    df[c] = df[c].map(R.display)
            st.dataframe(df, hide_index=True, use_container_width=True)
            if {"diff", "ci_low", "ci_high"} <= set(df.columns) and "budget_b" in df:
                lab = (df.get("method_a", "").astype(str) + " vs " + df.get("method_b", "").astype(str)
                       + " · B=" + df["budget_b"].astype(str))
                fig = go.Figure(go.Scatter(x=df["diff"], y=lab, mode="markers", marker=dict(size=9, color=C.BLUE),
                                           error_x=dict(type="data", symmetric=False, array=df["ci_high"] - df["diff"],
                                                        arrayminus=df["diff"] - df["ci_low"], color=C.LAVENDER)))
                fig.add_vline(x=0, line_color="#868E96")
                fig.update_layout(**C.PLOTLY_LAYOUT, height=80 + 26 * len(df), title="Differences with 95% intervals",
                                  xaxis_title="difference", yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
