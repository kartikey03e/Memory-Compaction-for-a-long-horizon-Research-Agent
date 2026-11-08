"""Page 1: System overview."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import common as C
from memcomp.dashboard import queries as Q

SERVICE_LABELS = [("database", "Relational store", ":material/database:"), ("neo4j", "Neo4j graph", ":material/hub:"),
                  ("faiss", "FAISS vectors", ":material/scatter_plot:"), ("llm", "Qwen via Ollama", ":material/smart_toy:")]


def _services(rt) -> None:
    cols = st.columns(4)
    for col, (key, label, _icon) in zip(cols, SERVICE_LABELS):
        s = rt.status(key)
        with col:
            if s is None:
                continue
            backend = s.backend
            if key == "database":
                backend = {"mysql": "MySQL", "sqlite": "SQLite"}.get(s.backend, s.backend)
                if s.state == "fallback":
                    backend += " (MySQL unreachable)"
                elif s.backend == "sqlite" and rt.settings.db_backend == "sqlite":
                    backend += " (DB_BACKEND=sqlite)"
            secs = f" · {s.seconds:.2f}s" if s.seconds is not None else ""
            st.markdown(f'<div class="mc-card"><div class="lbl">{C.esc(label)}</div>'
                        f'<div style="margin:6px 0 4px 0">{C.pill(s.state, {"ok": "connected", "fallback": "fallback", "down": "unavailable", "off": "off"}.get(s.state))}'
                        f'<b>{C.esc(backend)}</b></div><div class="sub">{C.esc(s.detail)}{C.esc(secs)}</div></div>',
                        unsafe_allow_html=True)


@st.cache_data(ttl=20, show_spinner=False)
def _overview(scope: str, _rt_id: int):
    return Q.scope_overview(C.runtime().repo, scope)


def render() -> None:
    rt = C.runtime()
    scope = C.current_scope()
    C.hero("System overview", "Memory Compaction Research Agent",
           "Provenance-aware memory for a long-horizon research agent: what is stored, what is active and which services are live.")
    st.markdown("##### Services")
    _services(rt)
    st.write("")
    if not C.require_repo(rt):
        return
    g = Q.global_counts(rt.repo)
    ov = _overview(scope, id(rt))

    st.markdown(f"##### Project scope · `{C.scope_label(scope)}`")
    c = st.columns(4)
    with c[0]:
        C.card("Stored episodes", f"{ov.episodes:,}", f"{ov.sessions} sessions · {g['episodes']:,} across all scopes")
    with c[1]:
        C.card("Extracted memories", f"{ov.extracted:,}", f"+{ov.consolidated} consolidated · {g['memories']:,} in all scopes")
    with c[2]:
        C.card("Memory versions", f"{len(ov.versions):,}",
               f"{int((ov.versions.status == 'ready').sum()) if len(ov.versions) else 0} ready · {g['versions']:,} in all scopes")
    with c[3]:
        v = ov.active
        if v:
            util = f"{v.stored_tokens}/{v.storage_budget_b} tokens" if v.storage_budget_b else f"{v.stored_tokens} tokens (no budget)"
            C.card("Active version", v.strategy.replace("M-IV2", "M-IV′"), f"{v.version_id} · {util}")
        else:
            C.card("Active version", "none", "Build one on the Memory compaction page")

    if ov.episodes == 0 and ov.memories == 0:
        st.write("")
        C.empty("This scope has no episodes yet",
                "Ask the research agent a question to start a session, or fill a development database through the real pipeline:",
                "DB_BACKEND=sqlite SQLITE_PATH=data/dashboard_dev.db GRAPH_BACKEND=networkx .venv/bin/python scripts/seed_dashboard_dev.py --seeds 3")
        return

    st.write("")
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.markdown("##### Memories by type")
        bt = pd.DataFrame({"type": list(ov.by_type), "count": list(ov.by_type.values())})
        fig = px.bar(bt, x="count", y="type", orientation="h", color="type", color_discrete_map=C.TYPE_COLORS, text="count")
        fig.update_layout(**C.PLOTLY_LAYOUT, showlegend=False, height=300, yaxis_title=None, xaxis_title=None)
        fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(Q.MEMORY_TYPES)))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with right:
        st.markdown("##### Storage budget and utilization")
        if v and v.storage_budget_b:
            frac = (v.stored_tokens or 0) / v.storage_budget_b
            st.markdown(f"<div style='display:flex;align-items:baseline;gap:10px'><span style='font-size:2rem;font-weight:600;"
                        f"color:{C.INK}'>{frac:.0%}</span><span style='color:{C.MUTED}'>of the active version's budget used · "
                        f"{v.stored_tokens} of B = {v.storage_budget_b} tokens</span></div>", unsafe_allow_html=True)
            st.progress(min(frac, 1.0))
            vf = ov.versions[(ov.versions.status == "ready") & ov.versions.budget_b.notna()].head(12).iloc[::-1]
            if len(vf):
                lab = vf["strategy"].str.replace("M-IV2", "M-IV′", regex=False) + " · " + vf["version_id"].str[-6:]
                fig = go.Figure()
                fig.add_bar(x=lab, y=vf["budget_b"], name="Budget B", marker_color="#E5DBFF")
                fig.add_bar(x=lab, y=vf["stored_tokens"], name="Stored tokens",
                            marker_color=[C.BLUE if x == v.version_id else C.LAVENDER for x in vf["version_id"]])
                fig.update_layout(**C.PLOTLY_LAYOUT, barmode="overlay", height=230, yaxis_title="tokens",
                                  title="Stored tokens vs B for recent versions (active in blue)")
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        elif v:
            st.info(f"The active version ({v.strategy}) ignores the storage budget; it stores {v.stored_tokens} tokens.")
        else:
            st.caption(f"No active version. The configured default budget is B = {rt.settings.storage_budget_b} tokens.")

    st.markdown("##### Recent compaction activity")
    t1, t2 = st.tabs(["Versions", "Activations"])
    with t1:
        if C.frame_or_empty(ov.versions, "No versions built in this scope yet"):
            vf = ov.versions.head(25).copy()
            vf["strategy"] = vf["strategy"].str.replace("M-IV2", "M-IV′", regex=False)
            st.dataframe(vf[["version_id", "strategy", "status", "budget_b", "stored_tokens", "utilization", "members",
                             "created_at", "error"]], hide_index=True, use_container_width=True,
                         column_config={"utilization": st.column_config.ProgressColumn("Utilization", min_value=0, max_value=1, format="percent"),
                                        "created_at": st.column_config.DatetimeColumn("Built", format="YYYY-MM-DD HH:mm"),
                                        "budget_b": "B", "stored_tokens": "Stored tokens"})
    with t2:
        if C.frame_or_empty(ov.activations, "No activations recorded in this scope"):
            st.dataframe(ov.activations, hide_index=True, use_container_width=True,
                         column_config={"at": st.column_config.DatetimeColumn("When", format="YYYY-MM-DD HH:mm:ss")})
