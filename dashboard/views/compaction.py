"""Page 5: Memory compaction control panel (runs the existing method builds)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

import common as C
from memcomp.dashboard import compaction as K
from views.explorer import _versions, version_options

ACTION_COLORS = {"keep": "#2F9E44", "drop": "#FA5252", "merge": "#7950F2", "relate": "#4C6EF5", "validity": "#F59F00",
                 "edge_drop": "#E8590C", "summarize": "#15AABF", "stats": "#868E96"}


def _run_panel(rt, scope: str) -> None:
    methods = K.available_methods()
    c1, c2, c3 = st.columns([1.6, 1.4, 1])
    with c1:
        method = st.selectbox("Compaction method", methods, index=methods.index("M-IV2") if "M-IV2" in methods else 0,
                              format_func=lambda m: K.METHOD_INFO[m][0])
        needs_llm, needs_emb = K.method_needs(method)
        calls_llm = K.METHOD_INFO[method][1]
        need = [n for n, f in (("embeddings + FAISS", needs_emb), ("Qwen", needs_llm)) if f]
        st.caption("Needs: " + (" and ".join(need) if need else "only the memory store"))
    with c2:
        b = st.select_slider("Storage budget B (tokens)", options=[100, 150, 200, 300, 400, 600, 800, 1000, 1500, 2000, 4096],
                             value=400)
        b = st.number_input("Exact B", 20, 50000, int(b), step=10, label_visibility="collapsed")
    with c3:
        activate = st.toggle("Activate if verified", value=True,
                             help="Activation re-verifies FAISS and the graph projection against MySQL first; if that fails the previous version stays active.")
    blockers = []
    if needs_llm and rt.status("llm") and not rt.status("llm").ok:
        blockers.append("the local Qwen model is unavailable")
    if needs_emb and rt.embedder is None:
        blockers.append("the embedding/FAISS service is unavailable")
    if rt.versions is None:
        blockers.append("the memory store is unavailable")
    n_mem = len(rt.repo.list_memories(scope_id=scope, created_by="extraction"))
    if n_mem == 0 and method not in ("truncation", "full_history"):
        blockers.append("this scope has no extracted memories yet")
    for bl in blockers:
        st.warning(f"Cannot run {method}: {bl}.", icon=":material/block:")
    if calls_llm:
        st.caption("This method calls Qwen while building (relation labels or summaries) and can take minutes on a large scope.")
    run = st.button(f"Run compaction · {method} · B = {b}", type="primary", disabled=bool(blockers), icon=":material/compress:")
    if run:
        with st.status(f"Building a {method} version under B = {b} from {n_mem} extracted memories…", expanded=True) as status:
            try:
                st.write("Planning: deduplication, scoring, selection under B (existing pipeline)…")
                res = K.run_compaction(rt.versions, rt.repo, scope, method, int(b), activate=activate)
                st.write(f"Sealed {res.version_id}: status **{res.status}**, {res.stored_tokens}/{res.budget_b} tokens, {res.seconds:.1f}s.")
                if activate:
                    st.write("Activated." if res.activated else f"Not activated: {res.activation_error}")
                status.update(label=f"Built {res.version_id} in {res.seconds:.1f}s", state="complete")
                st.session_state["k_last"] = res.version_id
                st.cache_data.clear()
            except Exception as e:  # noqa: BLE001  (a failed build is sealed as FAILED by the repository)
                status.update(label=f"Build failed: {type(e).__name__}", state="error")
                st.error(f"{type(e).__name__}: {e}")


def _inspect(rt, scope: str) -> None:
    vf = _versions(scope, id(rt))
    if not len(vf):
        C.empty("No versions in this scope yet", "Run a compaction above to create the first one.")
        return
    active = rt.repo.active_version(scope)
    opts, labels = version_options(vf, active.version_id if active else None)
    opts = [o for o in opts if o]
    failed = vf[vf.status != "ready"]
    if not opts:
        C.empty("No ready versions", f"{len(failed)} build(s) failed; see the table on the overview page.")
        return
    want = st.session_state.get("k_last") or C.linked_version(opts, active.version_id if active else opts[0])
    vid = st.selectbox("Inspect version", opts, index=opts.index(want) if want in opts else 0, format_func=labels.get)
    v = rt.repo.get_version(vid)
    dec = K.decisions_frame(rt.repo, vid)
    acts = dec["action"].value_counts() if len(dec) else pd.Series(dtype=int)
    members = int(vf.loc[vf.version_id == vid, "members"].iloc[0])

    k = st.columns(5)
    k[0].metric("Stored / B", f"{v.stored_tokens} / {v.storage_budget_b or '∞'}")
    k[1].metric("Members kept", members)
    k[2].metric("Dropped", int(acts.get("drop", 0)))
    k[3].metric("Merged", int(acts.get("merge", 0)))
    k[4].metric("Validity changes", int(acts.get("validity", 0)))
    st.caption(f"{v.strategy.replace('M-IV2', 'M-IV′')} · built {C.fmt_ts(v.created_at)} · parent {v.parent_version_id or '—'} · "
               f"LLM {v.llm_model or '—'} · embeddings {v.embedding_model or '—'}")

    tabs = st.tabs(["Selection decisions", "Before vs after", "Provenance and relations", "Configuration"])
    with tabs[0]:
        if not len(dec):
            st.caption("This method records no per-memory decisions.")
        else:
            l, r = st.columns([1, 1.3])
            with l:
                ac = acts.drop(labels=["stats"], errors="ignore").reset_index()
                ac.columns = ["action", "count"]
                fig = px.bar(ac, x="count", y="action", orientation="h", color="action", color_discrete_map=ACTION_COLORS, text="count")
                fig.update_layout(**C.PLOTLY_LAYOUT, showlegend=False, height=260, xaxis_title=None, yaxis_title=None,
                                  title="Decisions by action")
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            with r:
                sc = dec[dec["action"].isin(["keep", "drop"]) & dec["score"].notna()]
                if len(sc):
                    fig = px.histogram(sc, x="score", color="action", color_discrete_map=ACTION_COLORS, nbins=24, barmode="overlay",
                                       opacity=0.75)
                    fig.update_layout(**C.PLOTLY_LAYOUT, height=260, title="Selection score: kept vs dropped", yaxis_title=None)
                    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
                else:
                    st.caption("No selection scores recorded for this method.")
            stats = K.build_stats(dec)
            if stats:
                with st.expander("Build statistics recorded by the method"):
                    st.json(stats)
            pick = st.pills("Show actions", sorted(a for a in acts.index if a != "stats"), selection_mode="multi",
                            default=sorted(a for a in acts.index if a != "stats"), key="k_actions")
            view = dec[dec["action"].isin(pick or [])].drop(columns=["details"])
            st.dataframe(view, hide_index=True, use_container_width=True, height=360,
                         column_config={"content": st.column_config.TextColumn("Memory", width="large"),
                                        "score": st.column_config.NumberColumn("Score", format="%.3f")})
    with tabs[1]:
        others = [o for o in opts if o != vid]
        if not others:
            st.caption("Only one ready version exists; build another to compare.")
        else:
            base_default = v.parent_version_id if v.parent_version_id in others else others[0]
            base = st.selectbox("Compare against (before)", others, index=others.index(base_default), format_func=labels.get)
            diff = K.compare_versions(rt.repo, base, vid)
            k = st.columns(4)
            k[0].metric("Tokens before → after", f"{diff.a_tokens} → {diff.b_tokens}")
            k[1].metric("Added", len(diff.added))
            k[2].metric("Removed", len(diff.removed))
            k[3].metric("Validity / cost changed", len(diff.changed))
            st.caption(f"{diff.kept} memories are in both versions. Memories themselves never change; versions differ in which they keep and how.")
            for title, frame in (("Added in this version", diff.added), ("Removed by this version", diff.removed),
                                 ("Kept with a different validity or cost", diff.changed)):
                with st.expander(f"{title} ({len(frame)})", expanded=title.startswith("Kept") and len(frame) > 0):
                    if len(frame):
                        st.dataframe(frame, hide_index=True, use_container_width=True,
                                     column_config={"content": st.column_config.TextColumn("Memory", width="large")})
                    else:
                        st.caption("None.")
    with tabs[2]:
        pf = K.provenance_frame(rt.repo, vid)
        if not len(pf):
            st.caption("This version keeps no memory units (episodic or summary method).")
        else:
            k = st.columns(4)
            k[0].metric("Members with evidence", f"{(pf['evidence'] > 0).mean():.0%}")
            k[1].metric("Verified quotes", f"{pf['verified_quotes'].sum()}/{pf['evidence'].sum()}")
            k[2].metric("Members with relations", f"{(pf['links'] > 0).mean():.0%}")
            k[3].metric("Consolidated members", int((pf["created_by"] == "consolidation").sum()))
            snap = rt.repo.snapshot(vid)
            if snap.links:
                lc = pd.Series([l.rel.value for l in snap.links]).value_counts().reset_index()
                lc.columns = ["relation", "count"]
                fig = px.bar(lc, x="relation", y="count", color="relation", color_discrete_map=C.REL_COLORS, text="count")
                fig.update_layout(**C.PLOTLY_LAYOUT, showlegend=False, height=240, xaxis_title=None, yaxis_title=None,
                                  title="Relations retained")
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.dataframe(pf, hide_index=True, use_container_width=True, height=360,
                         column_config={"content": st.column_config.TextColumn("Memory", width="large")})
    with tabs[3]:
        st.json({"version_id": v.version_id, "strategy": v.strategy, "status": v.status.value, "storage_budget_b": v.storage_budget_b,
                 "stored_tokens": v.stored_tokens, "config_hash": v.config_hash, "config": v.config,
                 "prompt_versions": v.prompt_versions, "tokenizer": f"{v.tokenizer_name}@{v.tokenizer_revision}",
                 "llm": f"{v.llm_model} {v.llm_digest or ''}".strip(), "error": v.error})


def render() -> None:
    rt = C.runtime()
    scope = C.current_scope()
    C.hero("Memory compaction", "Compact memory under a storage budget",
           "Runs the project's own method builds: every decision, score and relation is recorded, and activation is refused unless the derived stores verify.")
    if not C.require_repo(rt):
        return
    with st.container(border=True):
        st.markdown("##### New compaction run")
        if C.is_demo():
            st.info("New runs are off in the hosted demo. The versions below were built earlier by the same pipeline.")
        else:
            _run_panel(rt, scope)
    st.markdown("##### Inspect a version")
    _inspect(rt, scope)
