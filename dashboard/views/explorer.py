"""Page 3: Memory explorer."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import common as C
from memcomp.dashboard import queries as Q


@st.cache_data(ttl=20, show_spinner="Loading memories…")
def _frame(scope: str, version_id: str | None, _rt_id: int) -> pd.DataFrame:
    return Q.memory_frame(C.runtime().repo, scope, version_id)


@st.cache_data(ttl=20, show_spinner=False)
def _versions(scope: str, _rt_id: int) -> pd.DataFrame:
    return Q.versions_frame(C.runtime().repo, scope)


def version_options(vf: pd.DataFrame, active_id: str | None) -> tuple[list[str | None], dict]:
    ready = vf[vf.status == "ready"]
    opts: list[str | None] = [None] + ready["version_id"].tolist()
    labels = {None: "All memories (no version)"}
    for _, r in ready.iterrows():
        labels[r.version_id] = (f"{'★ ' if r.version_id == active_id else ''}{r.version_id} · "
                                f"{str(r.strategy).replace('M-IV2', 'M-IV′')} · B={r.budget_b} · {r.members} members")
    return opts, labels


def _detail(rt, memory_id: str) -> None:
    d = Q.memory_detail(rt.repo, memory_id)
    m = d.memory
    st.markdown(f"#### {C.esc(m.memory_id)}")
    st.markdown(f"{C.type_chip(m.type.value)}"
                f"{C.chip('asserted ' + m.asserted_validity.value, '#ADB5BD') if m.asserted_validity else ''}"
                f"{C.chip(m.origin.value, '#5C7CFA')}{C.chip(m.created_by, '#9775FA')}", unsafe_allow_html=True)
    st.markdown(f"<div class='mc-quote' style='font-size:1rem'>{C.esc(m.content)}</div>", unsafe_allow_html=True)
    c = st.columns(4)
    c[0].metric("Confidence", f"{m.confidence:.2f}")
    c[1].metric("Tokens", m.token_count)
    c[2].metric("Evidence", len(m.evidence))
    c[3].metric("In versions", len(d.memberships))
    st.caption(f"Extracted by {m.llm_model or '—'} with prompt {m.prompt_version or '—'} at {C.fmt_ts(m.created_at)}")

    tabs = st.tabs(["Source episode", "Relations", "Version history", "Derived from"])
    with tabs[0]:
        if not d.evidence:
            st.caption("No evidence recorded (consolidated memories point to their parents instead).")
        for item in d.evidence:
            e, ep = item["evidence"], item["episode"]
            st.markdown(f"Episode `{ep.episode_id}` · {ep.role.value} · turn {ep.turn_idx} · session `{ep.session_id}` · "
                        f"{C.fmt_ts(ep.when)} · quote match **{e.match.value}**")
            st.markdown(f"<div class='mc-episode'>{C.highlight(ep.content, e.span_start, e.span_end)}</div>",
                        unsafe_allow_html=True)
            if e.match.value == "none":
                st.warning("The extracted quote was not found in the episode, so this provenance is unverified.")
    with tabs[1]:
        if d.links:
            lf = pd.DataFrame(d.links)
            lf["direction"] = lf.apply(lambda r: "→ " + r.dst_id if r.src_id == memory_id else "← " + r.src_id, axis=1)
            lf["scope"] = lf["version_id"].fillna("extraction (scope-wide)")
            st.dataframe(lf[["rel", "direction", "origin", "confidence", "scope"]], hide_index=True, use_container_width=True)
        else:
            st.caption("No relations recorded for this memory.")
    with tabs[2]:
        if len(d.memberships):
            mf = d.memberships.copy()
            mf["strategy"] = mf["strategy"].str.replace("M-IV2", "M-IV′", regex=False)
            st.dataframe(mf, hide_index=True, use_container_width=True,
                         column_config={"importance": st.column_config.ProgressColumn("Importance", min_value=0, max_value=1, format="%.2f"),
                                        "created_at": st.column_config.DatetimeColumn("Version built", format="YYYY-MM-DD HH:mm")})
        else:
            st.caption("This memory has not been kept by any version.")
    with tabs[3]:
        if d.parents:
            for p in d.parents:
                st.markdown(f"{C.type_chip(p.type.value)} `{p.memory_id}` {C.esc(p.content)}", unsafe_allow_html=True)
        else:
            st.caption("An original extracted claim (not a consolidation).")


def render() -> None:
    rt = C.runtime()
    scope = C.current_scope()
    C.hero("Memory explorer", "Every memory, with its provenance",
           "Search and filter extracted claims, see how a version scored them, and open the original episode each one came from.")
    if not C.require_repo(rt):
        return
    vf = _versions(scope, id(rt))
    active = rt.repo.active_version(scope)
    opts, labels = version_options(vf, active.version_id if active else None)
    default = opts.index(C.linked_version(opts, active.version_id if active and active.version_id in opts else None))
    version_id = st.selectbox("View through version", opts, index=default, format_func=labels.get,
                              help="Validity, importance and storage cost are per version. ★ marks the active version.")
    df = _frame(scope, version_id, id(rt))
    if not len(df):
        C.empty("No memories in this scope yet", "Memories appear once episodes are recorded and extracted.")
        return

    f1, f2, f3 = st.columns([2.2, 1.4, 1])
    with f1:
        types = st.pills("Type", Q.MEMORY_TYPES, selection_mode="multi", default=Q.MEMORY_TYPES, key="ex_types")
    with f2:
        vals = sorted(x for x in df["validity"].dropna().unique()) if version_id else []
        validity = st.multiselect("Validity in version", vals, default=vals, disabled=not version_id)
    with f3:
        only = st.toggle("Only kept by version", value=bool(version_id), disabled=not version_id)
    s1, s2, s3 = st.columns([2.2, 1.4, 1])
    with s1:
        query = st.text_input("Search content", placeholder="e.g. learning rate, dropout, AdamW…", key="ex_q")
    with s2:
        origins = st.multiselect("Origin", sorted(df["origin"].unique()), default=sorted(df["origin"].unique()))
    with s3:
        min_conf = st.slider("Min confidence", 0.0, 1.0, 0.0, 0.05)

    f = df[df["type"].isin(types or []) & df["origin"].isin(origins) & (df["confidence"] >= min_conf)]
    if query:
        f = f[f["content"].str.contains(query, case=False, regex=False) | f["memory_id"].str.contains(query, case=False, regex=False)]
    if version_id and only:
        f = f[f["in_version"]]
    if version_id and validity is not None and only:
        f = f[f["validity"].isin(validity)]

    k = st.columns(4)
    k[0].metric("Shown", f"{len(f)} of {len(df)}")
    k[1].metric("Verified quotes", f"{(f['match'].isin(['exact', 'normalized'])).mean():.0%}" if len(f) else "—")
    k[2].metric("Mean confidence", f"{f['confidence'].mean():.2f}" if len(f) else "—")
    k[3].metric("Tokens kept", int(f["storage_tokens"].fillna(0).sum()) if version_id else "—")

    show = f[["memory_id", "type", "content", "validity", "confidence", "importance", "origin", "source_episode",
              "timestamp", "versions", "match"]].copy()
    event = st.dataframe(
        show, hide_index=True, use_container_width=True, height=420, on_select="rerun", selection_mode="single-row",
        column_config={
            "content": st.column_config.TextColumn("Content", width="large"),
            "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.2f"),
            "importance": st.column_config.ProgressColumn("Importance", min_value=0, max_value=1, format="%.2f"),
            "timestamp": st.column_config.DatetimeColumn("Source time", format="YYYY-MM-DD HH:mm"),
            "versions": st.column_config.NumberColumn("Versions", help="How many versions kept this memory"),
            "source_episode": "Source episode", "match": "Quote match",
        })
    rows = event.selection.rows if event and event.selection else []
    st.caption("Select a row to inspect the memory, its source episode and its history.")
    if rows:
        st.divider()
        _detail(rt, show.iloc[rows[0]]["memory_id"])
