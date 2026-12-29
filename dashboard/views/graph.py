"""Page 4: Knowledge graph of a memory version."""
from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common as C
from memcomp.dashboard import graphview as G
from memcomp.dashboard import queries as Q
from views.explorer import _versions, version_options

SOURCE_LABEL = {"neo4j": ("ok", "Neo4j projection"), "networkx": ("fallback", "NetworkX projection"),
                "mysql": ("off", "MySQL snapshot (authoritative)")}


def _figure(gd: G.GraphData, pos, rels: set[str], types: set[str], color_by: str, focus: str | None) -> go.Figure:
    nodes = [n for n in gd.nodes if n.get("type") in types and n["memory_id"] in pos]
    keep = {n["memory_id"] for n in nodes}
    fig = go.Figure()
    for rel in G.RELATIONS:
        if rel not in rels:
            continue
        es = [e for e in gd.edges if e["rel"] == rel and e["src"] in keep and e["dst"] in keep]
        if not es:
            continue
        xs, ys, mx, my, txt = [], [], [], [], []
        for e in es:
            (x0, y0), (x1, y1) = pos[e["src"]], pos[e["dst"]]
            xs += [x0, x1, None]
            ys += [y0, y1, None]
            # arrowhead marker 80% along the edge, pointing at the target
            mx.append(x0 + 0.8 * (x1 - x0))
            my.append(y0 + 0.8 * (y1 - y0))
            txt.append(f"{e['src']} —{rel}→ {e['dst']}<br>origin {e.get('origin')} · confidence {e.get('confidence')}")
        hl = focus is not None
        width = [3 if hl and focus in (e["src"], e["dst"]) else 1.6 for e in es]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=C.REL_COLORS[rel], width=max(width)),
                                 opacity=0.75, hoverinfo="skip", name=rel, legendgroup=rel))
        angles = [math.degrees(math.atan2(pos[e["dst"]][1] - pos[e["src"]][1], pos[e["dst"]][0] - pos[e["src"]][0]))
                  for e in es]
        fig.add_trace(go.Scatter(x=mx, y=my, mode="markers", marker=dict(symbol="triangle-right", size=9,
                                 color=C.REL_COLORS[rel], angle=[-a for a in angles]),
                                 hovertext=txt, hoverinfo="text", showlegend=False, legendgroup=rel))
    if nodes:
        colors = [C.TYPE_COLORS.get(n.get("type"), "#868E96") if color_by == "Type"
                  else C.VALIDITY_COLORS.get(n.get("validity"), "#ADB5BD") for n in nodes]
        sizes = [16 + 20 * float(n.get("importance") or 0) for n in nodes]
        labels = [((n.get("content") or "")[:26] + ("…" if len(n.get("content") or "") > 26 else "")) if len(nodes) <= 40 else ""
                  for n in nodes]
        lines = [dict(width=3, color=C.INK) if n["memory_id"] == focus else dict(width=1, color="#fff") for n in nodes]
        hover = [f"<b>{n.get('type')}</b> · {n.get('validity')}<br>{(n.get('content') or '')[:140]}<br>"
                 f"<span style='font-size:11px'>{n['memory_id']} · importance {float(n.get('importance') or 0):.2f}</span>"
                 for n in nodes]
        fig.add_trace(go.Scatter(
            x=[pos[n["memory_id"]][0] for n in nodes], y=[pos[n["memory_id"]][1] for n in nodes], mode="markers+text",
            text=labels, textposition="top center", textfont=dict(size=10, color=C.MUTED),
            marker=dict(size=sizes, color=colors, line=dict(width=[l["width"] for l in lines], color=[l["color"] for l in lines])),
            customdata=[n["memory_id"] for n in nodes], hovertext=hover, hoverinfo="text", name="memories",
            showlegend=False))
    xs_ = [p[0] for p in pos.values()] or [0]
    ys_ = [p[1] for p in pos.values()] or [0]
    pad_x, pad_y = 0.25 + 0.08 * (max(xs_) - min(xs_)), 0.15 + 0.08 * (max(ys_) - min(ys_))
    fig.update_xaxes(range=[min(xs_) - pad_x, max(xs_) + pad_x])
    fig.update_yaxes(range=[min(ys_) - pad_y, max(ys_) + pad_y])
    fig.update_layout(**{**C.PLOTLY_LAYOUT, "margin": dict(l=0, r=0, t=10, b=0),
                         "legend": dict(orientation="h", y=1.02, x=0, title=None)},
                      height=560, dragmode="pan", 
                      hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


@st.cache_data(ttl=60, show_spinner="Loading the graph…")
def _graph(version_id: str, _rt_id: int) -> G.GraphData:
    rt = C.runtime()
    return G.load_graph(rt.repo, rt.graph, version_id)


def render() -> None:
    rt = C.runtime()
    scope = C.current_scope()
    C.hero("Knowledge graph", "Memories and how they relate",
           "Nodes are retained memories; edges are SUPPORTS, CONTRADICTS, SUPERSEDES, DEPENDS_ON, DERIVED_FROM and RELATED links kept by the version.")
    if not C.require_repo(rt):
        return
    vf = _versions(scope, id(rt))
    active = rt.repo.active_version(scope)
    opts, labels = version_options(vf, active.version_id if active else None)
    opts = [o for o in opts if o]
    if not opts:
        C.empty("No ready versions in this scope", "Build one on the Memory compaction page to see its graph.")
        return
    # prefer a version that actually has edges when the active one has none
    fallback = active.version_id if active and active.version_id in opts else opts[0]
    if C.is_demo():  # open the demo on a graph with relations; the active version keeps none
        fallback = next((o for o in opts if vf.loc[vf.version_id == o, "strategy"].iloc[0] == "M-IV"), fallback)
    default = opts.index(C.linked_version(opts, fallback))
    version_id = st.selectbox("Version", opts, index=default, format_func=labels.get)
    gd = _graph(version_id, id(rt))
    state, label = SOURCE_LABEL[gd.source]
    note = gd.note
    if C.is_demo() and gd.source == "mysql":  # same snapshot code path, but the demo store is SQLite
        label, note = "SQLite snapshot", "The demo reads the stored version directly; no graph database is running."
    neo = rt.status("neo4j")
    st.markdown(f"Read from {C.pill(state, label)} " + (f"<span style='color:{C.MUTED};font-size:.8rem'>{C.esc(note)}</span>" if note else ""),
                unsafe_allow_html=True)
    if gd.source != "neo4j" and neo and not neo.ok:
        st.caption(f"Neo4j is unavailable ({neo.detail}); the same nodes and edges come from the store it is projected from.")

    present = sorted({e["rel"] for e in gd.edges})
    c1, c2, c3 = st.columns([2.2, 2.2, 1])
    with c1:
        rels = st.pills("Relations", G.RELATIONS, selection_mode="multi", default=present or G.RELATIONS, key="g_rels")
    with c2:
        types = st.pills("Memory types", Q.MEMORY_TYPES, selection_mode="multi", default=Q.MEMORY_TYPES, key="g_types")
    with c3:
        color_by = st.radio("Colour by", ["Type", "Validity"], horizontal=True)
    hide_isolated = st.toggle("Hide memories without relations", value=len(gd.edges) >= 8)

    k = st.columns(4)
    k[0].metric("Nodes", len(gd.nodes))
    k[1].metric("Edges", len(gd.edges))
    counts = pd.Series([e["rel"] for e in gd.edges]).value_counts()
    k[2].metric("Relation types", len(counts), ", ".join(f"{r.title().replace('_', ' ')} {n}" for r, n in counts.items()) or None,
                delta_color="off", delta_arrow="off")
    k[3].metric("Contradictions", int(counts.get("CONTRADICTS", 0)))

    if not gd.edges:
        st.info("This version keeps no relation edges. The methods that store relations are M-IV and M-IV′; "
                "M-I to M-III keep only extraction-time links, which this version does not have.", icon=":material/info:")

    rel_set = set(rels or [])
    pos = G.layout(gd, rel_set)
    if hide_isolated and gd.edges:
        linked = {e["src"] for e in gd.edges if e["rel"] in rel_set} | {e["dst"] for e in gd.edges if e["rel"] in rel_set}
        pos = {k_: v for k_, v in pos.items() if k_ in linked}
    focus = st.session_state.get("g_focus")
    fig = _figure(gd, pos, rel_set, set(types or []), color_by, focus)
    left, right = st.columns([2.3, 1], gap="medium")
    with left:
        event = st.plotly_chart(fig, use_container_width=True, on_select="rerun", selection_mode=("points",),
                                key="g_chart", config={"scrollZoom": True, "displaylogo": False})
        C.legend((C.TYPE_COLORS if color_by == "Type" else C.VALIDITY_COLORS).items())
    picked = None
    if event and event.selection and event.selection.points:
        pt = event.selection.points[0]
        picked = pt.get("customdata") if isinstance(pt, dict) else None
        if isinstance(picked, list):
            picked = picked[0]
    with right:
        ids = [n["memory_id"] for n in gd.nodes]
        content = {n["memory_id"]: n for n in gd.nodes}
        if picked in ids:
            st.session_state["g_focus"] = picked
        sel = st.selectbox("Inspect memory", [None] + ids,
                           index=([None] + ids).index(st.session_state.get("g_focus")) if st.session_state.get("g_focus") in ids else 0,
                           format_func=lambda i: "Click a node or choose…" if i is None else Q.short(i, content[i].get("content") or "", 48))
        if sel != st.session_state.get("g_focus"):
            st.session_state["g_focus"] = sel
            st.rerun()
        if sel:
            n = content[sel]
            st.markdown(f"{C.type_chip(n.get('type'))}{C.validity_chip(n.get('validity'))}", unsafe_allow_html=True)
            st.markdown(f"<div class='mc-quote'>{C.esc(n.get('content'))}</div>", unsafe_allow_html=True)
            st.caption(f"{sel} · importance {float(n.get('importance') or 0):.2f} · origin {n.get('origin')}")
            nb = G.neighbourhood(gd, sel)
            st.markdown(f"**Connections ({len(nb)})**")
            for e in nb:
                arrow = "→" if e["direction"] == "out" else "←"
                st.markdown(f"{C.chip(e['rel'], C.REL_COLORS.get(e['rel'], '#ADB5BD'))} {arrow} "
                            f"{C.type_chip(e['other_type'])}<span style='font-size:.85rem'>{C.esc((e['other_content'] or '')[:110])}</span>",
                            unsafe_allow_html=True)
            st.markdown("**Evidence**")
            try:
                d = Q.memory_detail(rt.repo, sel)
                for item in d.evidence:
                    e, ep = item["evidence"], item["episode"]
                    st.caption(f"{ep.episode_id} · {C.fmt_ts(ep.when)} · match {e.match.value}")
                    st.markdown(f"<div class='mc-episode'>{C.highlight(ep.content, e.span_start, e.span_end)}</div>",
                                unsafe_allow_html=True)
                for p in d.parents:
                    st.caption(f"derived from {p.memory_id}: {p.content[:120]}")
                if not d.evidence and not d.parents:
                    st.caption("No evidence recorded.")
            except Exception as ex:  # noqa: BLE001
                st.caption(f"Evidence unavailable: {ex}")
