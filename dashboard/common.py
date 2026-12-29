"""Shared UI pieces: theme CSS, colours, cached runtime, scope selection, empty and error states."""
from __future__ import annotations

import html
from typing import Iterable

import streamlit as st

from memcomp.dashboard.demo import is_demo
from memcomp.dashboard.runtime import Runtime, build_runtime

BLUE, LAVENDER, INK, MUTED = "#3B5BDB", "#9775FA", "#1E2240", "#636985"

TYPE_COLORS = {
    "Fact": "#4C6EF5", "Decision": "#7950F2", "Evidence": "#15AABF",
    "Hypothesis": "#F59F00", "Question": "#E64980", "Contradiction": "#FA5252",
    "Episode": "#868E96", "Summary": "#A9A3C9",
}
VALIDITY_COLORS = {
    "current": "#2F9E44", "superseded": "#868E96", "outdated": "#E8590C",
    "unresolved": "#F08C00", "historical": "#5C7CFA",
}
REL_COLORS = {
    "SUPPORTS": "#2F9E44", "CONTRADICTS": "#FA5252", "SUPERSEDES": "#7950F2",
    "DEPENDS_ON": "#F59F00", "DERIVED_FROM": "#15AABF", "RELATED": "#ADB5BD",
}
METHOD_COLORS = {"M-I": "#74C0FC", "M-II": "#4C6EF5", "M-III": "#9775FA", "M-IV": "#E64980",
                 "M-IV′": "#C2255C", "naive_summary": "#F59F00", "truncation": "#ADB5BD",
                 "uncompacted": "#495057", "full_history": "#868E96"}

CSS = f"""
<style>
:root {{ --mc-blue: {BLUE}; --mc-lav: {LAVENDER}; --mc-ink: {INK}; --mc-muted: {MUTED}; }}
.block-container {{ padding-top: 1.6rem; max-width: 1280px; }}
h1, h2, h3 {{ color: var(--mc-ink); letter-spacing: -0.01em; }}
.mc-hero {{ border-radius: 14px; padding: 18px 22px; margin-bottom: 14px;
  background: linear-gradient(120deg, #EDF2FF 0%, #F3F0FF 60%, #F8F0FC 100%); border: 1px solid #E5E3F7; }}
.mc-hero h1 {{ font-size: 1.55rem; margin: 0 0 4px 0; padding: 0; }}
.mc-hero p {{ margin: 0; color: var(--mc-muted); font-size: 0.95rem; }}
.mc-eyebrow {{ text-transform: uppercase; letter-spacing: .08em; font-size: .72rem; font-weight: 600; color: var(--mc-blue); }}
.mc-card {{ background: #FFFFFF; border: 1px solid #E6E8F2; border-radius: 12px; padding: 14px 16px; height: 100%; }}
.mc-card .lbl {{ color: var(--mc-muted); font-size: .8rem; }}
.mc-card .val {{ font-size: 1.6rem; font-weight: 600; color: var(--mc-ink); line-height: 1.25; font-variant-numeric: tabular-nums; }}
.mc-card .sub {{ color: var(--mc-muted); font-size: .78rem; margin-top: 2px; overflow-wrap: anywhere; }}
.mc-pill {{ display: inline-block; padding: 1px 9px; border-radius: 999px; font-size: .74rem; font-weight: 600; margin-right: 4px; }}
.mc-ok {{ background: #EBFBEE; color: #2B8A3E; }}
.mc-fallback {{ background: #FFF4E6; color: #D9480F; }}
.mc-down {{ background: #FFF5F5; color: #C92A2A; }}
.mc-off {{ background: #F1F3F5; color: #495057; }}
.mc-chip {{ display: inline-block; padding: 1px 8px; border-radius: 6px; font-size: .74rem; font-weight: 600; color: #fff; margin: 0 4px 2px 0; }}
.mc-quote {{ border-left: 3px solid var(--mc-lav); background: #F8F7FF; padding: 8px 12px; border-radius: 4px; font-size: .9rem; }}
.mc-episode {{ background: #F8F9FA; border: 1px solid #E9ECEF; border-radius: 8px; padding: 10px 12px; font-size: .88rem; white-space: pre-wrap; }}
.mc-episode mark {{ background: #E5DBFF; padding: 0 2px; border-radius: 3px; }}
.mc-empty {{ border: 1px dashed #C5CAE9; border-radius: 12px; padding: 22px; text-align: center; color: var(--mc-muted); background: #FBFBFF; }}
div[data-testid="stMetric"] {{ background: #fff; border: 1px solid #E6E8F2; border-radius: 12px; padding: 10px 14px; }}
section[data-testid="stSidebar"] {{ background: #F7F6FD; }}
</style>
"""

PLOTLY_LAYOUT = dict(template="plotly_white", font=dict(family="Inter, -apple-system, Segoe UI, sans-serif", size=13, color=INK),
                     margin=dict(l=10, r=10, t=36, b=10), legend=dict(orientation="h", y=-0.18),
                     colorway=[BLUE, LAVENDER, "#15AABF", "#F59F00", "#E64980", "#2F9E44", "#868E96"])


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def hero(eyebrow: str, title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="mc-hero"><div class="mc-eyebrow">{esc(eyebrow)}</div><h1>{esc(title)}</h1>'
                f'<p>{esc(subtitle)}</p></div>', unsafe_allow_html=True)


def card(label: str, value, sub: str = "") -> None:
    st.markdown(f'<div class="mc-card"><div class="lbl">{esc(label)}</div><div class="val">{esc(value)}</div>'
                f'<div class="sub">{esc(sub)}</div></div>', unsafe_allow_html=True)


def pill(state: str, text: str | None = None) -> str:
    cls = {"ok": "mc-ok", "fallback": "mc-fallback", "down": "mc-down"}.get(state, "mc-off")
    return f'<span class="mc-pill {cls}">{esc(text or state)}</span>'


def chip(text: str, color: str) -> str:
    return f'<span class="mc-chip" style="background:{color}">{esc(text)}</span>'


def type_chip(t: str | None) -> str:
    return chip(t or "?", TYPE_COLORS.get(t or "", "#868E96"))


def validity_chip(v: str | None) -> str:
    return chip(v or "n/a", VALIDITY_COLORS.get(v or "", "#ADB5BD"))


def empty(title: str, body: str = "", code: str | None = None) -> None:
    st.markdown(f'<div class="mc-empty"><b>{esc(title)}</b><br>{esc(body)}</div>', unsafe_allow_html=True)
    if code:
        st.code(code, language="bash")


def highlight(text: str, start: int | None, end: int | None) -> str:
    if start is None or end is None or not (0 <= start < end <= len(text)):
        return esc(text)
    return f"{esc(text[:start])}<mark>{esc(text[start:end])}</mark>{esc(text[end:])}"


def fmt_ts(ts) -> str:
    try:
        return ts.strftime("%Y-%m-%d %H:%M")
    except AttributeError:
        return "—" if ts is None else str(ts)


# --------------------------------------------------------------------------- runtime + scope
@st.cache_resource(show_spinner="Loading the demo data…" if is_demo() else "Connecting to MySQL, Neo4j, FAISS and Ollama…")
def get_runtime() -> Runtime:
    return build_runtime(with_embedder=not is_demo(), with_llm=not is_demo())


def reconnect() -> None:
    get_runtime.clear()
    st.cache_data.clear()


def runtime() -> Runtime:
    return get_runtime()


def require_repo(rt: Runtime) -> bool:
    """Show a clear error state when the authoritative store is unavailable."""
    if rt.repo is not None:
        return True
    db = rt.status("database")
    tok = rt.status("tokenizer")
    st.error("The memory store is not available, so this page has nothing to show.", icon=":material/database_off:")
    if db and not db.ok:
        st.markdown(f"**Database** ({esc(db.backend)}): {esc(db.detail)}")
        if "Access denied" in db.detail:
            st.info("MySQL is reachable but rejected the login. The password in `.env` must match the one the "
                    "MySQL data volume was created with. Update `.env` (or reset the user's password inside the "
                    "container), then press **Reconnect** in the sidebar.", icon=":material/key:")
    if tok and not tok.ok:
        st.markdown(f"**Tokenizer**: {esc(tok.detail)}")
    st.caption("To explore without MySQL, start the dashboard on a separate SQLite development database:")
    st.code("DB_BACKEND=sqlite SQLITE_PATH=data/dashboard_dev.db GRAPH_BACKEND=networkx .venv/bin/memcomp dashboard",
            language="bash")
    return False


@st.cache_data(ttl=30, show_spinner=False)
def _scopes(_rt_id: int):
    from memcomp.dashboard.queries import list_scopes
    return list_scopes(runtime().repo)


def scopes_frame(rt: Runtime):
    return _scopes(id(rt))


def current_scope() -> str | None:
    return st.session_state.get("scope")


def scope_label(scope: str) -> str:
    return scope if len(scope) <= 46 else scope[:22] + "…" + scope[-20:]


def sidebar(rt: Runtime) -> None:
    with st.sidebar:
        if is_demo():
            st.info("Hosted demo with prebuilt data. Live chat and new compaction runs need the local setup.")
        st.markdown('<div class="mc-eyebrow">Research memory</div>', unsafe_allow_html=True)
        if rt.repo is not None:
            df = scopes_frame(rt)
            if len(df):
                options = df["scope_id"].tolist()
                default = rt.settings.default_scope if rt.settings.default_scope in options else options[0]
                linked = st.query_params.get("scope")  # shareable links: ?scope=<scope_id>
                if linked in options and not st.session_state.get("_scope_from_link"):
                    st.session_state["scope"], st.session_state["_scope_from_link"] = linked, True
                if st.session_state.get("scope") not in options:
                    st.session_state["scope"] = default
                st.selectbox("Project scope", options, key="scope", format_func=scope_label,
                             help="A scope is one research project: its sessions, episodes, memories and versions.")
                row = df[df.scope_id == st.session_state["scope"]].iloc[0]
                st.caption(f"{row.episodes} episodes · {row.memories} memories · {row.versions} versions")
            else:
                st.session_state["scope"] = rt.settings.default_scope
                st.caption(f"No data yet. New sessions go to scope `{rt.settings.default_scope}`.")
        st.markdown("**Services**")
        names = {"database": "Database", "neo4j": "Neo4j", "faiss": "FAISS", "llm": "Qwen (Ollama)"}
        for key, label in names.items():
            s = rt.status(key)
            if s:
                st.markdown(f"{pill(s.state)} {esc(label)} <span style='color:{MUTED};font-size:.78rem'>{esc(s.backend)}</span>",
                            unsafe_allow_html=True)
        if st.button("Reconnect", icon=":material/refresh:", use_container_width=True):
            reconnect()
            st.rerun()


def linked_version(options: list, fallback):
    """Default version for a selector: ?version=<id> from the URL if it is one of the options."""
    v = st.query_params.get("version")
    return v if v in options else fallback


def frame_or_empty(df, title: str, body: str = "") -> bool:
    if df is None or not len(df):
        empty(title, body)
        return False
    return True


def legend(items: Iterable[tuple[str, str]]) -> None:
    st.markdown(" ".join(chip(k, c) for k, c in items), unsafe_allow_html=True)
