"""Memory Compaction Research Agent — dashboard entry point.

    .venv/bin/memcomp dashboard            # or: .venv/bin/streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Memory Compaction Research", page_icon=":material/neurology:", layout="wide",
                   initial_sidebar_state="expanded")

import common  # noqa: E402
from views import agent, compaction, evaluation, explorer, graph, overview  # noqa: E402

st.markdown(common.CSS, unsafe_allow_html=True)
rt = common.runtime()

pages = [
    st.Page(overview.render, title="System overview", icon=":material/dashboard:", default=True),
    st.Page(agent.render, title="Research agent", icon=":material/forum:", url_path="agent"),
    st.Page(explorer.render, title="Memory explorer", icon=":material/manage_search:", url_path="memories"),
    st.Page(graph.render, title="Knowledge graph", icon=":material/hub:", url_path="graph"),
    st.Page(compaction.render, title="Memory compaction", icon=":material/compress:", url_path="compaction"),
    st.Page(evaluation.render, title="Evaluation & results", icon=":material/monitoring:", url_path="results"),
]
nav = st.navigation(pages)
common.sidebar(rt)
nav.run()
