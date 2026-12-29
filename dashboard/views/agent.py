"""Page 2: Research agent (real ResearchAgent.ask with Qwen, retrieval explained)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

import common as C
from memcomp.dashboard import chat
from memcomp.dashboard.compaction import available_methods, run_compaction


SCREENSHOT = Path(__file__).resolve().parents[2] / "docs" / "dashboard" / "2_research_agent.png"


def _session_key(scope: str) -> str:
    return f"chat::{scope}"


def _show_turn(t: chat.ExplainedTurn) -> None:
    st.markdown(t.answer)
    vc = " ".join(C.chip(f"{k} × {n}", C.VALIDITY_COLORS.get(k, "#ADB5BD")) for k, n in sorted(t.validity_counts.items()))
    src = f"version `{t.version_id}`" if t.version_id else "recency fallback (no active version yet)"
    st.markdown(f"<span style='color:{C.MUTED};font-size:.8rem'>{t.context_tokens}/{t.budget_r} context tokens · "
                f"{len(t.units)} units from {C.esc(src)} · {t.seconds:.1f}s</span><br>{vc}", unsafe_allow_html=True)
    if any(u.get("validity") in ("superseded", "outdated", "historical") for u in t.units):
        st.caption("The answer had access to historical or superseded memories; they are marked as such in the context the model saw.")
    with st.expander(f"Retrieved memory and evidence ({len(t.units)})", icon=":material/library_books:"):
        if not t.units:
            st.caption("Nothing was retrieved.")
        for u in t.units:
            head = (f"<b>[{u['rank']}]</b> {C.type_chip(u.get('type'))}{C.validity_chip(u.get('validity'))}"
                    f"<span style='color:{C.MUTED};font-size:.78rem'>{C.esc(u['ref'])}"
                    + (f" · score {u['score']:.3f}" if isinstance(u.get("score"), float) else "") + "</span>")
            st.markdown(head, unsafe_allow_html=True)
            if u.get("content"):
                st.markdown(f"<div class='mc-quote'>{C.esc(u['content'])}</div>", unsafe_allow_html=True)
            for e in u.get("evidence", []):
                st.markdown(f"<span style='font-size:.8rem;color:{C.MUTED}'>source episode <code>{C.esc(e['episode_id'])}</code> · "
                            f"{C.esc(C.fmt_ts(e.get('when')))} · session <code>{C.esc(e.get('session_id'))}</code> · "
                            f"quote match: {C.esc(e.get('match'))}</span>", unsafe_allow_html=True)
                if e.get("quote"):
                    st.markdown(f"<span style='font-size:.82rem'>“{C.esc(e['quote'])}”</span>", unsafe_allow_html=True)
            st.write("")
    if t.extracted_memory_ids or t.issues:
        st.caption(f"Recorded this question as episode {t.user_episode_id} and extracted {len(t.extracted_memory_ids)} new memories"
                   + (f"; {len(t.issues)} extraction issue(s)" if t.issues else "") + ".")


def render() -> None:
    rt = C.runtime()
    scope = C.current_scope()
    C.hero("Research agent", "Ask the long-horizon research agent",
           "Questions go to the real agent: retrieval from the active memory version within R, a grounded answer from local Qwen, and full provenance.")
    if not C.require_repo(rt):
        return
    if C.is_demo():
        st.info("Live chat is not part of the hosted demo: the agent answers with a local Qwen 2.5 7B model. "
                "The screenshot shows it running on the full setup.", icon=":material/smart_toy:")
        st.image(str(SCREENSHOT), use_container_width=True)
        return
    if rt.agent is None:
        s = rt.status("llm")
        st.error(f"The research agent needs the local Qwen model, which is unavailable: {s.detail if s else 'unknown'}",
                 icon=":material/smart_toy:")
        st.code("ollama serve   # then, in another terminal:\nollama pull qwen2.5:7b", language="bash")
        return
    needs_emb = rt.repo.active_version(scope)
    if needs_emb and needs_emb.strategy not in ("uncompacted", "full_history", "truncation", "naive_summary") and rt.embedder is None:
        st.warning("The active version retrieves with embeddings, but the FAISS/embedding service is unavailable.")

    key = _session_key(scope)
    state = st.session_state.setdefault(key, {"session_id": None, "turns": []})
    active = rt.repo.active_version(scope)
    info, actions = st.columns([3, 2])
    with info:
        st.markdown(f"Scope `{C.scope_label(scope)}` · active version "
                    + (f"`{active.version_id}` ({active.strategy.replace('M-IV2', 'M-IV′')}, B={active.storage_budget_b})"
                       if active else "**none** (retrieval falls back to the newest memories)")
                    + f" · R = {rt.settings.retrieval_budget_r} tokens")
        st.caption("Each question is stored as an immutable episode and memories are extracted from it, exactly as in `memcomp chat`.")
    with actions:
        if state["session_id"]:
            with st.popover("End session and build a version", icon=":material/stop_circle:", use_container_width=True):
                methods = available_methods()
                m = st.selectbox("Method", methods, index=methods.index("M-IV2") if "M-IV2" in methods else 0, key="end_m")
                b = st.number_input("Storage budget B", 50, 20000, 400, step=50, key="end_b")
                if st.button("End session and build", type="primary", use_container_width=True):
                    with st.spinner("Ending session and building a version…"):
                        rt.agent.end_session(state["session_id"], build=False)
                        try:
                            res = run_compaction(rt.versions, rt.repo, scope, m, int(b), activate=True)
                            st.success(f"Built {res.version_id}: {res.stored_tokens}/{res.budget_b} tokens"
                                       + (", activated." if res.activated else f"; not activated: {res.activation_error}"))
                        except Exception as e:  # noqa: BLE001
                            st.error(f"Session ended, but the build failed: {type(e).__name__}: {e}")
                    st.session_state[key] = {"session_id": None, "turns": []}
                    st.cache_data.clear()
        else:
            st.caption("A new session starts with your first question.")

    for q, t in state["turns"]:
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant", avatar=":material/neurology:"):
            if isinstance(t, str):
                st.error(t)
            else:
                _show_turn(t)

    question = st.chat_input("Ask about the project's findings, decisions, open questions…")
    if not state["turns"] and not question:
        C.empty("Ask a research question",
                "For example: “What learning rate are we using now, and what was it before?” or “Which questions are still open?”")
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant", avatar=":material/neurology:"):
            with st.status("Recording the episode, extracting memories, retrieving and answering with Qwen…", expanded=False) as status:
                try:
                    if state["session_id"] is None:
                        state["session_id"] = rt.agent.start_session(scope, "dashboard").session_id
                    t = chat.ask(rt.agent, rt.repo, state["session_id"], question)
                    status.update(label=f"Answered in {t.seconds:.1f}s", state="complete")
                except Exception as e:  # noqa: BLE001
                    t = f"The agent could not answer: {type(e).__name__}: {e}"
                    status.update(label="Failed", state="error")
            if isinstance(t, str):
                st.error(t)
            else:
                _show_turn(t)
        state["turns"].append((question, t))
        st.cache_data.clear()
