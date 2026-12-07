"""Streamlit UI: login, ask, compare versions, audit log.

    python -m policyqa.security.auth      # once: create demo users (password demo123)
    python -m policyqa.ingest.build       # once: build the index
    streamlit run app.py
"""
from __future__ import annotations

import asyncio

import streamlit as st

from policyqa.answer.compare import compare_documents
from policyqa.answer.pipeline import Assistant, load_parts, make_llm
from policyqa.security.auth import CAN_READ_AUDIT, ROLE_ACCESS, login

st.set_page_config(page_title="Policy Q&A", layout="wide")


@st.cache_resource
def parts():
    return load_parts()


def login_box():
    st.title("Policy Q&A and Compliance Evidence Assistant")
    with st.form("login"):
        u = st.text_input("Username")
        p = st.text_input("Password", type="password")
        if st.form_submit_button("Log in"):
            role = login(u, p)
            if role:
                st.session_state.update(user=u, role=role)
                st.rerun()
            st.error("Wrong username or password.")


def show_answer(r: dict):
    if r["status"] == "answered":
        st.markdown(r["answer"])
        if r["version_note"]:
            st.warning(r["version_note"])
        for c in r["conflicts"]:
            st.error(f"Conflict: {c}")
        st.caption("Sources")
        for c in r["citations"]:
            with st.expander(f"[{c['n']}] {c['doc']} (v{c['version']}, {c['status']}), {c['section']}, page {c['page']}"):
                st.markdown(f"> {c['quote']}")
                st.code(c["evidence_id"], language=None)
    else:
        st.info(r["answer"])
        if r["missing"]:
            st.caption(f"Missing: {r['missing']}")
    st.caption(f"Request {r['request_id']} · {r['seconds']} s · not legal or compliance advice")


def ask_tab(index, registry, audit):
    q = st.chat_input("Ask about a policy")
    if q:
        assistant = Assistant(index, make_llm(), registry, audit)
        with st.spinner("Searching the policies..."):
            st.session_state.last = asyncio.run(assistant.ask(q, st.session_state.user, st.session_state.role))
        st.session_state.last_q = q
    r = st.session_state.get("last")
    if r:
        st.markdown(f"**{st.session_state.last_q}**")
        show_answer(r)
        with st.form(f"fb-{r['request_id']}"):
            rating = st.radio("Was this useful?", ["👍", "👎"], horizontal=True)
            comment = st.text_input("Comment (optional)")
            if st.form_submit_button("Send feedback"):
                audit.add_feedback(r["request_id"], st.session_state.user, 1 if rating == "👍" else -1, comment)
                st.success("Thanks, saved.")


def compare_tab(index, registry):
    allowed = ROLE_ACCESS[st.session_state.role]
    docs = {d["doc_id"]: f"{d['title']} ({d['version']})" for d in registry if d["visibility"] in allowed}
    a = st.selectbox("Old", list(docs), format_func=docs.get, index=list(docs).index("antifraud-fy2026")
                     if "antifraud-fy2026" in docs else 0)
    b = st.selectbox("New", list(docs), format_func=docs.get, index=list(docs).index("antifraud-fy2027")
                     if "antifraud-fy2027" in docs else 0)
    f = st.text_input("Only sections containing (optional)")
    if st.button("Compare"):
        for row in compare_documents(index, a, b, f):
            if row["status"] == "same":
                continue
            with st.expander(f"{row['section']}: {row['status']}"):
                for ch in row["changes"][:50]:
                    st.markdown(f"- **{ch['change']}**: ~~{ch['old']}~~ → {ch['new']}")


def audit_tab(audit):
    st.dataframe(audit.rows(st.session_state.role), width="stretch")


def main():
    if "user" not in st.session_state:
        login_box()
        return
    index, registry, audit = parts()
    with st.sidebar:
        st.write(f"**{st.session_state.user}** ({st.session_state.role})")
        if st.button("Log out"):
            st.session_state.clear()
            st.rerun()
    names = ["Ask", "Compare"] + (["Audit log"] if st.session_state.role in CAN_READ_AUDIT else [])
    tabs = st.tabs(names)
    with tabs[0]:
        ask_tab(index, registry, audit)
    with tabs[1]:
        compare_tab(index, registry)
    if len(tabs) > 2:
        with tabs[2]:
            audit_tab(audit)


main()
