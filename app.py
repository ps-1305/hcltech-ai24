"""Streamlit UI: login, ask, inspect the answer, compare documents, audit log.

    python -m policyqa.security.auth      # once: demo users (password demo123)
    python -m policyqa.ingest.build       # once: build the index
    streamlit run app.py
"""
from html import escape

import streamlit as st

import backend
from policyqa.security.auth import CAN_READ_AUDIT

ACCENT = "#0066AE"

TURN_VIEWS = [
    ("Answer", ":material/chat_bubble:"),
    ("Evaluation", ":material/fact_check:"),
    ("Citations", ":material/format_quote:"),
]
OTHER_VIEWS = [("Compare", ":material/compare_arrows:")]
AUDIT_VIEW = ("Audit log", ":material/receipt_long:")

st.set_page_config(
    page_title="Policy Q&A",
    page_icon=":material/forum:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    f"""
    <style>
    :root {{ --accent: {ACCENT}; --surface: #0d0d0d; --surface-2: #141414; --line: #232323; }}
    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"],
    [data-testid="stBottom"], [data-testid="stBottom"] > div {{ background: #000 !important; }}
    [data-testid="stHeader"] {{ height: 0; }}
    [data-testid="stToolbar"], [data-testid="stDecoration"], footer {{ display: none; }}
    .block-container {{ max-width: 1200px; padding-top: 3.5rem; padding-bottom: 7rem; }}

    h1 {{ font-weight: 600; letter-spacing: -0.02em; }}
    .app-title {{ display:flex; align-items:center; gap:.6rem; margin-bottom:1.25rem; }}
    .app-title .dot {{ width:12px; height:12px; border-radius:50%; background:var(--accent);
                       box-shadow:0 0 14px var(--accent); }}
    .app-title span.t {{ font-size:1.15rem; font-weight:600; letter-spacing:.01em; }}
    .app-title span.s {{ color:#8a8a8a; font-size:.85rem; margin-left:.4rem; }}

    [data-testid="stChatMessage"] {{
        background: var(--surface); border:1px solid var(--line);
        border-radius: 16px; padding: 1rem 1.15rem;
    }}
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{
        background: var(--accent); border-color: var(--accent);
    }}
    [data-testid="stChatMessageAvatarUser"] {{ background:#fff !important; color:var(--accent) !important; }}
    [data-testid="stChatMessageAvatarAssistant"] {{ background:var(--accent) !important; color:#fff !important; }}

    .st-key-viewnav, .st-key-qmenu {{ position: sticky; top: 3.5rem; }}
    .st-key-viewnav button {{
        width: 100%; justify-content: flex-start; border-radius: 12px;
        background: var(--surface); border:1px solid var(--line); color:#d8d8d8;
        transition: border-color .15s, background .15s;
    }}
    .st-key-viewnav button:hover {{ border-color: var(--accent); color:#fff; }}
    .st-key-viewnav button[kind="primary"] {{ background: var(--accent); border-color: var(--accent); color:#fff; }}

    .st-key-qmenu {{
        background: var(--surface); border:1px solid var(--line); border-radius: 999px;
        padding: .5rem .25rem; gap:.4rem; align-items:center;
    }}
    .st-key-qmenu button {{
        width: 2.1rem; min-height: 2.1rem; height: 2.1rem; padding: 0; border-radius: 50%;
        background: transparent; border:1px solid transparent; color:#9a9a9a; font-size:.8rem;
    }}
    .st-key-qmenu button:hover {{ border-color: var(--accent); color:#fff; }}
    .st-key-qmenu button[kind="primary"] {{ background: var(--accent); color:#fff; border-color: var(--accent); }}
    .qmenu-label {{ color:#6f6f6f; font-size:.7rem; font-weight:600; letter-spacing:.1em; text-align:center; margin-bottom:.1rem; }}

    [data-testid="stChatInput"] {{ background: var(--surface); border:1px solid var(--line); border-radius: 999px; }}
    [data-testid="stChatInput"]:focus-within {{ border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }}
    [data-testid="stChatInput"] button[kind="primary"],
    [data-testid="stChatInputSubmitButton"] {{ background: var(--accent); color:#fff; border-radius:50%; }}

    .metric-card {{ background:var(--surface-2); border:1px solid var(--line); border-radius:12px;
                    padding:.8rem 1rem; margin-bottom:.6rem; }}
    .metric-card .row {{ display:flex; justify-content:space-between; font-weight:600; }}
    .metric-card .note {{ color:#8a8a8a; font-size:.82rem; margin:.15rem 0 .5rem; }}
    .bar {{ height:6px; background:#262626; border-radius:99px; overflow:hidden; }}
    .bar > div {{ height:100%; background:var(--accent); border-radius:99px; }}

    .cite {{ border-left:3px solid var(--accent); background:var(--surface-2);
             padding:.6rem .9rem; border-radius:0 10px 10px 0; margin-bottom:.6rem; }}
    .cite .src {{ font-size:.8rem; color:#8a8a8a; margin-bottom:.25rem; }}
    .cite .src b {{ color:var(--accent); }}

    .empty {{ text-align:center; color:#8a8a8a; padding:5rem 1rem; }}
    .empty h2 {{ color:#ededed; font-weight:600; margin-bottom:.4rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)

state = st.session_state
state.setdefault("turns", [])
state.setdefault("selected", 0)
state.setdefault("view", "Answer")

st.markdown(
    '<div class="app-title"><div class="dot"></div><span class="t">Policy Q&amp;A</span>'
    '<span class="s">Answers only from your policy documents, with sources</span></div>',
    unsafe_allow_html=True,
)

if "user" not in state:                       # login gate: the role comes from here, never from a question
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid, st.form("login"):
        u = st.text_input("Username")
        p = st.text_input("Password", type="password")
        if st.form_submit_button("Log in", width="stretch"):
            role = backend.login(u, p)
            if role:
                state.update(user=u, role=role)
                st.rerun()
            st.error("Wrong username or password.")
    st.stop()

VIEWS = TURN_VIEWS + OTHER_VIEWS + ([AUDIT_VIEW] if state.role in CAN_READ_AUDIT else [])
NAMES = [v[0] for v in VIEWS]
TURN_NAMES = [v[0] for v in TURN_VIEWS]


def render_feedback(turn: dict) -> None:
    if turn.get("rated"):
        st.caption("Thanks, feedback saved.")
        return
    up, down, _ = st.columns([1, 1, 8])
    for col, label, rating in ((up, ":material/thumb_up:", 1), (down, ":material/thumb_down:", -1)):
        if col.button(label, key=f"fb_{turn['request_id']}_{rating}"):
            backend.save_feedback(turn["request_id"], state.user, rating)
            turn["rated"] = True
            st.rerun()


def render_compare() -> None:
    docs = backend.visible_docs(state.role)
    ids = list(docs)
    a = st.selectbox("Old version", ids, format_func=docs.get,
                     index=ids.index("antifraud-fy2026") if "antifraud-fy2026" in ids else 0)
    b = st.selectbox("New version", ids, format_func=docs.get,
                     index=ids.index("antifraud-fy2027") if "antifraud-fy2027" in ids else 0)
    section = st.text_input("Only sections containing (optional)")
    if st.button("Compare"):
        rows = [r for r in backend.compare(state.role, a, b, section) if r["status"] != "same"]
        if not rows:
            st.caption("No differences found.")
        for row in rows:
            with st.expander(f"{row['section']}: {row['status']}"):
                for ch in row["changes"][:50]:
                    st.markdown(f"- **{ch['change']}**: ~~{ch['old']}~~ → {ch['new']}")


def render_audit() -> None:
    st.dataframe(backend.audit_rows(state.role), width="stretch")


def render_turn(turn: dict, view: str) -> None:
    with st.chat_message("user"):
        st.markdown(turn["question"])

    with st.chat_message("assistant"):
        if view == "Answer":
            st.markdown(turn["answer"])
            if turn["version_note"]:
                st.warning(turn["version_note"])
            for c in turn["conflicts"]:
                st.error(f"Conflict: {c}")
            st.caption(f"Request {turn['request_id']} · {turn['seconds']} s · not legal or compliance advice")
            render_feedback(turn)
        elif view == "Evaluation":
            for m in turn["evaluation"]:
                pct = int(m["score"] * 100)
                st.markdown(
                    f'<div class="metric-card"><div class="row"><span>{m["metric"]}</span>'
                    f"<span>{pct}%</span></div><div class='note'>{escape(m['note'])}</div>"
                    f'<div class="bar"><div style="width:{pct}%"></div></div></div>',
                    unsafe_allow_html=True,
                )
        else:
            if not turn["citations"]:
                st.caption("No citations for this answer.")
            for c in turn["citations"]:
                st.markdown(
                    f'<div class="cite"><div class="src"><b>[{c["id"]}]</b> {escape(c["source"])} '
                    f'· {escape(c["location"])} · match {int(c["match"] * 100)}%</div>{escape(c["excerpt"])}</div>',
                    unsafe_allow_html=True,
                )


has_answer = bool(state.turns)
state.selected = min(state.selected, max(len(state.turns) - 1, 0))
if state.view not in NAMES:
    state.view = "Answer"

if has_answer:
    nav_col, chat_col, menu_col = st.columns([1.5, 8, 0.6], gap="medium")
else:
    nav_col, chat_col = st.columns([1.5, 8.6], gap="medium")

with nav_col:
    with st.container(key="viewnav"):
        for name, icon in VIEWS:
            if st.button(
                name,
                icon=icon,
                key=f"view_{name}",
                type="primary" if state.view == name else "secondary",
                width="stretch",
            ):
                state.view = name
                st.rerun()
        st.caption(f"{state.user} · {state.role}")
        if st.button("Log out", key="logout", width="stretch"):
            state.clear()
            st.rerun()

if has_answer:
    with menu_col:
        with st.container(key="qmenu"):
            st.markdown('<div class="qmenu-label">Q</div>', unsafe_allow_html=True)
            for i, t in enumerate(state.turns):
                if st.button(
                    str(i + 1),
                    key=f"q_{i}",
                    help=t["question"],
                    type="primary" if state.selected == i else "secondary",
                ):
                    state.selected = i
                    if state.view not in TURN_NAMES:
                        state.view = "Answer"
                    st.rerun()

with chat_col:
    if state.view == "Compare":
        render_compare()
    elif state.view == "Audit log":
        render_audit()
    elif has_answer:
        render_turn(state.turns[state.selected], state.view)
    else:
        st.markdown(
            '<div class="empty"><h2>What would you like to know?</h2>'
            "Ask a question below. Answer, Evaluation and Citations appear once the first answer is ready.</div>",
            unsafe_allow_html=True,
        )

prompt = st.chat_input("Ask a question about the policies")

if prompt:
    question = prompt.strip()
    if question:
        with chat_col, st.spinner("Searching the policies..."):
            result = backend.answer_question(question, state.user, state.role)
        state.turns.append({"question": question, **result})
        state.selected = len(state.turns) - 1
        state.view = "Answer"
    st.rerun()
