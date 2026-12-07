"""Streamlit UI: login, ask, inspect the answer, compare documents, audit log.

    python -m policyqa.security.auth      # once: demo users (password demo123)
    python -m policyqa.ingest.build       # once: build the index
    streamlit run app.py
"""
from html import escape

import streamlit as st

import backend
from policyqa.security.auth import CAN_READ_AUDIT, CAN_UPLOAD

ACCENT = "#2B7FD6"

TURN_VIEWS = [
    ("Answer", ":material/chat_bubble:"),
    ("Evaluation", ":material/fact_check:"),
    ("Citations", ":material/format_quote:"),
]
TOOL_VIEWS = [("Compare", ":material/compare_arrows:")]
AUDIT_VIEW = ("Audit log", ":material/receipt_long:")
UPLOAD_VIEW = ("Upload", ":material/upload_file:")

SUGGESTIONS = [
    "Within how many days must a customer grievance be resolved?",
    "What is the time limit for filing a sexual harassment complaint?",
    "Which email address can I use to raise a whistle blower concern?",
]

st.set_page_config(page_title="Policy Q&A", page_icon=":material/policy:", layout="wide",
                   initial_sidebar_state="collapsed")

CSS = """
<style>
:root { --accent: __ACCENT__; --bg: #0b0d10; --surface: #12161b; --surface-2: #181d24;
        --line: #232a33; --text: #e6e9ee; --muted: #8b95a3; --ok: #3fb68b; --warn: #d9a441; --bad: #e0675d; }
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"],
[data-testid="stBottom"], [data-testid="stBottom"] > div { background: var(--bg) !important; }
html, body, .stApp { font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif; color: var(--text); }
[data-testid="stHeader"] { height: 0; }
[data-testid="stToolbar"], [data-testid="stDecoration"], footer { display: none; }
.block-container { max-width: 1280px; padding-top: 2.2rem; padding-bottom: 8rem; }

/* title bar */
.app-title { display: flex; align-items: center; gap: .7rem; padding-bottom: 1rem; margin-bottom: 1.4rem;
             border-bottom: 1px solid var(--line); }
.app-title .dot { width: 11px; height: 11px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 12px var(--accent); }
.app-title .t { font-size: 1.1rem; font-weight: 650; letter-spacing: .01em; }
.app-title .s { color: var(--muted); font-size: .85rem; margin-left: .5rem; }

/* left navigation and history rail */
.nav-label { color: var(--muted); font-size: .68rem; font-weight: 650; letter-spacing: .12em;
             margin: 1.1rem 0 .45rem .2rem; }
.nav-label:first-child { margin-top: 0; }
.st-key-viewnav, .st-key-qmenu { position: sticky; top: 2.2rem; }
.st-key-viewnav button, .st-key-qmenu button {
    width: 100%; justify-content: flex-start; text-align: left; border-radius: 10px; min-height: 2.35rem;
    background: transparent; border: 1px solid transparent; color: #c3cad4; font-size: .9rem;
    transition: background .15s, border-color .15s, color .15s; }
.st-key-viewnav button:hover, .st-key-qmenu button:hover { background: var(--surface-2); border-color: var(--line); color: #fff; }
.st-key-viewnav button[kind="primary"], .st-key-qmenu button[kind="primary"],
.st-key-viewnav button[data-testid="stBaseButton-primary"], .st-key-qmenu button[data-testid="stBaseButton-primary"] {
    background: rgba(43,127,214,.16); border-color: rgba(43,127,214,.55); color: #fff; }
.st-key-viewnav button > div, .st-key-qmenu button > div { justify-content: flex-start !important; width: 100%; }
.st-key-qmenu button p { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: .85rem; }
.userchip { display: flex; align-items: center; gap: .6rem; margin: 1.4rem 0 .5rem; padding: .6rem .7rem;
            background: var(--surface); border: 1px solid var(--line); border-radius: 12px; }
.userchip .av { width: 30px; height: 30px; border-radius: 50%; background: var(--accent); color: #fff;
                display: flex; align-items: center; justify-content: center; font-weight: 650; font-size: .85rem; }
.userchip b { display: block; font-size: .88rem; line-height: 1.1; }
.userchip span { color: var(--muted); font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; }

/* conversation */
[data-testid="stChatMessage"] { background: var(--surface); border: 1px solid var(--line);
                                border-radius: 14px; padding: 1rem 1.2rem; margin-bottom: .8rem; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { background: #0f2236; border-color: #1c3a5c; }
[data-testid="stChatMessageAvatarUser"] { background: #fff !important; color: var(--accent) !important; }
[data-testid="stChatMessageAvatarAssistant"] { background: var(--accent) !important; color: #fff !important; }
.chips { display: flex; flex-wrap: wrap; gap: .4rem; margin-bottom: .7rem; }
.chip { font-size: .72rem; padding: .18rem .6rem; border-radius: 999px; border: 1px solid var(--line);
        color: var(--muted); background: var(--surface-2); }
.chip.ok { color: var(--ok); border-color: rgba(63,182,139,.4); background: rgba(63,182,139,.08); }
.chip.bad { color: var(--warn); border-color: rgba(217,164,65,.4); background: rgba(217,164,65,.08); }
.pill { display: inline-block; font-size: .78rem; padding: .22rem .65rem; margin: .15rem .3rem .15rem 0;
        border-radius: 8px; background: var(--surface-2); border: 1px solid var(--line); color: #b7c0cc; }
.pill b { color: var(--accent); margin-right: .25rem; }

/* chat box */
[data-testid="stBottomBlockContainer"] { max-width: 1280px; padding-bottom: 1.4rem; }
[data-testid="stChatInput"] { background: var(--surface); border: 1px solid var(--line); border-radius: 14px;
                              box-shadow: 0 6px 24px rgba(0,0,0,.35); }
[data-testid="stChatInput"]:focus-within { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent), 0 6px 24px rgba(0,0,0,.35); }
[data-testid="stChatInput"] textarea { font-size: .98rem; }
[data-testid="stChatInputSubmitButton"] { background: var(--accent); color: #fff; border-radius: 10px; }

/* evaluation and citations */
.metric-card { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: .85rem 1.05rem; margin-bottom: .65rem; }
.metric-card .row { display: flex; justify-content: space-between; font-weight: 600; font-size: .95rem; }
.metric-card .note { color: var(--muted); font-size: .82rem; margin: .2rem 0 .55rem; }
.bar { height: 6px; background: #1d242d; border-radius: 99px; overflow: hidden; }
.bar > div { height: 100%; background: var(--accent); border-radius: 99px; }
.cite { background: var(--surface); border: 1px solid var(--line); border-left: 3px solid var(--accent);
        padding: .7rem 1rem; border-radius: 0 10px 10px 0; margin-bottom: .65rem; font-size: .93rem; }
.cite .src { font-size: .78rem; color: var(--muted); margin-bottom: .3rem; }
.cite .src b { color: var(--accent); }

/* empty state and login */
.empty { text-align: center; color: var(--muted); padding: 4.5rem 1rem 1.5rem; }
.empty h2 { color: var(--text); font-weight: 650; margin-bottom: .4rem; }
.login-card h2 { font-weight: 650; margin: .4rem 0 .2rem; }
.login-card p { color: var(--muted); font-size: .88rem; }
[data-testid="stForm"] { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 1.2rem; }
</style>
""".replace("__ACCENT__", ACCENT)
st.markdown(CSS, unsafe_allow_html=True)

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
    _, mid, _ = st.columns([1, 1.1, 1])
    with mid:
        st.markdown('<div class="login-card"><h2>Sign in</h2><p>Your role decides which policies you can see. '
                    'Demo users: employee, hr, auditor, admin (password demo123).</p></div>', unsafe_allow_html=True)
        with st.form("login"):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            if st.form_submit_button("Log in", width="stretch", type="primary"):
                role = backend.login(u, p)
                if role:
                    state.update(user=u, role=role)
                    st.rerun()
                st.error("Wrong username or password.")
    st.stop()

VIEWS = (TURN_VIEWS + TOOL_VIEWS + ([UPLOAD_VIEW] if state.role in CAN_UPLOAD else [])
         + ([AUDIT_VIEW] if state.role in CAN_READ_AUDIT else []))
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
    if len(ids) < 2:
        st.caption("You need at least two documents to compare.")
        return
    a = st.selectbox("Document A", ids, format_func=docs.get,
                     index=ids.index("antifraud-fy2026") if "antifraud-fy2026" in ids else 0)
    b = st.selectbox("Document B", ids, format_func=docs.get,
                     index=ids.index("antifraud-fy2027") if "antifraud-fy2027" in ids else 1)
    topic_tab, diff_tab = st.tabs(["Compare on a topic", "Section-by-section diff"])
    with topic_tab:
        topic = st.text_input("Topic", placeholder="e.g. how suspected fraud must be reported")
        if st.button("Summarise differences", type="primary", disabled=not topic.strip()):
            with st.spinner("Reading both documents..."):
                r = backend.compare_topic(state.role, a, b, topic.strip())
            (st.success if r["status"] == "answered" else st.warning)(r["summary"])
            for i, d in enumerate(r["differences"], 1):
                st.markdown(f"**{i}. {escape(d['point'])}**")
                ca, cb = st.columns(2)
                for col, side in ((ca, d["a"]), (cb, d["b"])):
                    col.markdown(
                        f'<div class="cite"><div class="src">{escape(side["doc"])} (v{escape(side["version"])}) · '
                        f'{escape(side["section"])} · page {side["page"]}</div>{escape(side["quote"])}</div>',
                        unsafe_allow_html=True)
            st.caption("Information from the documents, not legal or compliance advice.")
    with diff_tab:
        section = st.text_input("Only sections containing (optional)")
        if st.button("Show diff"):
            rows = [r for r in backend.compare(state.role, a, b, section) if r["status"] != "same"]
            if not rows:
                st.caption("No differences found.")
            for row in rows:
                with st.expander(f"{row['section']}: {row['status']}"):
                    for ch in row["changes"][:50]:
                        st.markdown(f"- **{ch['change']}**: ~~{ch['old']}~~ → {ch['new']}")


def render_upload() -> None:
    st.markdown("#### Upload a policy document")
    st.caption("PDF, DOCX or TXT. Leave a field empty if the document does not state it: it is stored as "
               "\"unknown\" and flagged in answers, never guessed.")
    with st.form("upload", clear_on_submit=False):
        f = st.file_uploader("File", type=["pdf", "docx", "txt", "md"])
        title = st.text_input("Title *")
        c1, c2 = st.columns(2)
        version = c1.text_input("Version", placeholder="e.g. 2.0")
        eff = c2.text_input("Effective date (YYYY-MM-DD)")
        c3, c4 = st.columns(2)
        status = c3.selectbox("Status", ["approved", "draft", "unknown", "superseded", "withdrawn"])
        visibility = c4.selectbox("Who can see it", ["internal", "public", "hr", "finance", "audit"],
                                  help="internal: all employees · hr: HR, auditors, admins · audit: auditors, admins")
        c5, c6 = st.columns(2)
        family = c5.text_input("Policy family (same for every version)", help="Leave empty to derive it from the title")
        owner = c6.text_input("Owner (team to ask)")
        if st.form_submit_button("Upload and index", type="primary"):
            if not f or not title.strip():
                st.error("A file and a title are required.")
                return
            try:
                with st.spinner("Parsing, chunking and indexing..."):
                    rep = backend.upload_document(state.role, state.user, f.name, f.getvalue(), title=title,
                                                  version=version, effective_date=eff, status=status,
                                                  visibility=visibility, family=family, owner=owner)
            except (ValueError, PermissionError) as e:
                st.error(str(e))
                return
            st.success(f"Indexed {rep['doc_id']}: {rep['pages']} page(s), {rep['sections']} section(s), "
                       f"{rep['chunks']} chunk(s). It can be asked about now.")
            if rep["superseded"]:
                st.info("Marked superseded (still searchable by date and in Compare): " + ", ".join(rep["superseded"]))
            for w in rep["warnings"] + [f"{k.replace('_', ' ')} unknown" for k in rep["unknown_fields"]]:
                st.warning(w)


def render_audit() -> None:
    st.dataframe(backend.audit_rows(state.role), width="stretch")


def render_turn(turn: dict, view: str) -> None:
    with st.chat_message("user"):
        st.markdown(turn["question"])

    with st.chat_message("assistant"):
        if view == "Answer":
            answered = turn["status"] == "answered"
            chips = ('<span class="chip ok">Answered</span>' if answered
                     else '<span class="chip bad">Not covered by your documents</span>')
            chips += f'<span class="chip">{len(turn["citations"])} source(s)</span><span class="chip">{turn["seconds"]} s</span>'
            st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)
            st.markdown(turn["answer"])
            if turn["citations"]:
                pills = "".join(f'<span class="pill"><b>[{c["id"]}]</b>{escape(c["source"].split(" (")[0])} · '
                                f'{escape(c["location"].split(" · ")[-1])}</span>' for c in turn["citations"])
                st.markdown(pills, unsafe_allow_html=True)
            if turn["version_note"]:
                st.warning(turn["version_note"])
            for fl in turn.get("flags", []):
                st.warning(fl)
            if not answered and turn.get("missing"):
                st.caption(f"Missing evidence: {turn['missing']}")
            for c in turn["conflicts"]:
                st.error(f"Conflict: {c}")
            st.caption(f"Based on the policies in force on {turn.get('reference_date', 'today')} · "
                       f"Request {turn['request_id']} · information, not legal or compliance advice")
            render_feedback(turn)
        elif view == "Evaluation":
            for m in turn["evaluation"]:
                pct = int(m["score"] * 100)
                st.markdown(
                    f'<div class="metric-card"><div class="row"><span>{escape(m["metric"])}</span>'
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
    nav_col, chat_col, menu_col = st.columns([1.8, 7.4, 2.4], gap="large")
else:
    nav_col, chat_col = st.columns([1.8, 9.8], gap="large")

with nav_col:
    with st.container(key="viewnav"):
        st.markdown('<div class="nav-label">WORKSPACE</div>', unsafe_allow_html=True)
        for name, icon in VIEWS:
            if name == "Compare":
                st.markdown('<div class="nav-label">TOOLS</div>', unsafe_allow_html=True)
            if st.button(name, icon=icon, key=f"view_{name}", width="stretch",
                         type="primary" if state.view == name else "secondary"):
                state.view = name
                st.rerun()
        st.markdown(f'<div class="userchip"><div class="av">{escape(state.user[:1].upper())}</div>'
                    f'<div><b>{escape(state.user)}</b><span>{escape(state.role)}</span></div></div>',
                    unsafe_allow_html=True)
        if st.button("Log out", key="logout", icon=":material/logout:", width="stretch"):
            state.clear()
            st.rerun()

if has_answer:
    with menu_col:
        with st.container(key="qmenu"):
            st.markdown('<div class="nav-label">HISTORY</div>', unsafe_allow_html=True)
            for i in reversed(range(len(state.turns))):
                q = state.turns[i]["question"]
                if st.button(f"{i + 1}. {q[:32]}{'…' if len(q) > 32 else ''}", key=f"q_{i}", help=q, width="stretch",
                             type="primary" if state.selected == i else "secondary"):
                    state.selected = i
                    if state.view not in TURN_NAMES:
                        state.view = "Answer"
                    st.rerun()

with chat_col:
    if state.view == "Compare":
        render_compare()
    elif state.view == "Audit log":
        render_audit()
    elif state.view == "Upload":
        render_upload()
    elif has_answer:
        render_turn(state.turns[state.selected], state.view)
    else:
        st.markdown('<div class="empty"><h2>What would you like to know?</h2>'
                    'Ask about a policy, or try one of these.</div>', unsafe_allow_html=True)
        for s in SUGGESTIONS:
            if st.button(s, key=f"sug_{s[:20]}", icon=":material/arrow_forward:", width="stretch"):
                state.pending = s
                st.rerun()

prompt = st.chat_input("Ask a question about the policies") or state.pop("pending", None)

if prompt:
    question = prompt.strip()
    if question:
        with chat_col, st.spinner("Searching the policies..."):
            result = backend.answer_question(question, state.user, state.role)
        state.turns.append({"question": question, **result})
        state.selected = len(state.turns) - 1
        state.view = "Answer"
    st.rerun()
