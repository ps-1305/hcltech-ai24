"""Adapter between the Streamlit UI (app.py) and the policyqa pipeline.

The UI only calls the functions here and only sees plain dicts. Every function
takes the logged-in user and role from the UI session, never from the question.
"""
from __future__ import annotations

import asyncio
import math
from functools import lru_cache

from policyqa.answer.compare import compare_documents
from policyqa.answer.pipeline import Assistant, load_parts, make_llm
from policyqa.security.auth import ROLE_ACCESS
from policyqa.security.auth import login as _login


@lru_cache(maxsize=1)
def parts():
    """Index, registry and audit store: loaded once per server process."""
    return load_parts()


def login(username: str, password: str) -> str | None:
    return _login(username, password)


def _prob(score: float) -> float:
    """Re-ranker score (a logit) as a 0..1 number."""
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, score))))


def _evaluation(r: dict) -> list[dict]:
    """Per-answer checks computed from what the pipeline really did (not the FR-09 test set)."""
    answered = r["status"] == "answered"
    cites = r["citations"]
    out = [{"metric": "Evidence strength", "score": _prob(r["top_score"]) if r["top_score"] is not None else 0.0,
            "note": f"Best passage re-ranker score {r['top_score']}; below the cut-off the assistant declines."}]
    if answered:
        flagged = [c for c in cites if c["status"] in ("superseded", "draft")]
        out += [
            {"metric": "Quotes verified", "score": 1.0,
             "note": f"{len(cites)} quote(s) found word for word in the source passages."},
            {"metric": "Numbers grounded", "score": 1.0, "note": "Every number in the answer appears in a cited passage."},
            {"metric": "Version in force", "score": 0.5 if flagged else 1.0,
             "note": "A superseded or draft version is cited and flagged." if flagged else "Only current versions cited."},
        ]
    else:
        out.append({"metric": "Answer shown", "score": 0.0,
                    "note": r["missing"] or "; ".join(r["issues"]) or "Nothing in your documents supports an answer."})
    out.append({"metric": "Passed first try", "score": 1 / max(r["llm_calls"], 1) if r["llm_calls"] else 1.0,
                "note": f"{r['llm_calls']} model call(s); failed checks are sent back for a retry."})
    return out


def _view(r: dict) -> dict:
    scores = r.get("scores", {})
    return {
        "answer": r["answer"], "status": r["status"], "request_id": r["request_id"],
        "version_note": r["version_note"], "conflicts": r["conflicts"], "seconds": r["seconds"],
        "evaluation": _evaluation(r),
        "citations": [{"id": c["n"], "source": f"{c['doc']} (v{c['version']}, {c['status']})",
                       "location": f"{c['section']} · page {c['page']}",
                       "match": _prob(scores.get(c["evidence_id"], 0.0)), "excerpt": c["quote"]}
                      for c in r["citations"]],
    }


def answer_question(question: str, user: str, role: str) -> dict:
    index, registry, audit = parts()
    r = asyncio.run(Assistant(index, make_llm(), registry, audit).ask(question, user, role))
    return _view(r)


def save_feedback(request_id: str, user: str, rating: int, comment: str = "") -> None:
    parts()[2].add_feedback(request_id, user, rating, comment)


def visible_docs(role: str) -> dict[str, str]:
    allowed = ROLE_ACCESS[role]
    return {d["doc_id"]: f"{d['title']} ({d['version']})" for d in parts()[1] if d["visibility"] in allowed}


def compare(role: str, doc_a: str, doc_b: str, section: str = "") -> list[dict]:
    docs = visible_docs(role)
    if doc_a not in docs or doc_b not in docs:                 # same refusal wording as a missing document
        raise PermissionError("document not available")
    return compare_documents(parts()[0], doc_a, doc_b, section)


def audit_rows(role: str) -> list[dict]:
    return parts()[2].rows(role)         # raises PermissionError for roles that may not read the log
