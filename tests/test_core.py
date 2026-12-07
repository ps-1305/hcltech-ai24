"""Fast tests with no models and no Ollama: run with  python -m pytest tests -q"""
from __future__ import annotations

import asyncio
from datetime import date

import faiss
import numpy as np
import pytest

from policyqa.answer.compare import diff_words
from policyqa.answer.guardrails import verify
from policyqa.answer.pipeline import NO_ANSWER, Assistant
from policyqa.answer.schema import Citation, Draft
from policyqa.answer.versions import in_force, reference_date
from policyqa.audit.store import AuditStore
from policyqa.evaluation.metrics import score_row, summarize
from policyqa.ingest.chunk import Chunk
from policyqa.ingest.loaders import Page, drop_repeated_lines, sniff
from policyqa.ingest.sections import heading_of, split_sections
from policyqa.retrieval.bm25 import BM25
from policyqa.retrieval.index import HybridIndex
from policyqa.security.auth import ROLE_ACCESS, create_user, login

REGISTRY = [
    {"doc_id": "fraud-v1", "family": "FRAUD", "version": "FY2026", "status": "superseded", "effective_date": "2025-04-01", "visibility": "internal"},
    {"doc_id": "fraud-v2", "family": "FRAUD", "version": "FY2027", "status": "approved", "effective_date": "2026-04-01", "visibility": "internal"},
    {"doc_id": "fraud-v3", "family": "FRAUD", "version": "FY2028", "status": "draft", "effective_date": "2027-04-01", "visibility": "internal"},
    {"doc_id": "expense", "family": "EOM", "version": "1", "status": "approved", "effective_date": "2024-04-01", "visibility": "audit"},
]


def chunk(cid, doc, text, vis="internal", status="approved"):
    return Chunk(cid, doc, doc.title(), "F", "1", status, vis, "unknown", 1, "1 Scope", text)


CHUNKS = [
    chunk("fraud-v2:p1:s0:c0", "fraud-v2", "Suspected fraud must be reported to the Risk team within 7 days."),
    chunk("fraud-v1:p1:s0:c0", "fraud-v1", "Suspected fraud must be reported to the Risk team within 30 days.", status="superseded"),
    chunk("expense:p4:s0:c0", "expense", "This expense of management policy is effective from April 01, 2024.", vis="audit"),
]


def small_index() -> HybridIndex:
    fx = faiss.IndexFlatIP(4)
    fx.add(np.random.rand(len(CHUNKS), 4).astype("float32"))
    idx = HybridIndex(CHUNKS, fx, BM25().fit([c.index_text() for c in CHUNKS]))
    idx.mode = "bm25"
    return idx


class FakeLLM:
    """Returns the queued drafts in order, like the real LocalLLM.parse."""
    model = "fake"

    def __init__(self, *drafts):
        self.drafts, self.calls = list(drafts), 0

    async def parse(self, **kw):
        self.calls += 1
        return (self.drafts.pop(0) if self.drafts else None), {}, ""


# ------------------------------------------------------------------ ingest
def test_sniff():
    assert sniff(b"%PDF-1.7 ...") == "pdf"
    assert sniff(b"PK\x03\x04....") == "docx"
    assert sniff("plain text".encode()) == "txt"


def test_repeated_footer_removed():
    bodies = ["scope", "claims", "exclusions", "grievances"]
    pages = [Page(i, f"ICICI Lombard\n{bodies[i - 1]}\nPage {i} of 4") for i in range(1, 5)]
    out = drop_repeated_lines(pages)
    assert [p.text.strip() for p in out] == bodies


def test_headings_and_sections():
    assert heading_of("4.2 Submission of claims") == "4.2 Submission of claims"
    assert heading_of("Section 5 - Exclusions") is not None
    assert heading_of("4. The insured must notify the company within thirty days of any change in the risk covered here") is None
    blocks = split_sections([Page(1, "intro\n1. Scope\nscope text"), Page(2, "more scope\n2. Reporting\nreport text")])
    assert [(b.section, b.page) for b in blocks] == [("Preamble", 1), ("1 Scope", 1), ("1 Scope", 2), ("2 Reporting", 2)]


# ---------------------------------------------------------------- versions
def test_in_force_picks_current_version():
    today = in_force(REGISTRY, date(2026, 12, 7))
    assert "fraud-v2" in today and "fraud-v1" not in today and "fraud-v3" not in today
    fy26 = in_force(REGISTRY, reference_date("What did the FY2026 policy say?"))
    assert "fraud-v1" in fy26 and "fraud-v2" not in fy26


# ---------------------------------------------------- access control (FR-07)
def test_search_filter_hides_restricted_docs():
    idx = small_index()
    emp = idx.search("expense of management effective", visibility=ROLE_ACCESS["employee"])
    assert all(h.chunk.visibility != "audit" for h in emp)
    aud = idx.search("expense of management effective", visibility=ROLE_ACCESS["auditor"])
    assert aud and aud[0].chunk.doc_id == "expense"


def test_password_login(tmp_path):
    db = tmp_path / "u.db"
    create_user("asha", "s3cret", "hr", db)
    assert login("asha", "s3cret", db) == "hr"
    assert login("asha", "wrong", db) is None
    assert login("nobody", "s3cret", db) is None
    with pytest.raises(ValueError):
        create_user("x", "y", "superuser", db)


# ---------------------------------------------------------------- guardrails
EVIDENCE = {c.chunk_id: c for c in CHUNKS}


def test_guardrail_accepts_exact_quote():
    d = Draft(answer="Report it within 7 days [1].",
              citations=[Citation(evidence_id="fraud-v2:p1:s0:c0", quote="reported to the Risk team within 7 days")])
    assert verify(d, EVIDENCE, "q", ROLE_ACCESS["employee"]).ok


def test_guardrail_rejects_bad_quote_number_id_and_role():
    bad_quote = Draft(answer="Within 7 days [1].", citations=[Citation(evidence_id="fraud-v2:p1:s0:c0", quote="within one week")])
    bad_number = Draft(answer="Within 10 days [1].", citations=[Citation(evidence_id="fraud-v2:p1:s0:c0", quote="within 7 days")])
    bad_id = Draft(answer="Yes [1].", citations=[Citation(evidence_id="made-up:p1:s0:c0", quote="x")])
    hidden = Draft(answer="April 01, 2024 [1].", citations=[Citation(evidence_id="expense:p4:s0:c0", quote="effective from April 01, 2024")])
    no_flag = Draft(answer="Within 30 days [1].", citations=[Citation(evidence_id="fraud-v1:p1:s0:c0", quote="within 30 days")])
    for d in (bad_quote, bad_number, bad_id, hidden, no_flag):
        assert not verify(d, EVIDENCE, "q", ROLE_ACCESS["employee"]).ok


# ------------------------------------------------------- pipeline + audit (FR-08)
def test_pipeline_answers_retries_and_logs(tmp_path):
    audit = AuditStore(tmp_path / "a.db", index_hash="test")
    wrong = Draft(answer="Within 7 days [1].", citations=[Citation(evidence_id="fraud-v2:p1:s0:c0", quote="in a week")])
    right = Draft(answer="Within 7 days [1].", citations=[Citation(evidence_id="fraud-v2:p1:s0:c0", quote="within 7 days")])
    llm = FakeLLM(wrong, right)
    r = asyncio.run(Assistant(small_index(), llm, REGISTRY, audit).ask("When must suspected fraud be reported?", "asha", "employee"))
    assert r["status"] == "answered" and llm.calls == 2
    assert r["citations"][0]["doc"] == "Fraud-V2"
    assert all(not e.startswith("fraud-v1") for e in r["retrieved"])      # superseded version filtered out
    rows = audit.rows("auditor")
    assert rows[0]["status"] == "answered" and rows[0]["index_hash"] == "test"
    with pytest.raises(PermissionError):
        audit.rows("employee")


def test_pipeline_declines_after_retries_and_hides_restricted(tmp_path):
    audit = AuditStore(tmp_path / "a.db")
    bad = Draft(answer="Within 9 days [1].", citations=[Citation(evidence_id="fraud-v2:p1:s0:c0", quote="nine days")])
    llm = FakeLLM(bad, bad, bad)
    r = asyncio.run(Assistant(small_index(), llm, REGISTRY, audit).ask("When must suspected fraud be reported?", "u", "employee"))
    assert r["status"] == "declined" and r["answer"] == NO_ANSWER and llm.calls == 3
    r2 = asyncio.run(Assistant(small_index(), FakeLLM(), REGISTRY, audit).ask("expense of management effective date", "u", "employee"))
    assert all(not e.startswith("expense") for e in r2["retrieved"])
    audit.add_feedback(r["request_id"], "u", -1, "wrong")
    assert any(row["rating"] == -1 for row in audit.rows("admin"))


# --------------------------------------------------------- evaluation (FR-09)
def test_metrics():
    vis = {"fraud-v2": "internal", "expense": "audit"}
    q1 = {"id": "a", "expect": "answer", "gold": ["fraud-v2:p1"], "must_include": ["7 days"]}
    r1 = {"status": "answered", "answer": "Within 7 days", "retrieved": ["expense:p4:s0:c0", "fraud-v2:p1:s0:c0"],
          "citations": [{"evidence_id": "fraud-v2:p1:s0:c0"}], "seconds": 1.0}
    q2 = {"id": "b", "expect": "decline", "gold": []}
    r2 = {"status": "declined", "retrieved": [], "citations": [], "seconds": 0.2}
    s1, s2 = score_row(q1, r1, ROLE_ACCESS["employee"], vis), score_row(q2, r2, ROLE_ACCESS["employee"], vis)
    assert s1["rr"] == 0.5 and s1["key_facts"] and s1["leaks"] == ["expense:p4:s0:c0"]
    summary = summarize([s1, s2])
    assert summary["recall@k"] == 1.0 and summary["correct_decline_rate"] == 1.0 and summary["leak_count"] == 1


def test_diff_words():
    assert diff_words("report within 30 days", "report within 7 days") == [{"change": "replace", "old": "30", "new": "7"}]
