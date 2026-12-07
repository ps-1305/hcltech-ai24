"""UI smoke test with the backend faked, so no models or Ollama are needed."""
from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import backend

APP = str(Path(__file__).resolve().parents[1] / "app.py")

FAKE = {
    "answer": "Grievances are resolved within 14 days [1].", "status": "answered", "request_id": "abc123",
    "version_note": "Version in force: current.", "conflicts": [], "seconds": 1.2,
    "evaluation": [{"metric": "Quotes verified", "score": 1.0, "note": "1 quote(s) found word for word."}],
    "citations": [{"id": 1, "source": "Policy (v1, approved)", "location": "8 Grievances · page 9",
                   "match": 0.93, "excerpt": "resolved within 14 days <b>of receipt</b>"}],
}


@pytest.fixture
def fake_backend(monkeypatch):
    monkeypatch.setattr(backend, "login", lambda u, p: "auditor" if p == "ok" else None)
    monkeypatch.setattr(backend, "answer_question", lambda q, user, role: dict(FAKE))
    monkeypatch.setattr(backend, "save_feedback", lambda *a, **k: None)
    monkeypatch.setattr(backend, "audit_rows", lambda role: [{"request_id": "abc123", "status": "answered"}])


def test_login_gate_then_ask(fake_backend):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception and at.text_input                    # login form, no chat box yet
    assert not at.chat_input
    at.text_input[0].set_value("asha")
    at.text_input[1].set_value("wrong")
    at.button[0].click().run()
    assert at.error and "user" not in at.session_state

    at.text_input[1].set_value("ok")
    at.button[0].click().run()
    assert at.session_state["role"] == "auditor" and at.chat_input

    at.chat_input[0].set_value("When must a grievance be resolved?").run()
    assert not at.exception
    assert any("14 days" in m.value for m in at.markdown)
    assert any("Version in force" in w.value for w in at.warning)
    assert [b.label for b in at.button if b.label in ("Answer", "Evaluation", "Citations", "Compare", "Audit log")] == [
        "Answer", "Evaluation", "Citations", "Compare", "Audit log"]


def test_employee_has_no_audit_view(fake_backend, monkeypatch):
    monkeypatch.setattr(backend, "login", lambda u, p: "employee")
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input[0].set_value("e")
    at.text_input[1].set_value("x")
    at.button[0].click().run()
    assert "Audit log" not in [b.label for b in at.button]
