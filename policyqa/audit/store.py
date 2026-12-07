"""Audit log and feedback in SQLite (FR-08).

Every request is logged, answered or declined: who asked, their role, the
question, which evidence IDs were retrieved and cited, the outcome, failed
checks, model, prompt version, index hash and time taken. Only IDs are stored,
never passage text, so the log can't leak restricted content. Model, prompt
version and index hash let a reviewer rerun the same question on the same sources.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from policyqa.config import DB_PATH
from policyqa.security.auth import CAN_READ_AUDIT

SCHEMA = """
CREATE TABLE IF NOT EXISTS audit (
    request_id TEXT PRIMARY KEY, ts REAL, user TEXT, role TEXT, question TEXT,
    retrieved TEXT, cited TEXT, status TEXT, issues TEXT, model TEXT,
    prompt_version TEXT, index_hash TEXT, seconds REAL);
CREATE TABLE IF NOT EXISTS feedback (
    request_id TEXT, ts REAL, user TEXT, rating INTEGER, comment TEXT, corrected_answer TEXT);
"""


class AuditStore:
    def __init__(self, path: Path = DB_PATH, index_hash: str = ""):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.index_hash = path, index_hash
        with sqlite3.connect(path) as con:
            con.executescript(SCHEMA)

    def log_request(self, user: str, result: dict, model: str = "", prompt_version: str = "") -> None:
        row = (result["request_id"], time.time(), user, result["role"], result["question"],
               json.dumps(result["retrieved"]), json.dumps([c["evidence_id"] for c in result["citations"]]),
               result["status"], json.dumps(result["issues"]), model, prompt_version, self.index_hash,
               result.get("seconds"))
        with sqlite3.connect(self.path) as con:
            con.execute("INSERT OR REPLACE INTO audit VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", row)

    def add_feedback(self, request_id: str, user: str, rating: int, comment: str = "", corrected: str = "") -> None:
        with sqlite3.connect(self.path) as con:
            con.execute("INSERT INTO feedback VALUES (?,?,?,?,?,?)",
                        (request_id, time.time(), user, rating, comment, corrected))

    def rows(self, role: str, limit: int = 200) -> list[dict]:
        """Latest audit rows with their feedback. Auditors and admins only."""
        if role not in CAN_READ_AUDIT:
            raise PermissionError("only auditors and admins can read the audit log")
        with sqlite3.connect(self.path) as con:
            con.row_factory = sqlite3.Row
            q = ("SELECT a.*, f.rating, f.comment FROM audit a LEFT JOIN feedback f USING (request_id) "
                 "ORDER BY a.ts DESC LIMIT ?")
            return [dict(r) for r in con.execute(q, (limit,))]
