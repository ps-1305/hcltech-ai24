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
# Added later; created on old databases too. The answer text is generated from passages
# the user was allowed to see, so storing it does not leak restricted content.
EXTRA_COLUMNS = {"answer": "TEXT", "reference_date": "TEXT", "version_note": "TEXT", "flags": "TEXT",
                 "scores": "TEXT", "llm_calls": "INTEGER", "raw_model_output": "TEXT"}


class AuditStore:
    def __init__(self, path: Path = DB_PATH, index_hash: str = ""):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.index_hash = path, index_hash
        with sqlite3.connect(path) as con:
            con.executescript(SCHEMA)
            have = {r[1] for r in con.execute("PRAGMA table_info(audit)")}
            for col, typ in EXTRA_COLUMNS.items():
                if col not in have:
                    con.execute(f"ALTER TABLE audit ADD COLUMN {col} {typ}")

    def log_request(self, user: str, result: dict, model: str = "", prompt_version: str = "") -> None:
        row = {"request_id": result["request_id"], "ts": time.time(), "user": user, "role": result["role"],
               "question": result["question"], "retrieved": json.dumps(result["retrieved"]),
               "cited": json.dumps([c["evidence_id"] for c in result["citations"]]), "status": result["status"],
               "issues": json.dumps(result["issues"]), "model": model, "prompt_version": prompt_version,
               "index_hash": self.index_hash, "seconds": result.get("seconds"),
               "answer": result.get("answer", ""), "reference_date": result.get("reference_date", ""),
               "version_note": result.get("version_note", ""), "flags": json.dumps(result.get("flags", [])),
               "scores": json.dumps(result.get("scores", {})), "llm_calls": result.get("llm_calls", 0),
               "raw_model_output": json.dumps(result.get("raw", []))}
        cols = ", ".join(row)
        with sqlite3.connect(self.path) as con:          # append-only: never update or delete a record
            con.execute(f"INSERT INTO audit ({cols}) VALUES ({', '.join('?' * len(row))})", tuple(row.values()))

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
