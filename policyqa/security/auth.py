"""Users, password hashing and role-based access (FR-07).

Access is enforced in three layers, never by the prompt:
  1. the search filter (retrieval/index.py) removes chunks the role may not see,
     before ranking;
  2. the role is fixed by our code for each request (answer/pipeline.py) and is
     read only from the logged-in user, never from the question;
  3. the guardrail (answer/guardrails.py) rejects any citation the role may not see.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from policyqa.config import DB_PATH

# role -> document visibility levels it may see (registry.yaml sets each document's level)
ROLE_ACCESS: dict[str, set[str]] = {
    "employee": {"public", "internal"},
    "hr": {"public", "internal", "hr"},
    "finance": {"public", "internal", "finance"},
    "auditor": {"public", "internal", "hr", "finance", "audit"},
    "admin": {"public", "internal", "hr", "finance", "audit"},
}
CAN_READ_AUDIT = {"auditor", "admin"}
CAN_UPLOAD = {"admin"}

try:                                    # Argon2id via pwdlib (pip install "pwdlib[argon2]")
    from pwdlib import PasswordHash
    _hasher = PasswordHash.recommended()

    def hash_password(password: str) -> str:
        return _hasher.hash(password)

    def check_password(password: str, hashed: str) -> bool:
        return _hasher.verify(password, hashed)
except ImportError:                     # stdlib fallback (scrypt) so the demo runs before the install
    import base64
    import hashlib
    import hmac
    import os

    def hash_password(password: str) -> str:
        salt = os.urandom(16)
        dk = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
        return f"scrypt${base64.b64encode(salt).decode()}${base64.b64encode(dk).decode()}"

    def check_password(password: str, hashed: str) -> bool:
        _, salt, dk = hashed.split("$")
        new = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt), n=2**14, r=8, p=1)
        return hmac.compare_digest(new, base64.b64decode(dk))


def _db(path: Path = DB_PATH) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, "
                "password_hash TEXT NOT NULL, role TEXT NOT NULL)")
    return con


def create_user(username: str, password: str, role: str, db: Path = DB_PATH) -> None:
    if role not in ROLE_ACCESS:
        raise ValueError(f"unknown role {role!r}")
    with _db(db) as con:
        con.execute("INSERT OR REPLACE INTO users VALUES (?, ?, ?)", (username, hash_password(password), role))


def login(username: str, password: str, db: Path = DB_PATH) -> str | None:
    """The user's role if the password is right, else None."""
    with _db(db) as con:
        row = con.execute("SELECT password_hash, role FROM users WHERE username = ?", (username,)).fetchone()
    if row is None or not check_password(password, row[0]):
        return None
    return row[1]


def seed_demo_users(password: str = "demo123", db: Path = DB_PATH) -> None:
    """One demo user per role: employee, hr, auditor, admin (same name as the role)."""
    for role in ROLE_ACCESS:
        create_user(role, password, role, db)


if __name__ == "__main__":
    seed_demo_users()
    print("demo users created:", ", ".join(ROLE_ACCESS), "(password demo123)")
