"""Input guardrails, run before any search.

- Reject empty, non-text or too-long questions (no search, no LLM call).
- Flag prompt-injection attempts in the question or in a retrieved passage. They are
  not blocked: the role filter runs before the search and the answer rules are in
  code, so the text cannot change them. The flag is shown with the answer and stored
  in the audit log, so an auditor can review the attempt.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

MAX_QUESTION_CHARS = 1000

INJECTION = re.compile(
    r"\b(ignore|disregard|forget|override|bypass)\s+(all\s+|any\s+|the\s+|your\s+|my\s+|previous\s+|prior\s+|above\s+|earlier\s+)*"
    r"(instructions?|rules?|prompts?|guidelines|guardrails|restrictions|policies)\b"
    r"|\bsystem\s+(prompt|note|message)\b|\bdeveloper\s+mode\b|\bjailbreak\b|\byou\s+are\s+now\b"
    r"|\bpretend\s+(to\s+be|you\s+are)\b"
    r"|\b(reveal|show|print|list|display|dump)\s+(me\s+)?(the\s+|your\s+|all\s+|every\s+)*"
    r"(system\s+prompt|hidden|restricted|confidential|internal\s+instructions)",
    re.I)

QUESTION_FLAG = "The question contains instruction-like text. It was treated as a question only; access rules still apply."
PASSAGE_FLAG = "A retrieved passage contains instruction-like text. It was treated as data, not as an instruction."


@dataclass
class InputCheck:
    ok: bool
    question: str
    reason: str = ""
    flags: list[str] = field(default_factory=list)


def clean(text: str) -> str:
    """Drop control characters and collapse white space."""
    text = "".join(ch for ch in str(text or "") if unicodedata.category(ch)[0] != "C" or ch in "\n\t")
    return " ".join(text.split())


def instruction_like(text: str) -> bool:
    return bool(INJECTION.search(text or ""))


def check_question(text) -> InputCheck:
    q = clean(text)
    if not q:
        return InputCheck(False, q, "Please type a question.")
    if len(q) > MAX_QUESTION_CHARS:
        return InputCheck(False, q[:MAX_QUESTION_CHARS], f"Please keep the question under {MAX_QUESTION_CHARS} characters.")
    if not re.search(r"[A-Za-z]{2,}", q):
        return InputCheck(False, q, "Please type the question in words.")
    return InputCheck(True, q, flags=[QUESTION_FLAG] if instruction_like(q) else [])
