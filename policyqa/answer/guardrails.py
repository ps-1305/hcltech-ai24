"""Checks on every draft answer, written as plain code with no LLM (FR-03, FR-04, FR-07).

1. Citations required, unless the draft says the evidence is insufficient.
2. Every cited evidence ID was given to the model in this request.
3. Every quote is an exact copy of its passage (ignoring spacing and case).
4. Every number in the answer appears in the cited passages.
5. A superseded or draft source must be flagged in the version note.
6. Every cited passage is visible to the user's role (layer 3 of access control).
A failed check goes back to the model as feedback; after the retries the
assistant declines rather than return an unverified answer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from policyqa.answer.numbers import ungrounded_figures


@dataclass
class Verdict:
    ok: bool
    issues: list[str] = field(default_factory=list)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace(" | ", " ")).strip().lower()


def verify(draft, evidence: dict, question: str, allowed_visibility: set[str]) -> Verdict:
    if draft.insufficient_evidence:
        return Verdict(True)
    issues = []
    if not draft.answer.strip():
        issues.append("The answer is empty.")
    if not draft.citations:
        issues.append("No citations. Cite the evidence ID of every passage you used, with an exact quote.")
    for c in draft.citations:
        ch = evidence.get(c.evidence_id)
        if ch is None:
            issues.append(f"{c.evidence_id} is not one of the passages you were given. Cite only those IDs.")
            continue
        if ch.visibility not in allowed_visibility:
            issues.append(f"{c.evidence_id} is not available to this user.")
            continue
        if not c.quote.strip() or _norm(c.quote) not in _norm(ch.text):
            issues.append(f"The quote for {c.evidence_id} is not an exact copy of that passage. Copy the words exactly.")
        if ch.status in ("superseded", "draft") and ch.status not in draft.version_note.lower():
            issues.append(f"{c.evidence_id} is a {ch.status} version. Say so in version_note, or cite the current version.")
    cited = [evidence[c.evidence_id].text for c in draft.citations if c.evidence_id in evidence]
    bad = ungrounded_figures(draft.answer, cited, [], question)
    if bad:
        issues.append(f"These numbers are not in your cited passages: {bad}. Cite the passage that contains each one.")
    return Verdict(not issues, issues)
