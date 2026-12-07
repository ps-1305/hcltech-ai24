"""Which version of each policy is in force on a reference date (FR-04).

Rule: for the reference date (today, or a date named in the question), each policy
family uses its highest-numbered approved or superseded version whose effective
date is on or before that date. Drafts and future-dated versions are never used
as the answer. A document with unknown status is kept but cited with a warning.
"""
from __future__ import annotations

import re
from datetime import date

ISO_DATE = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")
FISCAL_YEAR = re.compile(r"\bFY\s?-?(20\d{2})\b", re.I)


def _version_key(v) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", str(v or "")))


def _date(v) -> date | None:
    try:
        return date.fromisoformat(str(v))
    except ValueError:
        return None


def in_force(registry: list[dict], ref: date | None = None) -> set[str]:
    ref = ref or date.today()
    best: dict[str, dict] = {}
    for d in registry:
        if d.get("status") not in ("approved", "superseded"):
            continue
        eff = _date(d.get("effective_date"))
        if eff and eff > ref:
            continue
        cur = best.get(d["family"])
        if cur is None or _version_key(d.get("version")) > _version_key(cur.get("version")):
            best[d["family"]] = d
    keep = {d["doc_id"] for d in best.values()}
    keep |= {d["doc_id"] for d in registry if d.get("status") == "unknown"}
    return keep


def version_flags(registry: list[dict], cited_doc_ids: set[str], ref: date, allowed: set[str]) -> list[str]:
    """Notes shown with an answer (FR-04): unknown version facts of a cited source,
    and newer versions that take effect after the reference date. Only documents
    the user may see are mentioned (FR-07)."""
    notes = []
    by_id = {d["doc_id"]: d for d in registry}
    for did in sorted(cited_doc_ids):
        d = by_id.get(did)
        if not d:
            continue
        unknown = [k.replace("_", " ") for k in ("status", "version", "effective_date") if d.get(k) == "unknown"]
        if unknown:
            notes.append(f"{d['title']}: {', '.join(unknown)} unknown in the source document; confirm with the owner "
                         f"({d.get('owner', 'policy owner')}).")
        if d.get("status") == "superseded":
            notes.append(f"{d['title']} version {d['version']} is marked superseded; it is used because it is "
                         f"the version in force on {ref.isoformat()}.")
        for n in registry:
            eff = _date(n.get("effective_date"))
            if (n["family"] == d["family"] and n["doc_id"] != did and n.get("visibility") in allowed
                    and n.get("status") == "approved" and eff and eff > ref):
                notes.append(f"A newer {n['title']} (version {n['version']}) takes effect on {eff.isoformat()}.")
    return notes


def reference_date(question: str) -> date | None:
    """A date named in the question: an ISO date, or an Indian fiscal year
    (FY2026 = April 2025 to March 2026, so its middle, 1 October 2025, is used).
    TODO(A): month names ("March 2025")."""
    m = ISO_DATE.search(question)
    if m:
        return _date(m.group(0))
    m = FISCAL_YEAR.search(question)
    if m:
        return date(int(m.group(1)) - 1, 10, 1)
    return None
