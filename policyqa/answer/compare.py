"""Compare two documents (for example two versions) section by section (FR-05).

Sections are matched by heading text with numbering removed, then each matched
pair gets a word-level diff. TODO(A): use the original blocks instead of the
overlapping chunks, so overlap text doesn't show twice.
"""
from __future__ import annotations

import difflib
import re


def _key(section: str) -> str:
    return re.sub(r"^[\d.]+\s*", "", section).strip().lower()


def _sections(index, doc_id: str) -> dict[str, tuple[str, str]]:
    out: dict[str, list] = {}
    for c in index.chunks:
        if c.doc_id == doc_id:
            out.setdefault(_key(c.section), [c.section, []])[1].append(c.text)
    return {k: (name, "\n".join(texts)) for k, (name, texts) in out.items()}


def diff_words(a: str, b: str) -> list[dict]:
    wa, wb = a.split(), b.split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=wa, b=wb, autojunk=False).get_opcodes():
        if op != "equal":
            out.append({"change": op, "old": " ".join(wa[i1:i2]), "new": " ".join(wb[j1:j2])})
    return out


def compare_documents(index, doc_a: str, doc_b: str, section_filter: str = "") -> list[dict]:
    sa, sb = _sections(index, doc_a), _sections(index, doc_b)
    rows = []
    for key in sorted(set(sa) | set(sb)):
        if section_filter and section_filter.lower() not in key:
            continue
        if key not in sb:
            rows.append({"section": sa[key][0], "status": f"only in {doc_a}", "changes": []})
        elif key not in sa:
            rows.append({"section": sb[key][0], "status": f"only in {doc_b}", "changes": []})
        else:
            changes = diff_words(sa[key][1], sb[key][1])
            rows.append({"section": sb[key][0], "status": "changed" if changes else "same", "changes": changes})
    return rows
