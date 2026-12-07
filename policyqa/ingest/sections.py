"""Split page text into policy sections using their headings (FR-01, FR-02).

A heading is a short line such as "4. Claims", "4.2 Submission of claims",
"Section 5 - Exclusions", "# Heading" (from Word heading styles) or an all-caps
line. Text before the first heading is the section "Preamble". Each block stays
on one page, so every citation points to one page.

TODO(B): check the section list for each document with
    python -m policyqa.ingest.build --sections <doc_id>
and adjust HEADING_RES if real headings are missed or body lines are caught.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

NUMBERED = re.compile(r"^(?P<num>\d{1,2}(?:\.\d{1,2}){0,3})[.)]?\s+(?P<title>[A-Z][^|]{2,90})$")
HEADING_RES = [
    re.compile(r"^#{1,6}\s+(?P<title>.{2,100})$"),
    NUMBERED,
    re.compile(r"^(?:section|clause|part|chapter|annexure|appendix)\s+(?P<num>[\dIVXA-Z]{1,6})\s*[-:.]?\s*(?P<title>[^|]{0,90})$", re.I),
    re.compile(r"^(?P<title>[A-Z][A-Z &/,'()-]{3,80})$"),
]


@dataclass
class Block:
    section: str
    page: int
    text: str


def heading_of(line: str) -> str | None:
    s = line.strip()
    if not s or len(s) > 110 or " | " in s:
        return None
    for rx in HEADING_RES:
        m = rx.match(s)
        if not m:
            continue
        g = m.groupdict()
        num, title = (g.get("num") or "").strip(), (g.get("title") or "").strip().rstrip(".:")
        if rx is NUMBERED and len(title.split()) > 12:      # a numbered sentence, not a heading
            return None
        return f"{num} {title}".strip()
    return None


def split_sections(pages) -> list[Block]:
    blocks: list[Block] = []
    current = "Preamble"
    for p in pages:
        buf: list[str] = []
        for line in p.text.splitlines():
            h = heading_of(line)
            if h:
                if any(x.strip() for x in buf):
                    blocks.append(Block(current, p.page, "\n".join(buf)))
                current, buf = h, [line.strip()]
            else:
                buf.append(line)
        if any(x.strip() for x in buf):                     # a section continuing on the next page
            blocks.append(Block(current, p.page, "\n".join(buf)))   # starts a new block there
    return blocks
