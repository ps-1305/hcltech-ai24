"""Policy chunks: a section, or a token window of a long one, with the metadata
used for filtering (role, version), citing and the version checks (FR-02).

A chunk's text is an exact substring of its source block, so a quote copied
from a chunk can be checked character for character.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Chunk:
    chunk_id: str          # evidence ID, e.g. "antifraud-fy2027:p3:s4:c0"
    doc_id: str
    title: str
    family: str            # all versions of one policy share a family
    version: str
    status: str            # approved | superseded | draft | unknown
    visibility: str        # public | internal | hr | audit
    effective_date: str    # ISO date or "unknown"
    page: int
    section: str
    text: str

    def header(self) -> str:
        return f"{self.title} (version {self.version}) | {self.section} | page {self.page}"

    def index_text(self) -> str:
        return f"{self.header()}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def token_spans(text: str, tokenizer, size: int, overlap: int) -> list[tuple[int, int]]:
    """Character spans of `size`-token windows with `overlap` (from DocAgent)."""
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    if not offs:
        return []
    if len(offs) <= size:
        return [(0, len(text))]
    spans, step = [], size - overlap
    for start in range(0, len(offs), step):
        end = min(start + size, len(offs))
        a, b = offs[start][0], offs[end - 1][1]
        a = text.rfind("\n", 0, a) + 1                  # start on a whole line
        while b < len(text) and not text[b].isspace():  # end on a whole word
            b += 1
        spans.append((a, b))
        if end == len(offs):
            break
    return spans


def chunk_document(blocks, meta: dict, tokenizer, size: int, overlap: int) -> list[Chunk]:
    chunks = []
    for bi, b in enumerate(blocks):
        for si, (a, e) in enumerate(token_spans(b.text, tokenizer, size, overlap)):
            body = b.text[a:e].strip()
            if len(body) < 20:
                continue
            chunks.append(Chunk(
                chunk_id=f"{meta['doc_id']}:p{b.page}:s{bi}:c{si}", doc_id=meta["doc_id"],
                title=meta["title"], family=meta["family"], version=str(meta.get("version", "unknown")),
                status=meta.get("status", "unknown"), visibility=meta.get("visibility", "internal"),
                effective_date=str(meta.get("effective_date") or "unknown"), page=b.page,
                section=b.section, text=body))
    return chunks
