"""Read PDF, DOCX and TXT/MD files into page text (FR-01).

The file type is checked from its first bytes, not its name. Lines repeated on
most pages (headers, footers, page numbers) are dropped so they don't pollute
chunks. Scanned PDFs with no text layer are reported, not OCR'd.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

MAX_BYTES = 30 * 1024 * 1024


@dataclass
class Page:
    page: int           # 1-based
    text: str


@dataclass
class ParsedDoc:
    doc_id: str
    path: str
    kind: str
    pages: list[Page] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def sniff(data: bytes) -> str:
    if data.startswith(b"%PDF-"):
        return "pdf"
    if data.startswith(b"PK\x03\x04"):
        return "docx"
    try:
        data[:4096].decode("utf-8")
        return "txt"
    except UnicodeDecodeError:
        return "unknown"


def _norm_line(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())       # "Page 3 of 9" == "Page 4 of 9"


def drop_repeated_lines(pages: list[Page], min_share: float = 0.6) -> list[Page]:
    """Remove short lines that appear on at least min_share of pages."""
    if len(pages) < 3:
        return pages
    counts = Counter(k for p in pages for k in {_norm_line(l) for l in p.text.splitlines() if l.strip()})
    repeated = {k for k, n in counts.items() if n >= min_share * len(pages) and len(k) <= 120}
    return [Page(p.page, "\n".join(l for l in p.text.splitlines() if _norm_line(l) not in repeated))
            for p in pages]


def load_pdf(path: Path) -> list[Page]:
    import fitz  # PyMuPDF
    with fitz.open(path) as doc:
        return [Page(i + 1, pg.get_text("text", sort=True)) for i, pg in enumerate(doc)]


def load_docx(path: Path) -> list[Page]:
    from docx import Document    # pip install python-docx
    d = Document(str(path))
    lines = []
    for para in d.paragraphs:
        style = (para.style.name or "").lower() if para.style is not None else ""
        level = re.search(r"heading (\d)", style)
        lines.append(("#" * int(level.group(1)) + " " if level else "") + para.text)
    for t in d.tables:
        for row in t.rows:
            lines.append(" | ".join(c.text.strip() for c in row.cells))
    return [Page(1, "\n".join(lines))]        # DOCX has no fixed pages


def load_txt(path: Path) -> list[Page]:
    return [Page(1, path.read_text(encoding="utf-8", errors="replace"))]


def load(path: Path | str, doc_id: str = "") -> ParsedDoc:
    path = Path(path)
    size = path.stat().st_size
    if size > MAX_BYTES:
        raise ValueError(f"{path.name} is {size >> 20} MB, over the {MAX_BYTES >> 20} MB limit")
    with open(path, "rb") as f:
        kind = sniff(f.read(8192))
    loader = {"pdf": load_pdf, "docx": load_docx, "txt": load_txt}.get(kind)
    if loader is None:
        raise ValueError(f"{path.name}: unsupported file type")
    doc = ParsedDoc(doc_id or path.stem, str(path), kind, drop_repeated_lines(loader(path)))
    empty = [p.page for p in doc.pages if len(p.text.strip()) < 20]
    if kind == "pdf" and len(empty) == len(doc.pages):
        doc.warnings.append("no text layer (scanned PDF?); OCR is not supported")
    elif empty:
        doc.warnings.append(f"pages with almost no text: {empty}")
    return doc
