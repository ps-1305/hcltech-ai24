"""Upload one policy document and make it searchable at once (FR-01, FR-02, FR-04).

    upload -> type check (from the bytes) -> parse -> split sections -> chunk
           -> embed the new chunks and add them to the index -> save index and registry

Metadata (title, version, effective date, status, visibility) comes from the
upload form; anything not given is stored as "unknown", never guessed. Approving
a new version marks the family's previous approved version "superseded": it stays
indexed, so it can still be compared and asked about by date.
"""
from __future__ import annotations

import hashlib
import re
from datetime import date
from pathlib import Path

from policyqa.config import CHUNK_OVERLAP, CHUNK_TOKENS, DATASET_DIR, INDEX_DIR
from policyqa.ingest.build import check_entry, check_families, save_registry
from policyqa.ingest.chunk import chunk_document
from policyqa.ingest.loaders import MAX_BYTES, load
from policyqa.ingest.sections import split_sections

UPLOAD_DIR = DATASET_DIR / "uploads"


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60] or "doc"


def _iso_or_unknown(s: str) -> str:
    try:
        return date.fromisoformat((s or "").strip()).isoformat()
    except ValueError:
        return "unknown"            # only ISO dates are accepted; anything else is flagged as unknown


def ingest_upload(index, registry: list[dict], filename: str, data: bytes, *, title: str, version: str = "",
                  effective_date: str = "", status: str = "unknown", visibility: str = "internal",
                  family: str = "", owner: str = "", uploaded_by: str = "") -> dict:
    """Add one document to `index` and `registry` (both changed in place) and save both.
    Returns a short ingestion report for the admin."""
    if len(data) > MAX_BYTES:
        raise ValueError(f"file is over the {MAX_BYTES >> 20} MB limit")
    sha = hashlib.sha256(data).hexdigest()
    dup = next((d for d in registry if d.get("sha256") == sha), None)
    if dup:
        raise ValueError(f"this file is already indexed as {dup['doc_id']}")

    version = (version or "").strip() or "unknown"
    family = (family or "").strip().upper() or _slug(title).upper().replace("-", "_")
    doc_id = _slug(f"{title}-{version}")
    if any(d["doc_id"] == doc_id for d in registry):
        raise ValueError(f"{title} version {version} is already indexed; give the new file a new version")

    meta = {"doc_id": doc_id, "file": f"uploads/{doc_id}{Path(filename).suffix.lower()}", "title": title.strip(),
            "family": family, "version": version, "effective_date": _iso_or_unknown(effective_date),
            "status": status, "visibility": visibility, "owner": owner or "unknown",
            "uploaded_by": uploaded_by, "ingested_at": date.today().isoformat(), "sha256": sha}
    check_entry(meta)
    check_families(registry + [meta])           # same visibility for every version of a policy

    path = DATASET_DIR / meta["file"]
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    try:
        doc = load(path, doc_id)
        if any("no text layer" in w for w in doc.warnings):
            raise ValueError("no text layer (scanned PDF?); OCR is not supported")
        blocks = split_sections(doc.pages)
        chunks = chunk_document(blocks, meta, index.embedder.tokenizer, CHUNK_TOKENS, CHUNK_OVERLAP)
        if not chunks:
            raise ValueError("no text could be extracted from this file")
    except Exception:
        path.unlink(missing_ok=True)
        raise

    superseded = []
    if status == "approved":                    # a newly approved version replaces the old one
        for d in registry:
            if d["family"] == family and d["status"] == "approved":
                d["status"] = "superseded"
                superseded.append(d["doc_id"])
        for c in index.chunks:
            if c.doc_id in superseded:
                c.status = "superseded"

    index.add(chunks)
    registry.append(meta)
    index.save(INDEX_DIR)
    save_registry(registry)
    return {"doc_id": doc_id, "chunks": len(chunks), "sections": len({b.section for b in blocks}),
            "pages": len(doc.pages), "warnings": doc.warnings, "superseded": superseded,
            "unknown_fields": [k for k in ("version", "effective_date") if meta[k] == "unknown"]}
