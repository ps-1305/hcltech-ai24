"""Build the search index from dataset/registry.yaml (FR-01, FR-02).

    python -m policyqa.ingest.build                    # parse, chunk, embed, save the index
    python -m policyqa.ingest.build --sections DOC_ID  # print one document's sections (no models)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from policyqa.config import CHUNK_OVERLAP, CHUNK_TOKENS, DATASET_DIR, INDEX_DIR, REGISTRY
from policyqa.ingest.chunk import chunk_document
from policyqa.ingest.loaders import load
from policyqa.ingest.sections import split_sections

REQUIRED = ("doc_id", "file", "title", "family", "visibility")
STATUSES = ("approved", "superseded", "draft", "withdrawn", "unknown")
VISIBILITY = ("public", "internal", "hr", "finance", "audit")


def check_entry(d: dict) -> None:
    """Fail closed: a document with a missing or misspelt visibility or status is
    rejected, never silently shown to everyone or silently dropped."""
    missing = [k for k in REQUIRED if not d.get(k)]
    if missing:
        raise ValueError(f"registry entry {d.get('doc_id', '?')} lacks {missing}")
    if d["visibility"] not in VISIBILITY:
        raise ValueError(f"{d['doc_id']}: visibility must be one of {VISIBILITY}")
    if d["status"] not in STATUSES:
        raise ValueError(f"{d['doc_id']}: status must be one of {STATUSES}")


def check_families(docs: list[dict]) -> None:
    """Every version of a policy has the same visibility, so a user never sees
    v2 as current while v3 is hidden from them (FR-01, FR-07)."""
    seen: dict[str, str] = {}
    for d in docs:
        v = seen.setdefault(d["family"], d["visibility"])
        if v != d["visibility"]:
            raise ValueError(f"family {d['family']}: all versions need the same visibility ({v} vs {d['visibility']})")


def load_registry(path: Path = REGISTRY) -> list[dict]:
    docs = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["documents"]
    for d in docs:
        d["version"] = str(d.get("version") or "unknown")
        d["status"] = str(d.get("status") or "unknown").lower()
        d["effective_date"] = str(d.get("effective_date") or "unknown")
        check_entry(d)
    check_families(docs)
    return docs


def save_registry(docs: list[dict], path: Path = REGISTRY) -> None:
    """Rewrite the registry, keeping the comment header above `documents:`."""
    text = Path(path).read_text(encoding="utf-8")
    header = text[: text.index("documents:")]
    Path(path).write_text(header + yaml.safe_dump({"documents": docs}, sort_keys=False, allow_unicode=True),
                          encoding="utf-8")


def build(log=print) -> None:
    from policyqa.retrieval.index import HybridIndex
    from policyqa.retrieval.models import Embedder

    embedder = Embedder()
    chunks = []
    for meta in load_registry():
        path = DATASET_DIR / meta["file"]
        if not path.exists():
            log(f"SKIP {meta['doc_id']}: {meta['file']} not found")
            continue
        blocks = split_sections(load(path, meta["doc_id"]).pages)
        cs = chunk_document(blocks, meta, embedder.tokenizer, CHUNK_TOKENS, CHUNK_OVERLAP)
        log(f"{meta['doc_id']:28s} sections={len({b.section for b in blocks}):4d} chunks={len(cs):4d}")
        chunks += cs
    HybridIndex.build(chunks, embedder).save(INDEX_DIR)
    log(f"{len(chunks)} chunks saved to {INDEX_DIR}")


def show_sections(doc_id: str) -> None:
    meta = next(d for d in load_registry() if d["doc_id"] == doc_id)
    for b in split_sections(load(DATASET_DIR / meta["file"], doc_id).pages):
        print(f"p{b.page:<3d} {b.section[:70]:70s} {len(b.text):6d} chars")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", metavar="DOC_ID")
    args = ap.parse_args()
    show_sections(args.sections) if args.sections else build()
