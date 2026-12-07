"""Hybrid retrieval, adapted from DocAgent: FAISS dense search + BM25, fused with
Reciprocal Rank Fusion, then re-ranked by a cross-encoder (FR-02).

Filters (the user's visible levels, the versions in force, a policy family) are
applied *before* ranking (FR-07, layer 1): a chunk the user may not see never
enters the candidate list, so it can't reach the LLM, the answer or the logs.

RRF (Cormack et al., 2009): score(d) = sum over rankers of 1 / (60 + rank of d).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from policyqa.config import RETRIEVAL_CANDIDATES, RETRIEVAL_MODE, TOP_K
from policyqa.ingest.chunk import Chunk
from policyqa.retrieval.bm25 import BM25

RRF_K = 60
MODES = ("bm25", "dense", "hybrid", "hybrid_rerank", "dense_rerank")


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


class HybridIndex:
    def __init__(self, chunks: list[Chunk], faiss_index, bm25: BM25, embedder=None, reranker=None):
        self.chunks, self.faiss, self.bm25 = chunks, faiss_index, bm25
        self.embedder, self.reranker = embedder, reranker
        self.mode, self.bm25_weight, self.candidates = RETRIEVAL_MODE, 1.0, RETRIEVAL_CANDIDATES
        self._vis = np.array([c.visibility for c in chunks])
        self._doc = np.array([c.doc_id for c in chunks])
        self._family = np.array([c.family for c in chunks])
        self.by_id = {c.chunk_id: c for c in chunks}

    # ------------------------------------------------------------- build / io
    @classmethod
    def build(cls, chunks: list[Chunk], embedder, batch_size: int = 64) -> "HybridIndex":
        emb = embedder.encode([c.index_text() for c in chunks], batch_size=batch_size)
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)
        return cls(chunks, index, BM25().fit([c.index_text() for c in chunks]), embedder)

    def add(self, chunks: list[Chunk]) -> None:
        """Add new chunks (an uploaded document) without rebuilding: embed only the new
        chunks, append them to FAISS and refit BM25 (cheap) over all chunks."""
        if not chunks:
            return
        self.faiss.add(self.embedder.encode([c.index_text() for c in chunks]))
        self.chunks = self.chunks + chunks
        self.bm25 = BM25().fit([c.index_text() for c in self.chunks])
        self._vis = np.array([c.visibility for c in self.chunks])
        self._doc = np.array([c.doc_id for c in self.chunks])
        self._family = np.array([c.family for c in self.chunks])
        self.by_id = {c.chunk_id: c for c in self.chunks}

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.faiss, str(path / "faiss.index"))
        self.bm25.save(path)
        with open(path / "chunks.jsonl", "w", encoding="utf-8") as fh:
            for c in self.chunks:
                fh.write(json.dumps(c.to_dict()) + "\n")

    @classmethod
    def load(cls, path: Path, embedder=None, reranker=None) -> "HybridIndex":
        chunks = [Chunk(**json.loads(line)) for line in
                  (path / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
        fx = faiss.read_index(str(path / "faiss.index"))
        if fx.ntotal != len(chunks):
            raise ValueError(f"{fx.ntotal} vectors for {len(chunks)} chunks")
        return cls(chunks, fx, BM25.load(path), embedder, reranker)

    # --------------------------------------------------------------- filters
    def mask(self, visibility=None, doc_ids=None, family: str | None = None) -> np.ndarray:
        m = np.ones(len(self.chunks), dtype=bool)
        if visibility is not None:
            m &= np.isin(self._vis, list(visibility))
        if doc_ids is not None:
            m &= np.isin(self._doc, list(doc_ids))
        if family:
            m &= self._family == family
        return m

    # --------------------------------------------------------------- rankers
    def dense(self, query: str, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        q = self.embedder.encode([query], query=True)
        if mask is None:
            scores, ids = self.faiss.search(q, k)
        else:
            allowed = np.flatnonzero(mask).astype(np.int64)
            if len(allowed) == 0:
                return []
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(allowed))
            scores, ids = self.faiss.search(q, min(k, len(allowed)), params=params)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    def sparse(self, query: str, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        s = self.bm25.scores(query)
        if mask is not None:
            s = np.where(mask, s, -np.inf)
        k = min(k, int(np.isfinite(s).sum()))
        if k <= 0:
            return []
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top])]
        return [(int(i), float(s[i])) for i in top if s[i] > 0]

    @staticmethod
    def rrf(*rankings, weights=None) -> list[tuple[int, float]]:
        weights = weights or (1.0,) * len(rankings)
        fused: dict[int, float] = {}
        for w, ranking in zip(weights, rankings):
            for rank, (i, _) in enumerate(ranking, 1):
                fused[i] = fused.get(i, 0.0) + w / (RRF_K + rank)
        return sorted(fused.items(), key=lambda kv: -kv[1])

    def rerank(self, query: str, cand: list[int]) -> list[tuple[int, float]]:
        scores = self.reranker.score(query, [self.chunks[i].index_text() for i in cand])
        return sorted(zip(cand, scores.tolist()), key=lambda kv: -kv[1])

    # ---------------------------------------------------------------- search
    def search(self, query: str, top_k: int = TOP_K, visibility=None, doc_ids=None, family: str | None = None,
               mode: str | None = None) -> list[Hit]:
        """Always pass `visibility` (the user's allowed levels) from the app."""
        mode = mode or self.mode
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        m = self.mask(visibility, doc_ids, family)
        if not m.any():
            return []
        m = None if m.all() else m
        n = self.candidates
        if mode == "bm25":
            ranked = self.sparse(query, top_k, m)
        elif mode == "dense":
            ranked = self.dense(query, top_k, m)
        elif mode == "dense_rerank":
            ranked = self.rerank(query, [i for i, _ in self.dense(query, n, m)])
        else:
            ranked = self.rrf(self.dense(query, n, m), self.sparse(query, n, m), weights=(1.0, self.bm25_weight))
            if mode == "hybrid_rerank" and ranked:
                ranked = self.rerank(query, [i for i, _ in ranked[:n]])
        return [Hit(self.chunks[i], float(s), r) for r, (i, s) in enumerate(ranked[:top_k], 1)]


def load_index(path: Path | None = None) -> HybridIndex:
    from policyqa.config import INDEX_DIR
    from policyqa.retrieval.models import Embedder, Reranker
    return HybridIndex.load(path or INDEX_DIR, Embedder(), Reranker())
