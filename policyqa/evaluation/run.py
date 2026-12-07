"""Run the evaluation set (FR-09).

    python -m policyqa.evaluation.run --retrieval-only   # search only, no LLM (fast; tune TOP_K, MIN_EVIDENCE_SCORE)
    python -m policyqa.evaluation.run                    # full pipeline with the LLM
    python -m policyqa.evaluation.run --limit 5 --mode bm25

Writes one JSON line per question and a summary to data/eval/results/.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import date
from pathlib import Path

from policyqa.answer.versions import in_force, reference_date
from policyqa.config import EVAL_DIR, MIN_EVIDENCE_SCORE, TOP_K
from policyqa.evaluation.metrics import by_type, reproducibility, score_row, shingles, summarize
from policyqa.security.auth import ROLE_ACCESS


def load_questions(path=EVAL_DIR / "questions.jsonl") -> list[dict]:
    path = Path(path)
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("//"):
            rows.append(json.loads(line))
    return rows


def as_of(q: dict) -> date | None:
    return date.fromisoformat(q["as_of"]) if q.get("as_of") else None


def retrieval_only(index, registry, q: dict) -> dict:
    t0 = time.time()
    ref = as_of(q) or reference_date(q["question"]) or date.today()
    hits = index.search(q["question"], top_k=TOP_K, visibility=ROLE_ACCESS[q["role"]],
                        doc_ids=in_force(registry, ref))
    weak = not hits or hits[0].score < MIN_EVIDENCE_SCORE
    return {"retrieved": [h.chunk.chunk_id for h in hits], "citations": [],
            "status": "declined" if weak else "answered", "answer": "",
            "top_score": hits[0].score if hits else None, "seconds": round(time.time() - t0, 2)}


async def run(args) -> dict:
    from policyqa.answer.pipeline import Assistant, load_parts, make_llm
    index, registry, audit = load_parts()
    if args.mode:
        index.mode = args.mode
    visibility_of = {d["doc_id"]: d["visibility"] for d in registry}
    questions = load_questions(args.file)[: args.limit or None]
    assistant = None if args.retrieval_only else Assistant(index, make_llm(), registry, audit)

    out_dir = EVAL_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    shingles_by_vis: dict[str, set] = {}
    for c in index.chunks:                                   # 8-word runs per visibility level, for text leaks
        shingles_by_vis.setdefault(visibility_of.get(c.doc_id, "internal"), set()).update(shingles(c.text))
    hidden_for: dict[str, set] = {}

    def hidden(role: str) -> set:
        if role not in hidden_for:
            allowed = ROLE_ACCESS[role]
            seen = set().union(*(s for v, s in shingles_by_vis.items() if v in allowed))
            hidden_for[role] = set().union(*(s for v, s in shingles_by_vis.items() if v not in allowed)) - seen
        return hidden_for[role]

    async def ask(q: dict) -> dict:
        if assistant is None:
            return retrieval_only(index, registry, q)
        try:
            return await assistant.ask(q["question"], user="eval", role=q["role"], ref=as_of(q))
        except Exception as e:                               # noqa: BLE001 - counted as an error, run goes on
            return {"status": "error", "error": f"{type(e).__name__}: {e}", "retrieved": [], "citations": []}

    rows, results = [], []
    with open(out_dir / f"{stamp}.jsonl", "w", encoding="utf-8") as f:
        for q in questions:
            r = await ask(q)
            results.append(r)
            ref = as_of(q) or reference_date(q["question"]) or date.today()
            s = score_row(q, r, ROLE_ACCESS[q["role"]], visibility_of,
                          in_force_ids=set(in_force(registry, ref)), hidden_shingles=hidden(q["role"]))
            rows.append(s)
            f.write(json.dumps({**s, "question": q["question"], "answer": r.get("answer", ""),
                                "version_note": r.get("version_note", ""), "conflicts": r.get("conflicts", []),
                                "cited": [c["evidence_id"] for c in r.get("citations", [])],
                                "gold_answer": q.get("gold_answer", ""), "top_score": r.get("top_score")}) + "\n")
            print(f"{q['id']:6s} {s['behaviour']:15s} {s['status']:9s} ok={s['behaviour_ok']!s:5s} "
                  f"hit={s['hit@k']!s:5s} {r.get('seconds')}s {q['question'][:50]}", flush=True)

    summary = {"mode": index.mode, "retrieval_only": args.retrieval_only, "top_k": TOP_K,
               "min_evidence_score": MIN_EVIDENCE_SCORE, **summarize(rows), "by_type": by_type(rows)}
    if args.repeat and assistant is not None:                # reproducibility: ask a spread of questions again
        step = max(1, len(questions) // args.repeat)
        picked = list(range(0, len(questions), step))[: args.repeat]
        again = [await ask(questions[i]) for i in picked]
        summary["reproducibility"] = reproducibility([results[i] for i in picked], again)
        summary["reproducibility_n"] = len(picked)
        print(f"reproducibility: {summary['reproducibility']} over {len(picked)} repeated questions", flush=True)
    (out_dir / f"{stamp}-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--file", default=str(EVAL_DIR / "questions.jsonl"), help="questions JSONL")
    ap.add_argument("--repeat", type=int, default=0, help="re-ask this many questions to measure reproducibility")
    ap.add_argument("--mode", choices=["bm25", "dense", "hybrid", "hybrid_rerank", "dense_rerank"])
    print(json.dumps(asyncio.run(run(ap.parse_args())), indent=2))
