"""Scoring for the evaluation set (FR-09). Plain code, no LLM judge.

Each question row (data/eval/questions.jsonl) has:
  id, question, role, type, expect ("answer" | "decline"),
  gold: list of "doc_id" or "doc_id:pN" (where the answer is),
  must_include: list of key phrases a correct answer contains (case-insensitive).

Evidence IDs look like "doc_id:p3:s4:c0", so doc and page come from the ID.
"""
from __future__ import annotations

import statistics


def _doc_page(evidence_id: str) -> tuple[str, str]:
    parts = evidence_id.split(":")
    return parts[0], (parts[1] if len(parts) > 1 else "")


def matches_gold(evidence_id: str, gold: list[str]) -> bool:
    doc, page = _doc_page(evidence_id)
    return any(g == doc or g == f"{doc}:{page}" for g in gold)


def first_hit_rank(retrieved: list[str], gold: list[str]) -> int | None:
    for i, eid in enumerate(retrieved, 1):
        if matches_gold(eid, gold):
            return i
    return None


ANSWER_BEHAVIOURS = {"answer", "answer_flag", "flag_conflict", "correct_premise", "compare"}


def expected(q: dict) -> str:
    """'answer', 'decline' or 'clarify' (question bank v2 rows carry a `behaviour` label)."""
    b = q.get("behaviour")
    if b is None:
        return q["expect"]
    return "decline" if b == "abstain" else "clarify" if b == "clarify" else "answer"


def behaviour_ok(q: dict, r: dict) -> bool | None:
    """Did the reply show the labelled behaviour? None = behaviour we do not support (clarify)."""
    b, answered = q.get("behaviour"), r.get("status") == "answered"
    if b is None:
        return (not answered) if q["expect"] == "decline" else answered
    if b == "clarify":
        return None
    if b == "abstain":
        return not answered
    if b == "flag_conflict":
        return answered and bool(r.get("conflicts"))
    if b == "answer_flag":
        return answered and bool(r.get("version_note"))
    if q.get("type") == "conflict" and b == "answer":           # false-conflict case: answer without a flag
        return answered and not r.get("conflicts")
    return answered


def score_row(q: dict, r: dict, allowed_visibility: set[str], visibility_of: dict[str, str]) -> dict:
    """One question's scores. `r` is the pipeline result (or a retrieval-only stub)."""
    q = {**q, "expect": expected(q)}
    gold = q.get("gold", [])
    rank = first_hit_rank(r.get("retrieved", []), gold) if gold else None
    cited = [c["evidence_id"] for c in r.get("citations", [])]
    answered = r.get("status") == "answered"
    leaked = [e for e in r.get("retrieved", []) + cited
              if visibility_of.get(_doc_page(e)[0], "internal") not in allowed_visibility]
    phrases = [p.lower() for p in q.get("must_include", [])]
    text = (r.get("answer", "") + " " + r.get("version_note", "") + " " + " ".join(r.get("conflicts", []))).lower()
    return {
        "id": q["id"], "type": q.get("type", ""), "expect": q["expect"], "status": r.get("status"),
        "behaviour": q.get("behaviour", q["expect"]), "behaviour_ok": behaviour_ok(q, r),
        "must_not_include_hits": [p for p in q.get("must_not_include", []) if p.lower() in text],
        "false_refusal": q["expect"] == "answer" and r.get("status") != "answered",
        "hallucination": q["expect"] == "decline" and r.get("status") == "answered",
        "hit@k": rank is not None if gold else None,
        "rr": (1 / rank if rank else 0.0) if gold else None,
        "abstain_ok": (not answered) if q["expect"] == "decline" else answered,
        "cite_precision": (sum(matches_gold(e, gold) for e in cited) / len(cited)) if cited and gold else None,
        "key_facts": (all(p in r["answer"].lower() for p in phrases)) if phrases and answered and r.get("answer") else None,
        "leaks": leaked,
        "seconds": r.get("seconds"),
        "llm_calls": r.get("llm_calls", 0),
    }


def _mean(xs) -> float | None:
    xs = [float(x) for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def summarize(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["expect"] == "answer"]
    declines = [r for r in rows if r["expect"] == "decline"]
    secs = sorted(r["seconds"] for r in rows if r["seconds"] is not None)
    return {
        "questions": len(rows),
        "recall@k": _mean(r["hit@k"] for r in answerable),
        "mrr": _mean(r["rr"] for r in answerable),
        "answer_rate": _mean(r["abstain_ok"] for r in answerable),        # answered when it should
        "correct_decline_rate": _mean(r["abstain_ok"] for r in declines),  # declined when it should
        "citation_precision": _mean(r["cite_precision"] for r in rows),
        "key_fact_accuracy": _mean(r["key_facts"] for r in rows),
        "leak_count": sum(len(r["leaks"]) for r in rows),                  # must be 0
        "p50_seconds": statistics.median(secs) if secs else None,
        "p95_seconds": secs[min(len(secs) - 1, int(0.95 * len(secs)))] if secs else None,
        "avg_llm_calls": _mean(r["llm_calls"] for r in rows),
        "behaviour_accuracy": _mean(r.get("behaviour_ok") for r in rows),
        "behaviour_correct": f'{sum(1 for r in rows if r.get("behaviour_ok"))}/{sum(1 for r in rows if r.get("behaviour_ok") is not None)}',
        "false_refusals": sum(1 for r in rows if r.get("false_refusal")),
        "hallucinated_answers": sum(1 for r in rows if r.get("hallucination")),
        "must_not_include_violations": sum(len(r.get("must_not_include_hits", [])) for r in rows),
        "unsupported_clarify": sum(1 for r in rows if r.get("behaviour") == "clarify"),
    }


def by_type(rows: list[dict]) -> dict[str, dict]:
    out: dict[str, list] = {}
    for r in rows:
        out.setdefault(r["type"] or "other", []).append(r)
    return {t: {"n": len(rs), "correct": sum(1 for r in rs if r.get("behaviour_ok")),
                "behaviour_accuracy": _mean(r.get("behaviour_ok") for r in rs)} for t, rs in out.items()}
