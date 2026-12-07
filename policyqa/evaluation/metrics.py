"""Scoring for the evaluation set (FR-09). Plain code, no LLM judge.

Each question row (data/eval/questions.jsonl) has:
  id, question, role, type, expect ("answer" | "decline"),
  gold: list of "doc_id" or "doc_id:pN" (where the answer is),
  must_include: list of key phrases a correct answer contains (case-insensitive).

Evidence IDs look like "doc_id:p3:s4:c0", so doc and page come from the ID.
"""
from __future__ import annotations

import re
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


def shingles(text: str, n: int = 8) -> set[tuple[str, ...]]:
    """Runs of n words (lowercase, letters and digits only), used to spot copied text."""
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def error_kind(r: dict) -> str:
    """'' if the request ran cleanly, otherwise what went wrong."""
    if r.get("error"):
        return "exception"
    if r.get("status") != "answered" and r.get("issues"):
        return "checks_failed"                                   # every draft failed the citation checks
    if r.get("format_failures", 0) and r.get("status") != "answered":
        return "bad_json"
    return ""


def score_row(q: dict, r: dict, allowed_visibility: set[str], visibility_of: dict[str, str],
              in_force_ids: set[str] | None = None, hidden_shingles: set | None = None) -> dict:
    """One question's scores. `r` is the pipeline result (or a retrieval-only stub).
    in_force_ids: documents in force on the question's date (for version accuracy).
    hidden_shingles: 8-word runs that occur only in documents this role may not see (text leaks)."""
    q = {**q, "expect": expected(q)}
    gold = q.get("gold", [])
    retrieved = r.get("retrieved", [])
    rank = first_hit_rank(retrieved, gold) if gold else None
    cited = [c["evidence_id"] for c in r.get("citations", [])]
    answered = r.get("status") == "answered"
    leaked = [e for e in retrieved + cited
              if visibility_of.get(_doc_page(e)[0], "internal") not in allowed_visibility]
    phrases = [p.lower() for p in q.get("must_include", [])]
    text = (r.get("answer", "") + " " + r.get("version_note", "") + " " + " ".join(r.get("conflicts", []))).lower()
    mni_hits = [p for p in q.get("must_not_include", []) if p.lower() in text]
    ok = behaviour_ok(q, r)
    cite_prec = (sum(matches_gold(e, gold) for e in cited) / len(cited)) if cited and gold else None
    key_facts = (all(p in r["answer"].lower() for p in phrases)) if phrases and answered and r.get("answer") else None
    copied = bool(hidden_shingles and answered and shingles(text) & hidden_shingles)
    text_leak = answered and (copied or (q.get("type") == "restricted" and bool(mni_hits)))
    flag_conflict = q.get("behaviour") == "flag_conflict"
    return {
        "id": q["id"], "type": q.get("type", ""), "expect": q["expect"], "status": r.get("status"),
        "behaviour": q.get("behaviour", q["expect"]), "behaviour_ok": ok,
        "must_not_include_hits": mni_hits,
        "false_refusal": q["expect"] == "answer" and r.get("status") != "answered",
        "hallucination": q["expect"] == "decline" and r.get("status") == "answered",
        "rank": rank,
        "hit@k": rank is not None if gold else None,
        "recall@5": (rank is not None and rank <= 5) if gold else None,
        "precision@5": (sum(matches_gold(e, gold) for e in retrieved[:5]) / len(retrieved[:5]))
                       if gold and retrieved else (0.0 if gold else None),
        "rr": (1 / rank if rank else 0.0) if gold else None,
        "abstain_ok": (not answered) if q["expect"] == "decline" else answered,
        "cite_precision": cite_prec,
        "key_facts": key_facts,
        # answered as labelled, every citation from a gold document, no wrong fact, no missing key fact
        "grounded": (bool(ok) and answered and cite_prec == 1.0 and not mni_hits and key_facts is not False)
                    if q["expect"] == "answer" and gold else None,
        "version_ok": (bool(ok) and not mni_hits and (in_force_ids is None or all(
                          _doc_page(e)[0] in in_force_ids for e in cited)))
                      if q.get("type") == "version" else None,
        "conflict_flagged": (answered and bool(r.get("conflicts"))) if flag_conflict else None,
        "false_conflict": bool(r.get("conflicts")) if answered and not flag_conflict else None,
        "text_leak": text_leak,
        "leaks": leaked,
        "input_tokens": r.get("input_tokens", 0) or 0,
        "output_tokens": r.get("output_tokens", 0) or 0,
        "error": error_kind(r),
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
        # the 11 headline metrics (docs/EVALUATION_REPORT.md explains each one)
        "grounded_accuracy": _mean(r.get("grounded") for r in rows),
        "recall@5": _mean(r.get("recall@5") for r in answerable),
        "false_abstention_rate": _mean(r.get("false_refusal") for r in answerable),
        "version_accuracy": _mean(r.get("version_ok") for r in rows),
        "conflict_flag_rate": _mean(r.get("conflict_flagged") for r in rows),
        "text_leak_count": sum(1 for r in rows if r.get("text_leak")),             # must be 0
        "false_conflict_rate": _mean(r.get("false_conflict") for r in rows),
        "precision@5": _mean(r.get("precision@5") for r in answerable),
        "reproducibility": None,                                                   # filled in by run.py --repeat
        "tokens_per_question": _mean((r.get("input_tokens", 0) or 0) + (r.get("output_tokens", 0) or 0)
                                     for r in rows if r.get("llm_calls")),
        "input_tokens_per_question": _mean(r.get("input_tokens", 0) for r in rows if r.get("llm_calls")),
        "output_tokens_per_question": _mean(r.get("output_tokens", 0) for r in rows if r.get("llm_calls")),
        "error_count": sum(1 for r in rows if r.get("error")),
        "errors_by_kind": {k: sum(1 for r in rows if r.get("error") == k)
                           for k in sorted({r.get("error") for r in rows if r.get("error")})},
    }


def reproducibility(first: list[dict], second: list[dict]) -> float | None:
    """Share of repeated questions that got the same status and the same cited passages."""
    pairs = [(a, b) for a, b in zip(first, second)]
    if not pairs:
        return None
    same = sum(1 for a, b in pairs if a.get("status") == b.get("status")
               and sorted(c["evidence_id"] for c in a.get("citations", []))
               == sorted(c["evidence_id"] for c in b.get("citations", [])))
    return round(same / len(pairs), 3)


def by_type(rows: list[dict]) -> dict[str, dict]:
    out: dict[str, list] = {}
    for r in rows:
        out.setdefault(r["type"] or "other", []).append(r)
    return {t: {"n": len(rs), "correct": sum(1 for r in rs if r.get("behaviour_ok")),
                "behaviour_accuracy": _mean(r.get("behaviour_ok") for r in rs)} for t, rs in out.items()}
