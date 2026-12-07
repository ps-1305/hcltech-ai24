"""Answer one question (FR-03 to FR-07):

    role filter + version filter -> hybrid search + re-rank -> weak evidence? decline
    -> one LLM call returning JSON -> guardrail checks -> pass: answer
                                                      -> fail: retry (max 2), then decline
    -> audit log

The same reply is used for a topic no policy covers and for a topic only in
documents the user may not see, so a user can't tell a hidden policy exists.
"""
from __future__ import annotations

import hashlib
import time
import uuid
from datetime import date

from policyqa.answer.guardrails import verify
from policyqa.answer.prompts import PROMPT_VERSION, SYSTEM, user_message
from policyqa.answer.schema import Draft
from policyqa.answer.versions import in_force, reference_date, version_flags
from policyqa.config import (ANSWER_MAX_TOKENS, GROQ_API_KEY, INDEX_DIR, LLM_PROVIDER, MAX_RETRIES,
                             MIN_EVIDENCE_SCORE, TOP_K)
from policyqa.security.auth import ROLE_ACCESS
from policyqa.security.input_guard import PASSAGE_FLAG, check_question, instruction_like

NO_ANSWER = ("The policies available to you do not cover this. "
             "Please contact the policy owner or the Compliance team.")


def raw_text(data) -> str:
    """The model's reply text, from an Ollama reply ({"message": ...}) or an
    OpenAI-compatible one such as Groq ({"choices": [{"message": ...}]}), for the audit log."""
    if not isinstance(data, dict):
        return str(data or "")
    if data.get("choices"):
        return (data["choices"][0].get("message") or {}).get("content") or ""
    return (data.get("message") or {}).get("content") or ""


def dedupe(hits):
    """Drop passages whose text repeats a higher-ranked one (duplicate handling)."""
    seen, out = set(), []
    for h in hits:
        key = " ".join(h.chunk.text.lower().split())
        if key not in seen:
            seen.add(key)
            out.append(h)
    return out


def _cite(n: int, c, quote: str) -> dict:
    return {"n": n, "evidence_id": c.chunk_id, "quote": quote, "doc": c.title, "version": c.version,
            "status": c.status, "section": c.section, "page": c.page}


class Assistant:
    def __init__(self, index, llm, registry: list[dict], audit=None):
        self.index, self.llm, self.registry, self.audit = index, llm, registry, audit

    async def ask(self, question: str, user: str, role: str, ref: date | None = None) -> dict:
        t0 = time.time()
        if role not in ROLE_ACCESS:                 # missing or unclear permission: deny
            raise PermissionError("unknown role")
        allowed = ROLE_ACCESS[role]                 # role comes from the login, never from the question
        check = check_question(question)            # input guardrail: empty, too long, injection flag
        question = check.question
        ref = ref or reference_date(question) or date.today()      # an explicit as-of date wins
        hits = []
        if check.ok:
            hits = dedupe(self.index.search(question, top_k=TOP_K, visibility=allowed,
                                            doc_ids=in_force(self.registry, ref)))
        result = {"request_id": uuid.uuid4().hex[:12], "question": question, "role": role,
                  "reference_date": ref.isoformat(), "retrieved": [h.chunk.chunk_id for h in hits],
                  "top_score": round(hits[0].score, 3) if hits else None,
                  "scores": {h.chunk.chunk_id: round(h.score, 3) for h in hits}, "status": "declined",
                  "answer": NO_ANSWER, "citations": [], "version_note": "", "conflicts": [], "flags": [],
                  "missing": "", "issues": [], "llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "raw": []}
        result["flags"] = list(check.flags)
        if any(instruction_like(h.chunk.text) for h in hits):
            result["flags"].append(PASSAGE_FLAG)
        if not check.ok:                                             # rejected input: no search, no LLM call
            result.update(answer=check.reason, missing=check.reason, issues=["input rejected"])
            return self._finish(result, user, t0)
        if not hits or hits[0].score < MIN_EVIDENCE_SCORE:          # early decline (FR-06)
            result["missing"] = "No passage matched the question closely enough."
            return self._finish(result, user, t0)

        evidence = {h.chunk.chunk_id: h.chunk for h in hits}
        feedback = None
        for attempt in range(MAX_RETRIES + 1):
            msg = user_message(question, [h.chunk for h in hits], feedback)
            draft, rec, raw = await self.llm.parse(system=SYSTEM, messages=[{"role": "user", "content": msg}],
                                                   output_format=Draft, effort="low",
                                                   max_tokens=ANSWER_MAX_TOKENS, tag=f"answer-{attempt}")
            result["llm_calls"] += 1
            result["input_tokens"] += (rec or {}).get("input_tokens", 0) or 0
            result["output_tokens"] += (rec or {}).get("output_tokens", 0) or 0
            result["raw"].append(raw_text(raw))
            if draft is None:
                result["format_failures"] = result.get("format_failures", 0) + 1
                feedback = ["Your reply did not match the required JSON format."]
                continue
            if draft.insufficient_evidence:
                result["missing"] = draft.missing
                break
            verdict = verify(draft, evidence, question, allowed)
            if verdict.ok:
                result.update(status="answered", answer=draft.answer, version_note=draft.version_note,
                              conflicts=draft.conflicts, issues=[],
                              citations=[_cite(i + 1, evidence[c.evidence_id], c.quote)
                                         for i, c in enumerate(draft.citations)])
                result["flags"] += version_flags(self.registry, {evidence[c.evidence_id].doc_id for c in draft.citations},
                                                 ref, allowed)
                break
            feedback = result["issues"] = verdict.issues
        return self._finish(result, user, t0)

    def _finish(self, result: dict, user: str, t0: float) -> dict:
        result["seconds"] = round(time.time() - t0, 2)
        if self.audit is not None:
            self.audit.log_request(user, result, model=getattr(self.llm, "model", ""), prompt_version=PROMPT_VERSION)
        return result


def index_hash() -> str:
    """Short hash of the indexed chunks, stored in the audit log so an answer can be reproduced."""
    p = INDEX_DIR / "chunks.jsonl"
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12] if p.exists() else ""


def load_parts():
    """Index, registry and audit store, loaded once (the app caches this)."""
    from policyqa.audit.store import AuditStore
    from policyqa.ingest.build import load_registry
    from policyqa.retrieval.index import load_index
    return load_index(), load_registry(), AuditStore(index_hash=index_hash())


def make_llm():
    """The hosted model with the local one as fallback, or the local one alone (see config.LLM_PROVIDER).
    A new object per call: each Streamlit request runs in its own event loop."""
    from policyqa.llm import LocalLLM
    if LLM_PROVIDER == "local" or (LLM_PROVIDER == "auto" and not GROQ_API_KEY):
        return LocalLLM()
    from policyqa.llm_hosted import FallbackLLM, HostedLLM
    return FallbackLLM(HostedLLM(), LocalLLM())
