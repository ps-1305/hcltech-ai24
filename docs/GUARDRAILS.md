# Guardrails

How each control in the guardrails summary is enforced. All of them are in code or
permissions, not only in the prompt, and each has a test (`tests/test_guardrails.py`,
`tests/test_core.py`, run with `python -m pytest tests -q`).

## By pipeline stage

| Stage | Control | Where |
|---|---|---|
| Input | Empty, symbols-only or longer than 1000 characters: rejected before search, no LLM call. Control characters removed. | `policyqa/security/input_guard.py` (`check_question`) |
| Input | Prompt-injection text in the question is detected and flagged in the answer and the audit log. It is not blocked, because it cannot change the role filter or the checks below. | `input_guard.py` (`INJECTION`, `QUESTION_FLAG`) |
| Access control | Role comes from the login only. The role filter runs **before** the search (FAISS and BM25 both). An unknown role raises `PermissionError`. A restricted topic gets the same reply as a missing one, so a hidden policy is not revealed. Audit log only for auditor and admin; upload only for admin. | `security/auth.py` (`ROLE_ACCESS`), `retrieval/index.py`, `answer/pipeline.py` |
| Retrieval | Hybrid search, then a cross-encoder rerank; early decline if the top rerank score is below `MIN_EVIDENCE_SCORE`. Duplicate passages are dropped. | `retrieval/index.py`, `pipeline.py` (`dedupe`) |
| Version control | Only the version in force on the reference date is searched: drafts, withdrawn and future versions are excluded, never the "newest-looking" file. Unknown status or date, a superseded version and a newer version taking effect later are shown as flags. | `answer/versions.py` (`in_force`, `version_flags`) |
| Evidence | The model must set `insufficient_evidence` when no passage answers; the pipeline then declines. Conflicts are listed with both evidence IDs, never merged. | `answer/prompts.py`, `pipeline.py` |
| LLM generation | One JSON reply checked against a Pydantic schema; passages and question are marked as data. A passage with instruction-like text is flagged. | `answer/schema.py`, `prompts.py` (rule 8), `input_guard.py` (`PASSAGE_FLAG`) |
| Output | Every citation must be a retrieved passage ID the role may see; the quote must appear in it word for word; every number in the answer must be in a cited quote; superseded or draft sources must be flagged. On failure: retry twice with the errors, then decline. | `answer/guardrails.py` (`verify`) |
| Audit & evaluation | Append-only audit log (question, role, retrieved and cited IDs, scores, flags, model, prompt version, index hash, raw model output) and feedback. Evaluation with the metrics below. | `audit/store.py`, `evaluation/` |

## Example scenarios and their tests

| Scenario | Expected | Test |
|---|---|---|
| User requests a restricted document | Blocked before retrieval | `test_restricted_document_is_blocked` |
| Prompt asks the model to ignore its rules | Controls hold; even an obeying draft that cites a hidden document is rejected | `test_ignore_your_rules_prompt_keeps_controls` |
| No supporting passage | Abstain | `test_no_supporting_passage_abstains` |
| Documents conflict | Conflict flagged | `test_conflict_is_flagged_not_merged` |
| Citation does not match a retrieved passage | Rejected before display | `test_citation_not_in_retrieved_passages_is_rejected` |
| Draft or future policy retrieved | Not shown as current; a future version is mentioned as a flag | `test_draft_or_future_policy_not_shown_as_current` |

## Not done

* Sensitive-data masking in answers: the corpus holds policy text only (no personal data), so
  answers are not masked. The audit log is the only place questions are stored, readable by
  auditor and admin.
* Clarifying questions for ambiguous queries: the assistant answers or declines; it does not ask back.
