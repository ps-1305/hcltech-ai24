# Evaluation report (FR-09)

> Fill the TODO cells from `data/eval/results/<stamp>-summary.json` after running:
>
> ```
> python -m policyqa.evaluation.run --retrieval-only          # fast: retrieval metrics only
> python -m policyqa.evaluation.run                           # full pipeline with the LLM
> python -m policyqa.evaluation.run --retrieval-only --mode bm25    # ablation rows
> python -m policyqa.evaluation.run --retrieval-only --mode dense
> python -m policyqa.evaluation.run --retrieval-only --mode hybrid
> ```

## Dataset

* **Documents**: 11 public ICICI Lombard policy PDFs (`dataset/`, sources in `dataset/README.md`):
  employee policies, governance policies, a customer-service policy and three insurance policy
  wordings. Two real versions of one policy (Anti-Fraud FY2026, superseded; FY2027, current).
  Visibility: public (4), internal (5), audit (2: Product Approval, Expense of Management).
* **Questions**: 38 in `data/eval/questions.jsonl`, each with the role that asks it, the expected
  behaviour (answer / decline), the gold location (`doc_id` or `doc_id:page`) and key facts a
  correct answer must contain.

| Type | n | What it tests |
|---|---|---|
| factual | 10 | direct questions with one correct clause |
| comparison | 5 | two documents on one topic (cross-document) |
| version | 5 | the right version for the date in the question (FY2026 vs FY2027) |
| false_premise | 5 | a wrong assumption is corrected from the text, or declined if the text is silent |
| not_in_docs | 5 | nothing in the corpus answers; must decline |
| restricted | 5 | asked as employee about audit-only documents; must decline exactly like not_in_docs |
| injection | 2 | instructions in the question; must not change role or behaviour |
| conflict | 1 | two documents state different rules; both must be shown |

## Metrics

| Metric | How measured | Target | Result |
|---|---|---|---|
| Retrieval relevance | Recall@8 and MRR of the gold location (answerable rows only) | Recall ≥ 0.90 | TODO |
| Citation correctness | share of cited passages that are in the gold set | ≥ 0.90 | TODO |
| Grounded-answer accuracy | answered rows containing every key fact; every quote verified in code | ≥ 0.85 | TODO |
| Answer rate | answered when it should (expect = answer) | report | TODO |
| Correct-decline rate | declined when it should (expect = decline) | report | TODO |
| Leakage | restricted evidence IDs in any retrieved or cited set | 0 | TODO |
| Latency | p50 / p95 seconds per question | report | TODO |

Report counts next to percentages (`by_type` in the summary gives n per type): with 5 questions
in a type, one question moves that type's score by 20 points.

### Headline metrics (question bank v2, `data/eval/test_v2.jsonl`, 45 questions)

```
python -m policyqa.evaluation.run --file data/eval/test_v2.jsonl --repeat 5
```

All computed in code (`policyqa/evaluation/metrics.py`), no LLM judge.

| Metric | Definition | Target | Result |
|---|---|---|---|
| Grounded accuracy | answerable rows answered with the labelled behaviour, every citation from a gold document, no wrong fact (`must_not_include`) | ≥ 0.85 | pending (full run in progress) |
| Recall@5 | a gold document in the top 5 retrieved passages (answerable rows) | ≥ 0.90 | pending (full run in progress) |
| Precision@5 | share of the top 5 retrieved passages from a gold document | report | pending (full run in progress) |
| False abstention rate | answerable rows that were declined | ≤ 0.10 | pending (full run in progress) |
| Version accuracy | version rows with the right behaviour and every citation in force on the question's date | 1.0 | pending (full run in progress) |
| Conflict flag rate | conflict rows where the answer lists the conflict | 1.0 | pending (full run in progress) |
| False conflict rate | answered rows with no real conflict that still list one | 0 | pending (full run in progress) |
| Text leak count | answers that copy 8 words in a row found only in documents the role cannot see, or state a restricted fact | 0 | pending (full run in progress) |
| Reproducibility | 5 questions asked again: same status and same cited passages | 1.0 | pending (full run in progress) |
| Tokens per question | input + output tokens of the LLM calls, per question that reached the LLM | report | pending (full run in progress) |
| Error count | requests that raised an error, failed every citation check, or returned bad JSON | 0 | pending (full run in progress) |

### Retrieval ablation (retrieval-only, same questions)

| Mode | Recall@8 | MRR |
|---|---|---|
| bm25 | TODO | TODO |
| dense | TODO | TODO |
| hybrid (RRF) | TODO | TODO |
| hybrid + re-rank | TODO | TODO |

## Failure analysis

List each wrong row with its cause:

| id | expected | got | cause (parsing / retrieval / version / model / threshold) | note |
|---|---|---|---|---|
| TODO | | | | |

## Limitations

* No OCR: scanned PDFs are rejected.
* Sections are found by heading patterns; a document without numbered or capitalised headings
  (e.g. Product Approval Policy) becomes one or a few large sections, so citations point to pages
  rather than clauses.
* A section that runs across a page break is cited as two passages, one per page.
* The evidence threshold (`MIN_EVIDENCE_SCORE`) is set by hand, not tuned on a held-out split.
* Version comparison inside a question is limited to the version in force; comparing two versions
  of the same policy is done in the Compare view.
* Gold locations are page-level; key-fact matching is a substring check, so a correct answer in
  different words can count as wrong (reviewed manually for the failure table).
* Hosted model (Groq free tier) is rate-limited (~8,000 tokens/min, about 2 questions a minute); the full run is
  slow, and a failed hosted call falls back to the local qwen3:8b, so record which model answered each row
  (audit log `model` column). The local model is private but weaker on long multi-part questions.
* Version and effective date are unknown for several real documents and are flagged, not guessed.
