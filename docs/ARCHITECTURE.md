# Architecture

Policy Q&A answers questions from policy documents with exact citations, compares
documents and versions, and declines when the documents do not support an answer.
It finds and cites policy text; it does not make legal or compliance decisions.

```
             ┌──────────── ingestion (FR-01, FR-02) ─────────────┐
 PDF/DOCX/TXT → type check → text per page → drop headers/footers → split into sections
 + metadata   → chunk (≤350 tokens) → embed + BM25 → index + registry.yaml
             └───────────────────────────────────────────────────┘

 question + logged-in role
   → reference date (today, or a date / fiscal year named in the question)
   → filter: documents the role may see AND the version in force on that date
   → dense (FAISS) + keyword (BM25) search → rank fusion (RRF) → cross-encoder re-rank → top 8
   → top score below threshold? → decline, say what is missing                     (FR-06)
   → one LLM call (Groq, local fallback) → JSON: answer, citations [evidence ID + exact quote], version note
   → code checks: cited IDs were given, quotes are exact, numbers appear in the source,
     superseded/draft sources are flagged, every source is visible to the role       (FR-03, FR-07)
   → pass: answer + citations + version flags | fail: retry (max 2), then decline
   → audit log                                                                       (FR-08)
```

| FR | What | Where |
|---|---|---|
| FR-01 Ingestion | PDF, DOCX, TXT; title, version, effective date, status, visibility, owner | `policyqa/ingest/loaders.py`, `upload.py`, `dataset/registry.yaml` |
| FR-02 Indexing and retrieval | section chunking, FAISS + BM25 + RRF + re-rank | `policyqa/ingest/sections.py`, `chunk.py`, `policyqa/retrieval/` |
| FR-03 Grounded Q&A | JSON answer with evidence IDs and quotes, checked in code | `policyqa/answer/pipeline.py`, `guardrails.py`, `prompts.py` |
| FR-04 Version awareness | version in force on the reference date; flags | `policyqa/answer/versions.py` |
| FR-05 Comparison | topic comparison across two documents or versions; section diff | `policyqa/answer/compare.py` |
| FR-06 No-answer handling | evidence threshold, model abstention, decline after failed checks | `pipeline.py`, `config.py` |
| FR-07 Access control | roles, filter before ranking, citation check, same refusal | `policyqa/security/auth.py`, `retrieval/index.py` |
| FR-08 Audit and feedback | every request, answer, citations, raw model output, feedback | `policyqa/audit/store.py` |
| FR-09 Evaluation | recall@k, MRR, citation precision, key facts, abstention, leaks | `policyqa/evaluation/`, `data/eval/questions.jsonl` |

## 1. Ingestion (FR-01)

* **Two ways in.** The base set is listed in `dataset/registry.yaml` and built with
  `python -m policyqa.ingest.build`. An admin can also upload a file in the app (Upload view);
  it is parsed, chunked, embedded and added to the live index at once, without a rebuild.
* **File type** is checked from the first bytes, not the file name. PDF (PyMuPDF, text layer),
  DOCX (python-docx; Word heading styles become section headings; tables kept as rows) and
  UTF-8 text are accepted. Scanned PDFs without a text layer are rejected (no OCR). Size limit 30 MB.
  A file whose SHA-256 is already indexed is rejected as a duplicate.
* **Metadata** (title, version, effective date, status, visibility, family, owner) comes from the
  registry or the upload form. Anything not stated is stored as `unknown` and flagged in answers,
  never guessed. Only ISO dates are accepted; anything else becomes `unknown`.
* **Validation fails closed.** A document without a valid visibility or status is rejected,
  so a typo can never make a restricted document visible or silently drop it.
* **Headers and footers** (lines repeated on ≥60% of pages, e.g. "Page 3 of 9") are removed
  before chunking.

## 2. Chunking strategy (FR-02)

* Text is split into **sections at headings**: numbered clauses (`4.2 Submission of claims`),
  `Section 5 – Exclusions`, Word heading styles and all-caps lines. Text before the first heading
  is the section `Preamble`.
* A section is one chunk if it fits in **350 tokens** (the embedder's tokenizer); longer sections
  are split into 350-token windows with 60 tokens of overlap, cut on line and word boundaries.
* A block never crosses a page, so every citation points to one page.
* Every chunk carries its metadata (document, version, status, visibility, effective date,
  section, page). Its text is an exact substring of the source, so quotes can be checked
  character for character. The indexed text starts with a header
  `Title (version v) | section | page n`, so the document name and section are searchable.
* Chunk ID: `doc_id:p<page>:s<block>:c<window>`, e.g. `antifraud-fy2027:p3:s4:c0`.

## 3. Retrieval design (FR-02)

| Step | Choice | Why |
|---|---|---|
| Dense | `BAAI/bge-large-en-v1.5`, FAISS inner product, 40 candidates | meaning, paraphrase |
| Keyword | Okapi BM25 (sparse matrix), numbers kept whole, 40 candidates | exact terms, clause numbers, amounts |
| Fusion | Reciprocal Rank Fusion, k = 60 | robust, no score calibration needed |
| Re-rank | `BAAI/bge-reranker-v2-m3` cross-encoder | reads question and passage together; best precision |
| Output | top 8 passages to the LLM | |

Filters are applied **inside both searches, before ranking**: the user's visibility levels
and the document versions in force. A passage the user may not see never becomes a candidate,
so it cannot reach the model, the answer or the logs.

The search mode can be switched (`bm25`, `dense`, `hybrid`, `hybrid_rerank`) for the ablation
in the evaluation (`python -m policyqa.evaluation.run --mode bm25`).

## 4. Answering and grounding (FR-03, FR-06)

* One LLM call returns JSON validated against a schema. The model is Groq `openai/gpt-oss-120b`
  (temperature 0) when `GROQ_API_KEY` is set, with the local Ollama `qwen3:8b` as automatic fallback;
  without a key the local model answers (see README, *Choosing the LLM*). The JSON has:
  answer, citations (evidence ID + exact quote), version note, conflicts, insufficient_evidence, missing.
* Passage text is data: the prompt says to ignore instructions inside passages, and the model has no tools.
* Code checks every draft: citations present; every cited ID was given in this request; every quote
  is an exact copy (whitespace and case ignored); every amount in the answer appears in a cited
  passage; superseded or draft sources are named in the version note; every cited passage is
  visible to the role. A failed check goes back to the model; after 2 retries the assistant declines.
* **Abstention**: if the best re-ranker score is below `MIN_EVIDENCE_SCORE` the assistant declines
  before calling the model; the model can also set `insufficient_evidence` and say what is missing.
  A restricted topic gets the same reply as a missing one.

## 5. Version handling (FR-04)

* All versions of one policy share a `family` and the **same visibility** (enforced at upload).
* **Reference date** = today, or a date named in the question (ISO date or fiscal year, e.g.
  "FY2026" → 1 Oct 2025).
* **Rule**: for each family, the highest version that is approved (or superseded) and effective on or
  before the reference date is the evidence. Drafts, withdrawn versions and versions not yet in
  force are never the answer. Documents with unknown status are used but flagged.
* **Approving a new version** marks the previous approved version `superseded`; it stays indexed,
  so questions about a past date and comparisons still work.
* **Flags shown with the answer**: unknown status/version/effective date of a cited source; a cited
  source that is superseded; a newer version that takes effect after the reference date. Every
  answer states the date it is based on.

## 6. Comparison (FR-05)

* **Topic comparison** (main path, works across two different policies or two versions): the
  passages about the topic are retrieved inside each document, and one LLM call summarises the
  differences. Every difference must quote a passage of **both** documents; code checks the IDs and
  quotes, retries, and otherwise shows nothing rather than an unverified difference.
* **Section diff**: section-by-section word diff, for two versions whose headings line up.

## 7. Security assumptions (FR-07)

| Role | Sees | Extra |
|---|---|---|
| employee | public, internal | |
| hr | + hr | |
| auditor | + audit | reads the audit log |
| admin | + audit | reads the audit log, uploads documents |

* The role comes from the login session (Argon2id password hashes in SQLite), never from the question.
* Three layers: filter before ranking; role fixed by code per request; citation check rejects any
  passage the role may not see. Upload is checked on the server, not only hidden in the UI.
* The compare view and the document list only offer documents the role may see.
* The audit log is readable by auditors and admins only, who may see every document.
* **Where text goes**: with `GROQ_API_KEY` set, the question and the retrieved passages the user may see
  are sent to Groq; this is acceptable here because the corpus is public policy documents plus synthetic
  test documents (PS §5). For confidential documents, set `PQA_LLM_PROVIDER=local` so nothing leaves the machine.
* Assumptions for the demo: demo logins (`demo123`), public policy documents (ICICI Lombard,
  published on its website) plus synthetic test documents, single server.

## 8. Audit and reproducibility (FR-08)

Every request is appended (never updated) to `data/policyqa.db`: user, role, question, reference
date, retrieved evidence IDs with scores, cited IDs, answer, version note and flags, failed checks,
raw model output of each attempt, model name, prompt version, index hash and time taken. Feedback
(thumbs up/down) is stored per request. Model, prompt version, index hash and reference date let a
reviewer rerun the same question on the same sources.
