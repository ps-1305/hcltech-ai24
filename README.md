# hcltech-ai24: Policy Q&A and Compliance Evidence Assistant

Answers questions about company policies with exact source references, compares
versions, and declines when the documents don't support an answer. It finds and
cites policy text; it does not make legal or compliance decisions.

Data: 11 real public ICICI Lombard policy PDFs in `dataset/` (sources in `dataset/README.md`).

## How it works

```
upload (admin) or registry.yaml -> PDF/DOCX/TXT -> sections -> chunks -> FAISS + BM25 index

question + logged-in role
  -> reference date (today, or a date / fiscal year in the question)
  -> filter: only documents the role may see, only the version in force on that date
  -> hybrid search (FAISS + BM25, RRF) -> re-rank (bge-reranker-v2-m3)
  -> weak evidence? decline and say what is missing
  -> one LLM call (local Ollama qwen3:8b) returning JSON with evidence IDs and exact quotes
  -> code checks: IDs, exact quotes, numbers, version flag, access
  -> pass: answer with citations + version flags | fail: retry (max 2), then decline
  -> audit log (question, retrieved IDs, answer, citations, raw model output, feedback)
```

Full design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (ingestion, chunking, retrieval, version handling,
security assumptions). Evaluation: [docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md).
Worked examples: [docs/WORKED_EXAMPLES.md](docs/WORKED_EXAMPLES.md).

## What the app does

| View | Who | What |
|---|---|---|
| Answer / Citations / Evaluation | everyone | ask a question; answer with numbered citations (document, version, section, page, exact quote), version flags, the date the answer is based on, and the checks it passed |
| Compare | everyone (own documents only) | **Compare on a topic**: differences between two documents or versions, each cited on both sides; **Section diff**: word-level diff of two versions |
| Upload | admin | upload a PDF/DOCX/TXT with title, version, effective date, status, visibility; indexed at once; approving a new version marks the old one superseded |
| Audit log | auditor, admin | every request with retrieved and cited passages, answer and feedback |

## Setup

```
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
ollama pull qwen3:8b
python -m policyqa.security.auth        # demo users: employee, hr, auditor, admin (password demo123)
python -m policyqa.ingest.build         # build the index into data/index/
streamlit run app.py
```

Tests (no models needed): `python -m pytest tests -q`
Evaluation: `python -m policyqa.evaluation.run --retrieval-only` (fast), then without the flag for the full run.

## Layout and owners

| Path | What | FR | Owner |
|---|---|---|---|
| `dataset/registry.yaml` | document metadata: version, status, visibility | FR-01 | B |
| `policyqa/ingest/` | load PDF/DOCX/TXT, split sections, chunk, build index, upload | FR-01, 02 | B |
| `policyqa/retrieval/` | hybrid search, re-rank, role/version filter | FR-02 | B |
| `policyqa/answer/` | pipeline, prompt, JSON schema, guardrails, versions, compare | FR-03 to 06 | A |
| `policyqa/security/` | users, password hashing, role access | FR-07 | Rudra |
| `policyqa/audit/` | audit log and feedback | FR-08 | Rudra |
| `policyqa/evaluation/` + `data/eval/` | question set, metrics, runner | FR-09 | Rudra |
| `app.py` | Streamlit UI (login, ask, evaluation, citations, compare, upload, audit log) | | D |
| `docs/` | architecture, evaluation report, worked examples | | |
| `backend.py` | adapter: the only module `app.py` calls; turns pipeline results into what the UI shows | | D |

## Roles

| Role | Sees | Extra |
|---|---|---|
| employee | public, internal | |
| hr | + hr | |
| auditor | + audit | reads the audit log |
| admin | + audit | reads the audit log, uploads documents |

A restricted topic gets the same reply as a topic no policy covers, so users can't tell a hidden policy exists.

## Settings

All in `policyqa/config.py`, each overridable with a `PQA_` environment variable or a `.env` file
(for example `PQA_EMBED_MODEL=BAAI/bge-small-en-v1.5` on a laptop without a GPU).

## Choosing the LLM

| Setting | Effect |
|---|---|
| no `GROQ_API_KEY` | local Ollama model answers (`PQA_LOCAL_MODEL`, default `qwen3:8b`) |
| `GROQ_API_KEY` set | Groq answers (`PQA_GROQ_MODEL`, default `openai/gpt-oss-120b`); if the call fails, the local model answers |
| `PQA_LLM_PROVIDER=local` | force the local model |

Copy `.env.example` to `.env` and put the key there. `.env` is git-ignored: never commit a key.
Only passages from the public policy documents and the question are sent to the hosted model.
