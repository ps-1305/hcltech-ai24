"""Settings. Every value can be overridden with an environment variable
(or a .env file in the project root, never committed)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

DATASET_DIR = Path(os.getenv("PQA_DATASET_DIR", ROOT / "dataset"))
REGISTRY = Path(os.getenv("PQA_REGISTRY", DATASET_DIR / "registry.yaml"))
INDEX_DIR = Path(os.getenv("PQA_INDEX_DIR", ROOT / "data" / "index"))
DB_PATH = Path(os.getenv("PQA_DB", ROOT / "data" / "policyqa.db"))
EVAL_DIR = ROOT / "data" / "eval"

# Retrieval. On a laptop without a GPU use PQA_EMBED_MODEL=BAAI/bge-small-en-v1.5
EMBED_MODEL = os.getenv("PQA_EMBED_MODEL", "BAAI/bge-large-en-v1.5")
EMBED_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANK_MODEL = os.getenv("PQA_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
RETRIEVAL_MODE = os.getenv("PQA_RETRIEVAL_MODE", "hybrid_rerank")   # bm25 | dense | hybrid | hybrid_rerank | dense_rerank
RETRIEVAL_CANDIDATES = int(os.getenv("PQA_CANDIDATES", 40))
TOP_K = int(os.getenv("PQA_TOP_K", 8))

# Chunking: one section per chunk, long sections split into token windows
CHUNK_TOKENS = int(os.getenv("PQA_CHUNK_TOKENS", 350))
CHUNK_OVERLAP = int(os.getenv("PQA_CHUNK_OVERLAP", 60))

# Answering. MIN_EVIDENCE_SCORE is the re-ranker logit below which the assistant
# declines before calling the LLM (early decline). Tune it on the dev questions.
MIN_EVIDENCE_SCORE = float(os.getenv("PQA_MIN_EVIDENCE_SCORE", -2.0))
MAX_RETRIES = int(os.getenv("PQA_MAX_RETRIES", 2))

# Which LLM answers: "auto" = the hosted model if GROQ_API_KEY is set (local Ollama as fallback), else local only.
LLM_PROVIDER = os.getenv("PQA_LLM_PROVIDER", "auto")        # auto | groq | local
ANSWER_MAX_TOKENS = int(os.getenv("PQA_ANSWER_MAX_TOKENS", 1200))   # an answer needs < 400; the cap stops rambling

# Hosted LLM (Groq, OpenAI-compatible API). The key lives in .env, never in git.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("PQA_GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")

# Local LLM (Ollama). 8192 tokens fit our prompts (~4K) and let the 8B model sit fully on an 8 GB GPU.
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
LOCAL_MODEL = os.getenv("PQA_LOCAL_MODEL", "qwen3:8b")
LOCAL_CONTEXT = int(os.getenv("PQA_LOCAL_CONTEXT", 8192))
