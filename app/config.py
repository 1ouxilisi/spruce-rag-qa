from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "data" / "corpus"
INDEX_DIR = ROOT / "storage"
EVAL_SET = ROOT / "eval" / "qa_set.jsonl"
RESULTS_DIR = ROOT / "results"

COLLECTION = os.getenv("QDRANT_COLLECTION", "spruce_docs")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-zh-v1.5")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
SIM_THRESHOLD = float(os.getenv("SIM_THRESHOLD", "0.45"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "400"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "30"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "1"))
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "2000"))
MAX_TOP_K = int(os.getenv("MAX_TOP_K", "10"))