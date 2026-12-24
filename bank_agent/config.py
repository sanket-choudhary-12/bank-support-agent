"""All settings in one place. Values come from the .env file."""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RUNTIME_DIR = Path(os.getenv("RUNTIME_DIR", ROOT / "runtime"))  # generated files, safe to delete
DB_PATH = RUNTIME_DIR / "bank.db"
CHECKPOINT_PATH = RUNTIME_DIR / "conversations.db"
INDEX_PATH = RUNTIME_DIR / "vectors.npz"

# The demo data ends in November 2025, so the bank lives on a fixed "today".
# A fixed date also makes every test repeatable.
BANK_TODAY = date.fromisoformat(os.getenv("BANK_TODAY", "2025-11-20"))

# --- LLM ---
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
DEFAULT_MODELS = {
    "gemini": "gemini-3.5-flash-lite",
    "groq": "openai/gpt-oss-120b",
    "ollama": "qwen3.5:4b",
}
LLM_MODEL = os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODELS.get(LLM_PROVIDER, "")
LLM_RPM = float(os.getenv("LLM_RPM", "10"))  # stay below the free limit per minute

# --- Retrieval ---
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
SEARCH_MODE = os.getenv("SEARCH_MODE", "hybrid")  # bm25 | vector | hybrid | rerank
SEARCH_TOP_K = int(os.getenv("SEARCH_TOP_K", "4"))

# --- Safety limits ---
MAX_LLM_CALLS_PER_TURN = 8     # stops endless loops
MAX_SAME_TOOL_CALL = 2         # the same call with the same input, per turn
MAX_VERIFY_ATTEMPTS = 3
SUPERVISOR_TRANSFER_LIMIT_CENTS = 200_000  # our own control: transfers from $2,000
SUPERVISOR_API_KEY = os.getenv("SUPERVISOR_API_KEY", "")
