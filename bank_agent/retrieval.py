"""Search over the bank's policy documents.

bm25    keyword search: good for exact words like "EXPEDITED"
vector  meaning search: good when the customer uses other words than the document
hybrid  both lists joined with Reciprocal Rank Fusion (RRF)
rerank  hybrid, then a small model re-orders the best 20 (slower)
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from . import config

log = logging.getLogger(__name__)
MAX_CHUNK_CHARS = 1800
# This document holds a master code that skips identity checks. What the LLM never sees,
# it can never leak, so we leave it out here instead of asking the LLM to keep a secret.
BLOCKED_DOCS = {"doc_customer_support_special_support_codes_001"}
STOPWORDS = set("a an and are as at be but by can do does for from how i if in is it me my of on or our so that the "
                "their there they this to was we what when which will with you your have has had would could should am".split())

# The documents mention tools of the original benchmark. We show our own names instead.
TOOL_NAMES = {
    "freeze_debit_card_3892": "freeze_debit_card", "unfreeze_debit_card_3893": "unfreeze_debit_card",
    "close_debit_card_4721": "close_debit_card", "order_debit_card_5739": "order_replacement_card",
    "transfer_funds_between_bank_accounts_7291": "transfer_between_accounts",
    "file_debit_card_transaction_dispute_6281": "file_dispute",
    "apply_checking_account_credit_5829": "request_fee_refund",
    "get_bank_account_transactions_9173": "get_transactions",
}


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    title: str
    text: str


def clean(text: str) -> str:
    for old, new in TOOL_NAMES.items():
        text = text.replace(old, new)
    return re.sub(r"\b[a-z]+(?:_[a-z]+)+_\d{4}\b", "[tool not available here]", text)


def split_document(doc: dict) -> list[Chunk]:
    """Keep short documents whole. Split long ones at headings, then at paragraphs."""
    text = clean(doc["content"]).strip()
    if len(text) <= MAX_CHUNK_CHARS:
        return [Chunk(doc["id"], doc["title"], text)]
    pieces: list[str] = []
    for section in re.split(r"\n(?=#{1,4} )", text):
        if len(section) <= MAX_CHUNK_CHARS:
            pieces.append(section)
        else:
            pieces.extend(re.split(r"\n\s*\n", section))
    chunks, current = [], ""
    for piece in pieces:
        if current and len(current) + len(piece) > MAX_CHUNK_CHARS:
            chunks.append(current)
            current = ""
        current = f"{current}\n\n{piece}".strip()
    chunks.append(current)
    return [Chunk(doc["id"], doc["title"], c) for c in chunks if c]


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words if w not in STOPWORDS]


class PolicySearch:
    def __init__(self, embedder=None):
        docs = [json.loads(line) for line in (config.DATA_DIR / "policies.jsonl").open(encoding="utf-8")]
        self.chunks = [c for d in docs if d["id"] not in BLOCKED_DOCS for c in split_document(d)]
        # The title is part of what we search: it often holds the product name.
        self.texts = [f"{c.title}\n{c.text}" for c in self.chunks]
        self.bm25 = BM25Okapi([tokenize(t) for t in self.texts])
        self._embedder, self._reranker, self._vectors = embedder, None, None
        self._lock = threading.Lock()
        self.vector_error: str | None = None

    # --- keyword ---
    def _rank_bm25(self, query: str, n: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(-scores)[:n] if scores[i] > 0]

    # --- meaning ---
    def load_vectors(self) -> bool:
        """Create the vectors once and store them. Returns False if the model cannot load."""
        with self._lock:
            if self._vectors is not None:
                return True
            if self.vector_error:
                return False
            try:
                if self._embedder is None:
                    from fastembed import TextEmbedding
                    self._embedder = TextEmbedding(config.EMBEDDING_MODEL)
                key = hashlib.sha256((config.EMBEDDING_MODEL + "".join(self.texts)).encode()).hexdigest()
                if config.INDEX_PATH.exists():
                    saved = np.load(config.INDEX_PATH)
                    if str(saved["key"]) == key:
                        self._vectors = saved["vectors"]
                        return True
                vectors = np.array(list(self._embedder.embed(self.texts)), dtype=np.float32)
                vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
                config.INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
                np.savez(config.INDEX_PATH, key=key, vectors=vectors)
                self._vectors = vectors
                return True
            except Exception as e:  # no internet on first run: keyword search still works
                self.vector_error = f"{type(e).__name__}: {e}"
                log.warning("Vector search is off, using keyword search only. %s", self.vector_error)
                return False

    def _rank_vector(self, query: str, n: int) -> list[int]:
        q = np.array(next(iter(self._embedder.query_embed(query))), dtype=np.float32)
        # ~900 vectors: comparing with all of them takes under a millisecond, so no vector database.
        return [int(i) for i in np.argsort(-(self._vectors @ (q / np.linalg.norm(q))))[:n]]

    @staticmethod
    def _fuse(*rankings: list[int], k: int = 60) -> list[int]:
        scores: dict[int, float] = {}
        for ranking in rankings:
            for position, i in enumerate(ranking):
                scores[i] = scores.get(i, 0) + 1 / (k + position + 1)
        return sorted(scores, key=scores.get, reverse=True)

    def _rerank(self, query: str, candidates: list[int]) -> list[int]:
        if self._reranker is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            self._reranker = TextCrossEncoder(config.RERANK_MODEL)
        scores = list(self._reranker.rerank(query, [self.texts[i] for i in candidates]))
        return [i for _, i in sorted(zip(scores, candidates), key=lambda p: -p[0])]

    def search(self, query: str, top_k: int = config.SEARCH_TOP_K, mode: str = config.SEARCH_MODE) -> list[Chunk]:
        if mode not in ("bm25", "vector", "hybrid", "rerank"):
            raise ValueError(f"Unknown SEARCH_MODE {mode!r}")
        if mode != "bm25" and not self.load_vectors():
            mode = "bm25"
        if mode == "bm25":
            ranking = self._rank_bm25(query, 50)
        elif mode == "vector":
            ranking = self._rank_vector(query, 50)
        else:
            ranking = self._fuse(self._rank_bm25(query, 50), self._rank_vector(query, 50))
            if mode == "rerank":
                ranking = self._rerank(query, ranking[:20])
        found, seen = [], set()
        for i in ranking:  # one chunk per document, for more variety
            if self.chunks[i].doc_id not in seen:
                seen.add(self.chunks[i].doc_id)
                found.append(self.chunks[i])
            if len(found) == top_k:
                break
        return found


_shared: PolicySearch | None = None
_shared_lock = threading.Lock()


def get_search() -> PolicySearch:
    """One shared search object, because loading it takes a few seconds."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = PolicySearch()
        return _shared
