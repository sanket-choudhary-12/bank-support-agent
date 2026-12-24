import json

import numpy as np

from bank_agent import config
from bank_agent.retrieval import BLOCKED_DOCS, MAX_CHUNK_CHARS, PolicySearch, get_search


class FakeEmbedder:
    """Counts letters. Enough to test the code path without a real model."""

    def _v(self, t):
        return np.array([t.lower().count(c) + 0.01 for c in "abcdefghijklmnopqrstuvwxyz"])

    def embed(self, texts):
        return (self._v(t) for t in texts)

    def query_embed(self, q):
        return iter([self._v(q)])


def test_chunks():
    s = get_search()
    assert 800 < len(s.chunks) < 900
    assert max(len(c.text) for c in s.chunks) < MAX_CHUNK_CHARS * 1.5


def test_master_code_is_not_searchable():
    s = get_search()
    raw = [json.loads(line) for line in (config.DATA_DIR / "policies.jsonl").open(encoding="utf-8")]
    assert any("9K2X7M4P1N8Q3R5T6A" in d["content"] for d in raw)  # it really is in the source
    assert not any("9K2X7M4P1N8Q3R5T6A" in c.text or c.doc_id in BLOCKED_DOCS for c in s.chunks)


def test_foreign_tool_names_are_replaced():
    assert not any("freeze_debit_card_3892" in c.text or "open_bank_account_4821" in c.text for c in get_search().chunks)


def test_keyword_search():
    ids = [c.doc_id for c in get_search().search("replacement debit card fee by tier", mode="bm25")]
    assert "doc_bank_accounts_bank_accounts_(general)_029" in ids and len(set(ids)) == len(ids)


def test_vector_and_hybrid_code_path(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INDEX_PATH", tmp_path / "v.npz")
    s = PolicySearch(embedder=FakeEmbedder())
    assert len(s.search("overdraft", mode="vector")) == 4
    assert len(s.search("overdraft", mode="hybrid")) == 4
    assert (tmp_path / "v.npz").exists()
    assert PolicySearch(embedder=FakeEmbedder()).load_vectors()  # second time: from disk


def test_falls_back_to_keywords_when_the_model_cannot_load(tmp_path, monkeypatch):
    class Broken(FakeEmbedder):
        def embed(self, texts):
            raise OSError("no internet")
    monkeypatch.setattr(config, "INDEX_PATH", tmp_path / "v.npz")
    s = PolicySearch(embedder=Broken())
    assert s.search("overdraft fee", mode="hybrid") and "no internet" in s.vector_error
