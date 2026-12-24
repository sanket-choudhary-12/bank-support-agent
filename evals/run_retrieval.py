"""Measures the document search. Free: no LLM is used.

    python -m evals.run_retrieval                 compare all search modes
    python -m evals.run_retrieval --mode hybrid --misses
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from bank_agent import config
from bank_agent.retrieval import PolicySearch

HERE = Path(__file__).parent


def evaluate(search: PolicySearch, cases: list[dict], mode: str, k: int = 4) -> tuple[dict, list]:
    search.search("warm up", mode=mode)  # do not count loading the model
    hits, ranks, ms, misses = [], [], [], []
    for case in cases:
        start = time.perf_counter()
        ids = [c.doc_id for c in search.search(case["question"], top_k=k, mode=mode)]
        ms.append((time.perf_counter() - start) * 1000)
        rank = next((i + 1 for i, d in enumerate(ids) if d in case["relevant"]), None)
        hits.append(rank is not None)
        ranks.append(1 / rank if rank else 0)
        if rank is None:
            misses.append((case["question"], ids))
    return {"mode": mode, f"hit@{k}": round(float(np.mean(hits)), 3), f"mrr@{k}": round(float(np.mean(ranks)), 3),
            "p50_ms": round(float(np.percentile(ms, 50)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1)}, misses


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["bm25", "vector", "hybrid", "rerank"])
    p.add_argument("--misses", action="store_true", help="show the questions that failed")
    a = p.parse_args()
    cases = json.loads((HERE / "retrieval_cases.json").read_text(encoding="utf-8"))
    search = PolicySearch()
    print(f"{len(cases)} questions, {len(search.chunks)} chunks, top 4 documents\n")
    results = []
    for mode in [a.mode] if a.mode else ["bm25", "vector", "hybrid", "rerank"]:
        if mode != "bm25" and not search.load_vectors():
            print(f"{mode}: skipped, the embedding model could not load ({search.vector_error})")
            continue
        try:
            r, misses = evaluate(search, cases, mode)
        except Exception as e:
            print(f"{mode}: skipped, {type(e).__name__}: {e}")
            continue
        results.append(r)
        print("  ".join(f"{k}={v}" for k, v in r.items()))
        if a.misses:
            for q, ids in misses:
                print(f"   MISS {q}\n        got {ids}")
    config.RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    (config.RUNTIME_DIR / "retrieval_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
