"""Teacher selection benchmark, step 4: candidate embedders on the pilot corpus.

For every generated pilot A/B query (kept or not: the kept ones passed the
retrievability filters of the bge-m3 hybrid search, which would favour bge-m3): rank of the positive with the dense model alone and
fused with BM25 (as in mining). Writes data/compare/embed/<model>.json with recall@20,
recall@100, MRR@10 and the corpus encoding time. Run with the Qwen server stopped.
Corpus vectors are cached in data/index (resumable per model).
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from nostrano.generate.outputs import iter_queries
from nostrano.generate.queue import WorkQueue
from nostrano.jsonl import read_jsonl
from nostrano.mine.models import EMBEDDERS
from nostrano.mine.retrieval import HybridRetriever, rrf
from nostrano.run import Run

OUT = Path("data/compare")
DEPTH = 200


def metrics(ranks: list[int | None]) -> dict[str, float]:
    """``ranks``: 1-based rank of the positive, None if not in the top ``DEPTH``."""
    n = len(ranks)
    return {"recall@20": round(sum(r is not None and r <= 20 for r in ranks) / n, 4),
            "recall@100": round(sum(r is not None and r <= 100 for r in ranks) / n, 4),
            "mrr@10": round(sum(1 / r for r in ranks if r is not None and r <= 10) / n, 4)}


def rank_of(ranking, target: int) -> int | None:
    hits = np.flatnonzero(np.asarray(ranking) == target)
    return int(hits[0]) + 1 if hits.size else None


def evaluate(name: str, ids: list[str], texts: list[str], queries: list[dict], index_dir: Path) -> dict:
    t0 = time.perf_counter()
    retriever = HybridRetriever(ids, texts, index_dir, EMBEDDERS[name])
    load_and_encode = time.perf_counter() - t0
    position = {pid: i for i, pid in enumerate(ids)}
    dense_ranks, hybrid_ranks = [], []
    t0 = time.perf_counter()
    for start in range(0, len(queries), 256):
        batch = queries[start:start + 256]
        bm25_idx, dense_idx = retriever.rankings([q["query"] for q in batch], DEPTH)
        for q, lexical, dense in zip(batch, bm25_idx, dense_idx):
            target = position[q["positive"]]
            dense_ranks.append(rank_of(dense, target))
            hybrid_ranks.append(rank_of(rrf(lexical, dense, DEPTH), target))
    result = {"model": EMBEDDERS[name].repo, "revision": EMBEDDERS[name].revision, "queries": len(queries),
              "dense": metrics(dense_ranks), "hybrid": metrics(hybrid_ranks),
              "seconds": {"load_and_corpus": round(load_and_encode, 1),
                          "queries": round(time.perf_counter() - t0, 1)},
              "corpus_passages": len(ids)}
    del retriever
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("data/pilot"))
    parser.add_argument("--index-dir", type=Path, default=Path("data/index"))
    parser.add_argument("--models", nargs="+", choices=list(EMBEDDERS), default=list(EMBEDDERS))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    run = Run.load(args.run_dir)
    corpus = list(read_jsonl(run.corpus))
    ids, texts = [p["passage_id"] for p in corpus], [p["text"] for p in corpus]
    queries = list(iter_queries(WorkQueue(run.gen_queue("questions")).results()))
    (OUT / "embed").mkdir(parents=True, exist_ok=True)
    for name in args.models:
        out = OUT / "embed" / f"{name}.json"
        if out.exists():
            logging.info("%s: già fatto", name)
            continue
        try:
            result = evaluate(name, ids, texts, queries, args.index_dir)
        except Exception:  # noqa: BLE001 - one broken model must not stop the others
            logging.exception("%s: ERRORE, saltato", name)
            continue
        out.write_text(json.dumps(result, indent=1))
        logging.info("%s: %s", name, result)
    logging.info("FATTO")


if __name__ == "__main__":
    main()
