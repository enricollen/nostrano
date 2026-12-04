"""Teacher selection benchmark, step 3: every candidate reranker on the sampled pairs.

Writes data/compare/rerank/<model>.jsonl (logits per query, in candidate order) and
<model>.timing.jsonl (pairs and seconds of each chunk, for the speed estimate).
Run with the Qwen server stopped. Resumable per chunk of queries; a model that
fails to load is logged and skipped.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from pathlib import Path

import torch

from nostrano.jsonl import append_jsonl, read_jsonl
from nostrano.mine.models import RERANKERS
from nostrano.mine.retrieval import Reranker
from nostrano.run import Run

OUT = Path("data/compare")
CHUNK = 20  # queries per predict call (~420 pairs)


def done_ids(path: Path) -> set[str]:
    return {r["query_id"] for r in read_jsonl(path)} if path.exists() else set()


def score_model(name: str, rows: list[dict], corpus: dict[str, str]) -> None:
    out = OUT / "rerank" / f"{name}.jsonl"
    timing = OUT / "rerank" / f"{name}.timing.jsonl"
    todo = [r for r in rows if r["query_id"] not in done_ids(out)]
    if not todo:
        logging.info("%s: già fatto", name)
        return
    start = time.perf_counter()
    reranker = Reranker(RERANKERS[name])
    logging.info("%s: caricato in %.0fs, %d query da fare", name, time.perf_counter() - start, len(todo))
    torch.cuda.reset_peak_memory_stats()
    for i in range(0, len(todo), CHUNK):
        chunk = todo[i:i + CHUNK]
        pairs = [(r["query"], corpus[pid]) for r in chunk for pid in r["candidates"]]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = reranker.logits_pairs(pairs)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        pos = 0
        for r in chunk:
            n = len(r["candidates"])
            append_jsonl(out, {"query_id": r["query_id"], "logits": [round(x, 4) for x in logits[pos:pos + n]]})
            pos += n
        append_jsonl(timing, {"pairs": len(pairs), "seconds": round(seconds, 3),
                              "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
        logging.info("%s: %d/%d query, %.0f coppie/s", name, i + len(chunk), len(todo), len(pairs) / seconds)
    del reranker
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("data/pilot"))
    parser.add_argument("--models", nargs="+", choices=list(RERANKERS), default=list(RERANKERS))
    parser.add_argument("--limit", type=int, help="only the first N queries (smoke test)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    corpus = {p["passage_id"]: p["text"] for p in read_jsonl(Run.load(args.run_dir).corpus)}
    rows = list(read_jsonl(OUT / "sample.jsonl"))[:args.limit]
    for name in args.models:
        try:
            score_model(name, rows, corpus)
        except Exception as error:  # noqa: BLE001 - one broken model must not stop the others
            logging.exception("%s: ERRORE, saltato", name)
            append_jsonl(OUT / "rerank" / "errori.jsonl", {"model": name, "error": repr(error)})
            gc.collect()
            torch.cuda.empty_cache()
    logging.info("FATTO")


if __name__ == "__main__":
    main()
