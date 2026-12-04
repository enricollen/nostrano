"""Speed trial of a reranker before the cascade: batch size, length sorting, max_length.

Pairs: positive + top ``--depth`` candidates of the first ``--queries`` sampled queries.
For each configuration: pairs/s, peak VRAM and agreement of the logits with the baseline
(the comparison setting). Also the token length distribution of the pairs, to see what a
shorter max_length would truncate. Writes results/compare/velocita_<model>.json.
Run with the Qwen server stopped.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from nostrano.jsonl import read_jsonl
from nostrano.mine.models import RERANKERS
from nostrano.mine.retrieval import Reranker
from nostrano.run import Run

OUT = Path("data/compare")
RESULTS = Path("results/compare")
# (label, batch_size, sort_by_length, max_length)
CONFIGS = [
    ("base: batch 8, non ordinato, 1024", 8, False, 1024),
    ("ordinato, batch 8, 1024", 8, True, 1024),
    ("ordinato, batch 16, 1024", 16, True, 1024),
    ("ordinato, batch 32, 1024", 32, True, 1024),
    ("ordinato, batch 32, 768", 32, True, 768),
]


def timed_logits(reranker: Reranker, pairs: list[tuple[str, str]], sort: bool) -> tuple[list[float], float]:
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1])) if sort \
        else list(range(len(pairs)))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    scores = reranker.logits_pairs([pairs[i] for i in order])
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    logits = [0.0] * len(pairs)
    for i, s in zip(order, scores):
        logits[i] = s
    return logits, seconds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(RERANKERS), default="nemotron-3.5-rerank-8b-bf16")
    parser.add_argument("--run-dir", type=Path, default=Path("data/pilot"))
    parser.add_argument("--queries", type=int, default=50)
    parser.add_argument("--depth", type=int, default=15)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    corpus = {p["passage_id"]: p["text"] for p in read_jsonl(Run.load(args.run_dir).corpus)}
    rows = list(read_jsonl(OUT / "sample.jsonl"))[:args.queries]
    pairs = [(r["query"], corpus[pid]) for r in rows for pid in r["candidates"][:args.depth + 1]]
    spec = RERANKERS[args.model]
    reranker = Reranker(spec)
    tokenizer = reranker._model.tokenizer
    lengths = np.asarray([len(tokenizer(q, p)["input_ids"]) for q, p in pairs])
    result = {"model": spec.repo, "pairs": len(pairs),
              "token_pairs": {"p50": int(np.percentile(lengths, 50)), "p95": int(np.percentile(lengths, 95)),
                              "max": int(lengths.max()), "over_768": round(float((lengths > 768).mean()), 4)},
              "configs": []}
    logging.info("lunghezze (senza template): %s", result["token_pairs"])

    reranker.logits_pairs(pairs[:16])  # warm-up
    baseline = None
    for label, batch, sort, max_length in CONFIGS:
        reranker.spec = dataclasses.replace(spec, batch_size=batch)
        reranker._model.max_length = max_length
        torch.cuda.reset_peak_memory_stats()
        try:
            logits, seconds = timed_logits(reranker, pairs, sort)
        except torch.OutOfMemoryError:
            logging.warning("%s: memoria GPU esaurita", label)
            result["configs"].append({"config": label, "errore": "OOM"})
            gc.collect()
            torch.cuda.empty_cache()
            continue
        if baseline is None:
            baseline = np.asarray(logits)
        diff = np.abs(np.asarray(logits) - baseline)
        entry = {"config": label, "coppie_al_secondo": round(len(pairs) / seconds, 1),
                 "vram_picco_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                 "max_diff_logit": round(float(diff.max()), 4),
                 "corr_con_base": round(float(np.corrcoef(logits, baseline)[0, 1]), 5)}
        result["configs"].append(entry)
        logging.info("%s", entry)

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"velocita_{args.model}.json"
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
