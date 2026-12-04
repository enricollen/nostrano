"""Reranker speed at equal conditions: GPU throughput in bf16 and CPU latency in float32.

GPU: every model scores the same sample of (query, candidate) pairs, drawn once from the benchmark
candidates (scripts/reranker/candidates.py), with the same batch size and the same 512-token limit;
reports pairs per second and peak memory. CPU: milliseconds to rerank the 50 candidates of one
query, median over a few queries, with a fixed number of threads; only models up to --cpu-max-params
(the larger ones are impractical on CPU anyway). Results in results/reranker/velocita.json, one entry
per model and device, so the run can be resumed or extended.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import statistics
import time
from pathlib import Path

import torch

from evaluate_rerankers import CANDIDATES, MODELS, OUT as PER_QUERY, Scorer

OUT = Path("results/reranker/velocita.json")


def sample_queries(candidates: Path, n: int, seed: int = 0) -> list[tuple[str, list[str]]]:
    """n random (query, candidate texts) from every benchmark set, the same for every model."""
    pool = []
    for path in sorted(candidates.glob("*.json")):
        for s in json.loads(path.read_text()).values():
            pool += [(s["queries"][q], [s["docs"][d] for d in c]) for q, c in s["candidates"].items()]
    return random.Random(seed).sample(pool, n)


def gpu_speed(scorer: Scorer, queries: list, warmup: int = 3) -> dict:
    for q, docs in queries[:warmup]:
        scorer.score(q, docs)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start, pairs = time.perf_counter(), 0
    for q, docs in queries:
        scorer.score(q, docs)
        pairs += len(docs)
    torch.cuda.synchronize()
    return {"coppie_al_secondo": round(pairs / (time.perf_counter() - start), 1),
            "memoria_picco_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}


def cpu_latency(scorer: Scorer, queries: list, warmup: int = 1) -> dict:
    for q, docs in queries[:warmup]:
        scorer.score(q, docs)
    times = []
    for q, docs in queries:
        start = time.perf_counter()
        scorer.score(q, docs)
        times.append(time.perf_counter() - start)
    return {"ms_per_query_mediana": round(1000 * statistics.median(times)),
            "candidati_per_query": len(queries[0][1])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--only", nargs="*", help="model names (default: every model of the main comparison)")
    parser.add_argument("--queries", type=int, default=100, help="GPU: 100 queries x 50 candidates = 5,000 pairs")
    parser.add_argument("--cpu-queries", type=int, default=10)
    parser.add_argument("--batch", type=int, default=32, help="same batch size for every model")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--cpu-max-params", type=float, default=650e6)
    parser.add_argument("--candidates", type=Path, default=CANDIDATES)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    cpu = args.device == "cpu"
    queries = sample_queries(args.candidates, args.cpu_queries if cpu else args.queries)
    if cpu:
        torch.set_num_threads(args.threads)
    for spec in MODELS:
        if args.only and spec.name not in args.only or not args.only and (spec.large or spec.broken):
            continue
        if args.device in results.get(spec.name, {}):
            continue
        known = PER_QUERY / f"{spec.name}.json"
        if cpu and known.exists() and json.loads(known.read_text())["parametri"] > args.cpu_max_params:
            continue
        spec.batch, scorer = args.batch, None
        try:
            scorer = Scorer(spec, device=args.device, dtype=torch.float32 if cpu else torch.bfloat16)
            out = cpu_latency(scorer, queries) if cpu else gpu_speed(scorer, queries)
        except Exception as error:  # one broken model must not stop the others
            print("ERRORE", spec.name, repr(error)[:500], flush=True)
            continue
        finally:
            scorer = None
            gc.collect()
            torch.cuda.empty_cache()
        out |= {"precisione": "float32" if cpu else "bf16", "batch": args.batch}
        if cpu:
            out["thread"] = args.threads
        results.setdefault(spec.name, {})[args.device] = out
        print(spec.name, args.device, out, flush=True)
        args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
