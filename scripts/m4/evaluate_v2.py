"""M4: per-query nDCG@10 of ColBERT models on the external benchmarks + paired bootstrap of chosen pairs.

Same benchmarks, metric and bootstrap as scripts/m5/bootstrap.py (NanoBEIR-it stratified by set,
NanoMuPLeR-it, JuriFindIT, MLDR-it); scoring is exact MaxSim over the whole corpus (no index):
documents encoded once (padding removed by PyLate), sorted by length, scored in chunks on the GPU.
Run with the it-colbert venv, PYTHONPATH=~/PROJECTS/it-colbert/src:src.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from pylate import models

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "m5"))
from bootstrap import bootstrap, nanobeir  # noqa: E402

from nostrano.eval.benchmarks import BENCHMARKS  # noqa: E402


@torch.no_grad()
def top10(q_embs: list, d_embs: list) -> np.ndarray:
    """Indices of the 10 best documents per query, exact MaxSim."""
    q = torch.tensor(np.stack(q_embs), device="cuda", dtype=torch.float16)  # [nq, 32, dim]
    order = np.argsort([len(d) for d in d_embs])
    scores = torch.empty(len(q), len(d_embs), device="cuda")
    for start in range(0, len(order), 512):
        idx = order[start:start + 512]
        length = max(len(d_embs[i]) for i in idx)
        d = torch.zeros(len(idx), length, q.shape[-1], device="cuda", dtype=torch.float16)
        mask = torch.zeros(len(idx), length, dtype=torch.bool, device="cuda")
        for row, i in enumerate(idx):
            d[row, :len(d_embs[i])] = torch.as_tensor(d_embs[i], dtype=torch.float16)
            mask[row, :len(d_embs[i])] = True
        for qs in range(0, len(q), 16):
            sim = torch.einsum("qik,njk->qnij", q[qs:qs + 16], d)  # [16, n, 32, L]
            sim = sim.masked_fill(~mask[None, :, None, :], -1e4)
            scores[qs:qs + 16, torch.as_tensor(idx, device="cuda")] = sim.max(-1).values.float().sum(-1)
    return torch.topk(scores, k=min(10, scores.shape[1]), dim=1).indices.cpu().numpy()


def ndcg_per_query(model, queries: dict, corpus: dict, relevant: dict) -> np.ndarray:
    qids, dids = list(queries), list(corpus)
    q = model.encode([queries[i] for i in qids], is_query=True, batch_size=64, show_progress_bar=False)
    d = model.encode([corpus[i] for i in dids], is_query=False, batch_size=32, show_progress_bar=False)
    out = []
    for row, qid in zip(top10(q, d), qids):
        rel = relevant[qid]
        dcg = sum(1 / math.log2(r + 2) for r, j in enumerate(row) if dids[j] in rel)
        out.append(dcg / sum(1 / math.log2(r + 2) for r in range(min(len(rel), 10))))
    return np.array(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True, help="name=path")
    parser.add_argument("--pairs", nargs="*", default=[], help="a:b = gain of model b over model a")
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--limit", type=int, help="first N queries and 2,000 documents per set (smoke test)")
    parser.add_argument("--out", type=Path, default=Path("results/m4/confronto_v2.json"))
    args = parser.parse_args()
    data = {"NanoBEIR-it": nanobeir(), **{name: {name: load()} for name, load in BENCHMARKS.items()}}
    if args.limit:
        data = {b: {s: ({k: q[k] for k in list(q)[: args.limit]}, dict(list(c.items())[:2000]), r)
                    for s, (q, c, r) in sets.items()} for b, sets in data.items()}
    scores, means = {}, {}
    for spec in args.models:
        name, _, path = spec.partition("=")
        model = models.ColBERT(model_name_or_path=path, device="cuda")
        scores[name] = {b: [ndcg_per_query(model, *sets[s]) for s in sets] for b, sets in data.items()}
        means[name] = {b: round(float(np.mean([x.mean() for x in v])), 4) for b, v in scores[name].items()}
        print(name, means[name], flush=True)
        del model
        torch.cuda.empty_cache()
    results = {}
    for pair in args.pairs:
        a, b = pair.split(":")
        results[f"{b} vs {a}"] = {bench: bootstrap(scores[a][bench], scores[b][bench], args.resamples, 42)
                                  for bench in data}
        for bench, r in results[f"{b} vs {a}"].items():
            print(b, "vs", a, bench, r, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"ricampionamenti": args.resamples, "metrica": "nDCG@10", "medie": means,
                                    **results}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
