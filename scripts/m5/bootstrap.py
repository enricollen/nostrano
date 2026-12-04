"""M5: paired bootstrap of the fine-tuning gain on the external benchmarks (95% confidence intervals).

For each (base, fine-tuned) pair: per-query nDCG@10 (binary relevance, cosine, top 10) on
NanoBEIR-it, NanoMuPLeR-it, JuriFindIT and MLDR-it, then 10,000 paired bootstrap resamples of the
queries. NanoBEIR-it is resampled within each of its 13 sets and scored as the mean of the set
means, like its official score. Writes results/m5/bootstrap.json (gain, 95% CI, one-sided p).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

from nostrano.eval.benchmarks import BENCHMARKS, NANOBEIR_IT

NANO_SETS = ["NanoArguAna", "NanoClimateFEVER", "NanoDBPedia", "NanoFEVER", "NanoFiQA2018", "NanoHotpotQA",
             "NanoMSMARCO", "NanoNFCorpus", "NanoNQ", "NanoQuoraRetrieval", "NanoSCIDOCS", "NanoSciFact",
             "NanoTouche2020"]
M5 = Path("/mnt/e/it-ir-data/m5")
PAIRS = {"e5-small": ("intfloat/multilingual-e5-small", M5 / "e5-small-nostrano-stage2"),
         "granite-107m": ("ibm-granite/granite-embedding-107m-multilingual", M5 / "granite-107m-nostrano-stage2")}


def nanobeir() -> dict[str, tuple]:
    out = {}
    for name in NANO_SETS:
        corpus = load_dataset(NANOBEIR_IT, "corpus", split=name)
        queries = load_dataset(NANOBEIR_IT, "queries", split=name)
        qrels = load_dataset(NANOBEIR_IT, "qrels", split=name)
        relevant: dict[str, set[str]] = {}
        for row in qrels:
            relevant.setdefault(str(row["query-id"]), set()).add(str(row["corpus-id"]))
        out[name] = ({str(r["_id"]): r["text"] for r in queries if str(r["_id"]) in relevant},
                     {str(r["_id"]): r["text"] for r in corpus}, relevant)
    return out


def ndcg_per_query(model: SentenceTransformer, queries: dict, corpus: dict, relevant: dict, e5: bool) -> np.ndarray:
    qids, dids = list(queries), list(corpus)
    q = model.encode([queries[i] for i in qids], prompt="query: " if e5 else None, batch_size=64,
                     convert_to_tensor=True, normalize_embeddings=True)
    d = model.encode([corpus[i] for i in dids], prompt="passage: " if e5 else None, batch_size=64,
                     convert_to_tensor=True, normalize_embeddings=True)
    top = torch.topk(q @ d.T, k=10, dim=1).indices.cpu().numpy()
    scores = []
    for row, qid in zip(top, qids):
        rel = relevant[qid]
        dcg = sum(1 / math.log2(rank + 2) for rank, j in enumerate(row) if dids[j] in rel)
        idcg = sum(1 / math.log2(rank + 2) for rank in range(min(len(rel), 10)))
        scores.append(dcg / idcg)
    return np.array(scores)


def bootstrap(base: list[np.ndarray], tuned: list[np.ndarray], n: int, seed: int) -> dict:
    """Stratified paired bootstrap; each stratum is a list of queries, the score is the mean of stratum means."""
    rng = np.random.default_rng(seed)
    diffs = [t - b for b, t in zip(base, tuned)]
    observed = float(np.mean([d.mean() for d in diffs]))
    samples = np.mean([d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1) for d in diffs], axis=0)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"base": round(float(np.mean([b.mean() for b in base])), 4),
            "affinato": round(float(np.mean([t.mean() for t in tuned])), 4),
            "guadagno": round(observed, 4), "ic95": [round(float(lo), 4), round(float(hi), 4)],
            "p_unilaterale": round(float((samples <= 0).mean()), 4)}


def compare(args) -> None:
    """Per-query nDCG@10 of each model once, then the paired bootstrap of every requested pair."""
    data = {"NanoBEIR-it": nanobeir(), **{name: {name: load()} for name, load in BENCHMARKS.items()}}
    scores = {}
    for spec in args.models:
        name, _, path = spec.partition("=")
        model = SentenceTransformer(path, device="cuda")
        model.max_seq_length = 512
        scores[name] = {b: [ndcg_per_query(model, *sets[s], e5="e5" in path) for s in sets] for b, sets in data.items()}
        del model
        torch.cuda.empty_cache()
        print(name, {b: round(float(np.mean([x.mean() for x in v])), 4) for b, v in scores[name].items()}, flush=True)
    results = {}
    for pair in args.pairs:
        a, b = pair.split(":")
        results[f"{b} vs {a}"] = {bench: bootstrap(scores[a][bench], scores[b][bench], args.resamples, 42)
                                  for bench in data}
        for bench, r in results[f"{b} vs {a}"].items():
            print(b, "vs", a, bench, r, flush=True)
    args.out.write_text(json.dumps({"ricampionamenti": args.resamples, "metrica": "nDCG@10", **results},
                                   indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--limit", type=int, help="first N queries per benchmark (smoke test)")
    parser.add_argument("--models", nargs="*", help="name=path; with --pairs replaces the default pairs")
    parser.add_argument("--pairs", nargs="*", help="a:b = gain of model b over model a")
    parser.add_argument("--out", type=Path, default=Path("results/m5/bootstrap.json"))
    args = parser.parse_args()
    if args.models:
        compare(args)
        return
    data = {"NanoBEIR-it": nanobeir(), **{name: {name: load()} for name, load in BENCHMARKS.items()}}
    if args.limit:
        data = {b: {s: ({k: q[k] for k in list(q)[: args.limit]}, c, r) for s, (q, c, r) in sets.items()}
                for b, sets in data.items()}
    results = {}
    for pair, (base_path, tuned_path) in PAIRS.items():
        per_model = {}
        for label, path in (("base", base_path), ("affinato", str(tuned_path))):
            model = SentenceTransformer(path, device="cuda")
            model.max_seq_length = 512
            per_model[label] = {b: [ndcg_per_query(model, *sets[s], e5="e5" in pair) for s in sets]
                                for b, sets in data.items()}
            del model
            torch.cuda.empty_cache()
        results[pair] = {b: bootstrap(per_model["base"][b], per_model["affinato"][b], args.resamples, 42)
                         for b in data}
        for b, r in results[pair].items():
            print(pair, b, r, flush=True)
    out = Path("results/m5/bootstrap.json" if not args.limit else "/tmp/bootstrap_smoke.json")
    out.write_text(json.dumps({"ricampionamenti": args.resamples, "metrica": "nDCG@10", **results},
                              indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
