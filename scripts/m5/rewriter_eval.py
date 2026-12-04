"""Evaluate conversational rewriters by retrieval (judged on retrieval, not on text).

For every dependent turn of C (dev and test) the gold passage is searched with the pipeline's
hybrid retriever (BM25 + Qwen3-Embedding-8B, RRF) using: the raw question, the previous questions
plus the question, the reference rewrite of C (written knowing the passage: an upper bound), and
each rewriter in <rewrites>/*.jsonl. Metrics: Recall@10, Recall@100, MRR@10, median seconds per
rewrite, and "parole nuove" (stems in the rewrite found neither in the conversation nor in the
question: a proxy of invented content). Paired bootstrap (10,000) of MRR@10 against the raw
question and between each fine-tuned rewriter and its zero-shot base. "cronologia + X" = the previous
questions followed by the rewrite X. Writes results/m5/rewriter.json.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics as st
from pathlib import Path

import numpy as np
import Stemmer

from nostrano.mine.retrieval import HybridRetriever
from nostrano.train.rewriter import examples, read_jsonl

STOP = set("il lo la i gli le un uno una di a da in con su per tra fra e o ma che non è sono del della dei degli "
           "delle al alla ai agli alle dal dalla nel nella nei nelle sul sulla come cosa quale quali quanto quando "
           "dove chi perché più anche se si ci ne questo questa quello quella essere ha hanno era viene vengono "
           "stato stata deve devono può possono".split())
STEM = Stemmer.Stemmer("italian")


def stems(text: str) -> set[str]:
    return {STEM.stemWord(w) for w in re.findall(r"\w+", text.lower()) if len(w) > 2 and w not in STOP}


def metrics(ranked: list[list[str]], gold: list[str]) -> dict[str, np.ndarray]:
    rank = np.array([r.index(g) + 1 if g in r else 10**6 for r, g in zip(ranked, gold)])
    return {"recall@10": (rank <= 10).astype(float), "recall@100": (rank <= 100).astype(float),
            "mrr@10": np.where(rank <= 10, 1.0 / rank, 0.0)}


def bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 42) -> dict:
    d = b - a
    s = d[np.random.default_rng(seed).integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    lo, hi = np.percentile(s, [2.5, 97.5])
    return {"guadagno": round(float(d.mean()), 4), "ic95": [round(float(lo), 4), round(float(hi), 4)],
            "p_unilaterale": round(float((s <= 0).mean()), 4)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("data/v0"))
    parser.add_argument("--rewrites", type=Path, default=Path("/mnt/e/it-ir-data/m5/rewriter/rewrites"))
    parser.add_argument("--index-dir", type=Path, default=Path("data/index"))
    args = parser.parse_args()
    corpus = {p["passage_id"]: p["text"] for p in read_jsonl(args.run_dir.parent / "corpus/corpus.jsonl")}
    retriever = HybridRetriever(list(corpus), list(corpus.values()), args.index_dir)
    results, per_query = {}, {}
    for split in ("dev", "test"):
        rows = examples(args.run_dir / "final" / split / "C.jsonl")
        context = {r["id"]: stems(" ".join(m["content"] for m in r["messages"][1:])) for r in rows}
        variants = {"domanda": {r["id"]: r["user"] for r in rows},
                    "cronologia + domanda": {r["id"]: " ".join(r["history"] + [r["user"]]) for r in rows},
                    "riferimento di C (oracolo)": {r["id"]: r["rewrite"] for r in rows}}
        seconds = {}
        for path in sorted(args.rewrites.glob("*.jsonl")):
            got = {x["id"]: x for x in read_jsonl(path) if x["split"] == split}
            if all(r["id"] in got for r in rows):
                variants[path.stem] = {i: got[i]["rewrite"] or "?" for i in got}
                seconds[path.stem] = st.median(x["secondi"] for x in got.values())
        for name in [n for n in variants if n.endswith(("-lora", "27b-zeroshot"))]:
            variants[f"cronologia + {name}"] = {r["id"]: " ".join(r["history"] + [variants[name][r["id"]]])
                                                for r in rows}
        gold = [r["gold"] for r in rows]
        results[split] = {"turni": len(rows)}
        for name, queries in variants.items():
            texts = [queries[r["id"]] for r in rows]
            m = metrics(retriever.search(texts, k=100), gold)
            per_query[split, name] = m
            new = [len(stems(t) - context[r["id"]]) for t, r in zip(texts, rows)]
            results[split][name] = {**{k: round(float(v.mean()), 4) for k, v in m.items()},
                                    "parole_nuove_mediana": st.median(new),
                                    **({"secondi_mediana": seconds[name]} if name in seconds else {})}
            print(split, name, results[split][name], flush=True)
        base = per_query[split, "domanda"]["mrr@10"]
        results[split]["bootstrap_mrr@10"] = {
            f"{name} vs domanda": bootstrap(base, per_query[split, name]["mrr@10"])
            for name in variants if name != "domanda"}
        for name in variants:
            zs = name.replace("-lora", "-zeroshot")
            if name.endswith("-lora") and (split, zs) in per_query:
                results[split]["bootstrap_mrr@10"][f"{name} vs {zs}"] = bootstrap(
                    per_query[split, zs]["mrr@10"], per_query[split, name]["mrr@10"])
    out = Path("results/m5/rewriter.json")
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
