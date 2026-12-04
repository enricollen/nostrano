"""Reranker benchmark, step 1: the same first-stage candidates for every reranker.

First stage, independent of every model under test: BM25 (bm25s, Italian stemming and stop words)
and BAAI/bge-m3 (dense, 512 tokens; --encoder jina-v5-small for the robustness check), top 100 each, fused with RRF; the reranker reorders the top
DEPTH = 50. Our mining used Qwen3-Embedding-8B instead, so the test candidates are not the lists our
reranker was trained on.

Benchmarks: our test A (300 random queries, seed 42) and test B (all 364) on our corpus; the 13
NanoBEIR-it sets; NanoMuPLeR-it; JuriFindIT (validation); MLDR-it (test). Writes, per benchmark,
<out>/<bench>.json = {set: {queries, relevant, candidates, docs, primo_stadio}}.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import bm25s
import numpy as np
import Stemmer
import torch
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "m5"))
from bootstrap import nanobeir  # noqa: E402

from nostrano.eval.benchmarks import BENCHMARKS  # noqa: E402
from nostrano.mine.retrieval import rrf  # noqa: E402
from nostrano.train.small_embedding import read_jsonl  # noqa: E402

DEPTH = 50
FIRST = 100
ENCODERS = {  # name -> (repo, encode kwargs for queries, for documents)
    "bge-m3": ("BAAI/bge-m3", {}, {}),
    "jina-v5-small": ("jinaai/jina-embeddings-v5-text-small", {"task": "retrieval", "prompt_name": "query"},
                      {"task": "retrieval", "prompt_name": "document"}),
}


def ours(run_dir: Path, ds: str, n: int | None) -> tuple:
    records = list(read_jsonl(run_dir / "final/test" / f"{ds}.jsonl"))
    if n:
        records = random.Random(42).sample(records, n)
    corpus = {p["passage_id"]: p["text"] for p in read_jsonl(run_dir.parent / "corpus/corpus.jsonl")}
    return ({r["query_id"]: r["query"] for r in records}, corpus,
            {r["query_id"]: {r["positive"]} for r in records})


def ndcg10(ranking: list[str], rel: set[str]) -> float:
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(ranking[:10]) if d in rel)
    return dcg / sum(1 / math.log2(i + 2) for i in range(min(len(rel), 10)))


def first_stage(encoder: SentenceTransformer, queries: dict, corpus: dict, relevant: dict,
                q_kwargs: dict | None = None, d_kwargs: dict | None = None) -> dict:
    qids, dids = list(queries), list(corpus)
    stemmer = Stemmer.Stemmer("italian")
    bm25 = bm25s.BM25()
    bm25.index(bm25s.tokenize([corpus[d] for d in dids], stopwords="it", stemmer=stemmer, show_progress=False),
               show_progress=False)
    lexical, _ = bm25.retrieve(bm25s.tokenize([queries[q] for q in qids], stopwords="it", stemmer=stemmer,
                                              show_progress=False), k=min(FIRST, len(dids)), show_progress=False)
    q = encoder.encode([queries[i] for i in qids], batch_size=64, convert_to_tensor=True, normalize_embeddings=True,
                       **(q_kwargs or {}))
    d = encoder.encode([corpus[i] for i in dids], batch_size=32, convert_to_tensor=True, normalize_embeddings=True,
                       **(d_kwargs or {}))
    dense = torch.topk(q @ d.T, k=min(FIRST, len(dids)), dim=1).indices.cpu().numpy()
    candidates = {qid: [dids[i] for i in rrf(lex, den, DEPTH)] for qid, lex, den in zip(qids, lexical, dense)}
    needed = {d for c in candidates.values() for d in c}
    return {"queries": queries, "relevant": {q: sorted(r) for q, r in relevant.items()}, "candidates": candidates,
            "docs": {d: corpus[d] for d in needed},
            "primo_stadio": {"ndcg@10": float(np.mean([ndcg10(candidates[q], relevant[q]) for q in qids])),
                             f"recall@{DEPTH}": float(np.mean([len(relevant[q] & set(candidates[q])) / len(relevant[q])
                                                               for q in qids]))}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("data/v0"))
    parser.add_argument("--out", type=Path, default=Path("/mnt/e/it-ir-data/reranker/candidates"))
    parser.add_argument("--encoder", choices=sorted(ENCODERS), default="bge-m3", help="dense half of the first stage")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    repo, q_kwargs, d_kwargs = ENCODERS[args.encoder]
    encoder = SentenceTransformer(repo, device="cuda", trust_remote_code=True, model_kwargs={"dtype": torch.bfloat16})
    encoder.max_seq_length = 512
    benches = {"test-A": lambda: {"test-A": ours(args.run_dir, "A", 300)},
               "test-B": lambda: {"test-B": ours(args.run_dir, "B", None)},
               "NanoBEIR-it": nanobeir,
               **{name: (lambda load=load, name=name: {name: load()}) for name, load in BENCHMARKS.items()}}
    for bench, load in benches.items():
        path = args.out / f"{bench}.json"
        if path.exists():
            continue
        sets = {name: first_stage(encoder, *data, q_kwargs, d_kwargs) for name, data in load().items()}
        path.write_text(json.dumps(sets, ensure_ascii=False))
        print(bench, {s: v["primo_stadio"] for s, v in sets.items()} if len(sets) == 1 else
              {k: round(float(np.mean([v["primo_stadio"][k] for v in sets.values()])), 4)
               for k in ("ndcg@10", f"recall@{DEPTH}")}, flush=True)


if __name__ == "__main__":
    main()
