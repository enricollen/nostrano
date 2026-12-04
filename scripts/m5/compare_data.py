"""M5 dataset comparison: the same number of contrastive rows from three Italian sources.

Rows: query, positive, 2 negatives, written to <out>/<source>.jsonl. Sources:
- nostrano: our train A+B (2 random mined negatives among those kept after the teacher margin);
- lighton: lightonai/embeddings-fine-tuning-filtered-it, the v1 ItColBERT data. First document =
  positive; negatives = the others with reranker logit < positive - 0.5 (same margin rule as ours);
  splits sampled in proportion to their size; mldr_it is left out (it shares its corpus with the
  MLDR-it benchmark). Read from the existing ~/.cache copy (HF_* variables point there, offline);
- nickprock: nickprock/it-wiki-retrieval-synthetic-hn (query, positive, hard_negatives).
N = the smallest source (nickprock, ~50k).

--full (full recipe, nostrano and lighton only): rows also carry kd_docs (positive + 10 negatives) and
kd_scores (the teacher logits: Nemotron for us, the mxbai reranker for LightOn), with 3 negatives
for the contrastive stage; our rows are those with 10 negatives.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

LIGHTON = "lightonai/embeddings-fine-tuning-filtered-it"
LIGHTON_SPLITS = ["fiqa_it", "hotpotqa_it", "nq_it", "msmarco_it", "fever_it", "squadv2_it", "trivia_it"]
N_NEG = 2  # nickprock has exactly 2 hard negatives per row: same for all sources


def nickprock(rng: random.Random) -> list[dict]:
    import pandas as pd
    from huggingface_hub import hf_hub_download
    df = pd.read_parquet(hf_hub_download("nickprock/it-wiki-retrieval-synthetic-hn",
                                         "data/train-00000-of-00001.parquet", repo_type="dataset"))
    rows = []
    for q, p, negs in zip(df["query"], df["positive"], df["hard_negatives"]):
        negs = json.loads(negs) if isinstance(negs, str) else list(negs)
        negs = [n for n in negs if n and n != p]
        if len(negs) >= N_NEG:
            rows.append({"query": q, "positive": p, "negatives": rng.sample(negs, N_NEG)})
    return rows


def nostrano(run_dir: Path, rng: random.Random, full: bool) -> list[dict]:
    from nostrano.train.small_embedding import corpus_texts, read_jsonl
    text = corpus_texts(run_dir.parent / "corpus/corpus.jsonl")
    rows = []
    for ds in ("A", "B"):
        for r in read_jsonl(run_dir / "final/train" / f"{ds}.jsonl"):
            if len(r["negatives"]) < (10 if full else N_NEG):
                continue
            row = {"query": r["query"], "positive": text[r["positive"]],
                   "negatives": [text[p] for p in rng.sample(r["negatives"], N_NEG)]}
            if full:
                row["kd_docs"] = [text[p] for p in (r["positive"], *r["negatives"][:10])]
                row["kd_scores"] = r["teacher"]["scores"][:11]
            rows.append(row)
    return rows


def lighton(n: int, rng: random.Random, full: bool) -> list[dict]:
    from datasets import load_dataset
    scores = load_dataset(LIGHTON, "scores")
    sizes = {s: len(scores[s]) for s in LIGHTON_SPLITS}
    total = sum(sizes.values())
    rows = []
    for split in LIGHTON_SPLITS:
        want = round(n * 1.15 * sizes[split] / total)  # margin: some rows lack 3 clean negatives
        picked = []
        for r in scores[split].shuffle(seed=42).select(range(min(want * 2, sizes[split]))):
            pos, rer = r["rerank_scores"][0], r["rerank_scores"]
            negs = [d for d, s in zip(r["document_ids"][1:], rer[1:]) if s < pos - 0.5]
            if len(negs) >= N_NEG and (not full or len(r["document_ids"]) >= 11):
                picked.append((r["query_id"], r["document_ids"][0], rng.sample(negs, N_NEG),
                               r["document_ids"][:11], rer[:11]))
            if len(picked) >= want:
                break
        doc_ids = {d for _, p, negs, kd, _ in picked for d in (p, *negs, *(kd if full else []))}
        query_ids = {q for q, *_ in picked}
        docs = load_dataset(LIGHTON, "documents", split=split).filter(
            lambda b: [d in doc_ids for d in b["document_id"]], batched=True)
        docs = dict(zip(docs["document_id"], docs["document"]))
        queries = load_dataset(LIGHTON, "queries", split=split).filter(
            lambda b: [q in query_ids for q in b["query_id"]], batched=True)
        queries = dict(zip(queries["query_id"], queries["query"]))
        for q, p, negs, kd, kd_scores in picked:
            if q in queries and all(d in docs for d in (p, *negs, *(kd if full else []))):
                row = {"query": queries[q], "positive": docs[p], "negatives": [docs[d] for d in negs], "split": split}
                if full:
                    row["kd_docs"], row["kd_scores"] = [docs[d] for d in kd], kd_scores
                rows.append(row)
        print(split, len(picked), flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["nostrano", "lighton", "nickprock"])
    parser.add_argument("--n", type=int, help="rows to keep (default: all, for nickprock)")
    parser.add_argument("--full", action="store_true", help="also teacher-scored docs for the distillation stage")
    parser.add_argument("--run-dir", type=Path, default=Path("data/v0"))
    parser.add_argument("--out", type=Path, default=Path("/mnt/e/it-ir-data/m5/compare"))
    args = parser.parse_args()
    rng = random.Random(42)
    rows = {"nickprock": lambda: nickprock(rng), "nostrano": lambda: nostrano(args.run_dir, rng, args.full),
            "lighton": lambda: lighton(args.n, rng, args.full)}[args.source]()
    rng.shuffle(rows)
    if args.n:
        if len(rows) < args.n:
            raise SystemExit(f"{args.source}: solo {len(rows)} righe, ne servono {args.n}")
        rows = rows[: args.n]
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / f"{args.source}{'-full' if args.full else ''}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(args.source, len(rows))


if __name__ == "__main__":
    main()
