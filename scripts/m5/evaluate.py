"""M5: retrieval quality of embedding models on our dev sets (dev A and dev B, over the whole corpus).

nDCG@10 and Recall@100; relevant passages = positive + positives_extra. Baselines use their own
prompts (e5: "query: " / "passage: "). Results are merged into results/m5/valutazione.json under
the given name, at every Matryoshka size listed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sentence_transformers.evaluation import InformationRetrievalEvaluator

from nostrano.train.small_embedding import corpus_texts, read_jsonl

OUT = Path("results/m5/valutazione.json")


def evaluate(model: SentenceTransformer, name: str, run_dir: Path, dims: list[int]) -> dict:
    corpus = corpus_texts(run_dir.parent / "corpus/corpus.jsonl")
    query_prompt, corpus_prompt = ("query: ", "passage: ") if "e5" in name else (None, None)
    out = {}
    for ds in ("A", "B"):
        records = list(read_jsonl(run_dir / "final/dev" / f"{ds}.jsonl"))
        queries = {r["query_id"]: r["query"] for r in records}
        relevant = {r["query_id"]: {r["positive"], *(r.get("positives_extra") or [])} for r in records}
        for dim in dims:
            ev = InformationRetrievalEvaluator(queries, corpus, relevant, name=f"dev{ds}-{dim}", batch_size=64,
                                               ndcg_at_k=[10], precision_recall_at_k=[10, 100], mrr_at_k=[10],
                                               truncate_dim=dim, query_prompt=query_prompt,
                                               corpus_prompt=corpus_prompt, write_csv=False)
            m = ev(model)
            pick = lambda k: round(next(v for key, v in m.items() if key.endswith(k)), 4)  # noqa: E731
            out[f"dev{ds}@{dim}"] = {"ndcg@10": pick("cosine_ndcg@10"), "recall@100": pick("cosine_recall@100")}
            print(name, ds, dim, out[f"dev{ds}@{dim}"], flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", help="name=path or hub id")
    parser.add_argument("--run-dir", type=Path, default=Path("data/v0"))
    parser.add_argument("--dims", default="384")
    parser.add_argument("--max-seq-length", type=int, default=512, help="0 = the model's default")
    args = parser.parse_args()
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    for spec in args.models:
        name, _, path = spec.partition("=")
        if name in results:
            continue  # rerun-safe
        path = path or name
        model = SentenceTransformer(path, device="cuda")
        if args.max_seq_length:
            model.max_seq_length = args.max_seq_length
        results[name] = evaluate(model, path, args.run_dir, [int(d) for d in args.dims.split(",")])
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
