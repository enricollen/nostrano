"""M5: embedding models on the external Italian benchmarks.

NanoBEIR-it (mean nDCG@10 over its 13 sets), NanoMuPLeR-it, JuriFindIT, MLDR-it (nDCG@10 and
Recall@100). Results are merged into results/m5/benchmark.json; a model already there is skipped
(rerun-safe). Models are given as name=path; e5 models get their "query: " / "passage: " prompts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sentence_transformers.evaluation import InformationRetrievalEvaluator, NanoBEIREvaluator

from nostrano.eval.benchmarks import BENCHMARKS, NANOBEIR_IT

OUT = Path("results/m5/benchmark.json")


def prompts_for(name: str) -> tuple[str | None, str | None]:
    return ("query: ", "passage: ") if "e5" in name else (None, None)


def run(model: SentenceTransformer, name: str, data: dict) -> dict:
    qp, cp = prompts_for(name)
    out = {}
    nano = NanoBEIREvaluator(dataset_id=NANOBEIR_IT, batch_size=64, ndcg_at_k=[10], precision_recall_at_k=[100],
                             query_prompts=qp, corpus_prompts=cp, write_csv=False)
    m = nano(model)
    out["NanoBEIR-it"] = {"ndcg@10": round(next(v for k, v in m.items() if k.endswith("mean_cosine_ndcg@10")), 4)}
    for bench, (queries, corpus, relevant) in data.items():
        ev = InformationRetrievalEvaluator(queries, corpus, relevant, name=bench, batch_size=64, ndcg_at_k=[10],
                                           precision_recall_at_k=[100], mrr_at_k=[10], query_prompt=qp,
                                           corpus_prompt=cp, write_csv=False)
        m = ev(model)
        pick = lambda k: round(next(v for key, v in m.items() if key.endswith(k)), 4)  # noqa: E731
        out[bench] = {"ndcg@10": pick("cosine_ndcg@10"), "recall@100": pick("cosine_recall@100")}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", help="name=path or hub id")
    parser.add_argument("--max-seq-length", type=int, default=512, help="0 = the model's default")
    args = parser.parse_args()
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = [s for s in args.models if s.partition("=")[0] not in results]
    if not todo:
        return
    data = {name: load() for name, load in BENCHMARKS.items()}
    for spec in todo:
        name, _, path = spec.partition("=")
        model = SentenceTransformer(path or name, device="cuda")
        if args.max_seq_length:
            model.max_seq_length = args.max_seq_length
        results[name] = run(model, path or name, data)
        print(name, results[name], flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
