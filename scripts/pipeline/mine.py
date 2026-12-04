"""Retrieval and reranking for the queries of a run.

1. Hybrid search (top 100, embedder ``EMBEDDER``) for every A/B query and for every C turn (original
   question and rewrite): ranks for the retrievability filters.
2. Filters that need no reranker (nostrano.filters.queries): only the kept A/B queries go on.
3. First reranker (bge-reranker-v2-m3): positive + the top 50 candidates.
4. Cascade, if run.json names a ``teacher`` (v0): the teacher's raw logits on the positive
   + the top 15 candidates of step 3.
Run with the Qwen server stopped (one GPU job at a time). Resumable: step 1 is
cached in files, steps 3 and 4 are work queues per query.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
from pathlib import Path

import torch

from nostrano.filters.queries import faithfulness_scores, query_checks
from nostrano.filters.rules import Thresholds, cascade_candidates
from nostrano.generate.outputs import iter_queries, iter_turns
from nostrano.generate.queue import WorkQueue
from nostrano.jsonl import read_jsonl
from nostrano.mine.models import RERANKERS
from nostrano.mine.retrieval import HybridRetriever, Reranker
from nostrano.run import Run

N_CANDIDATES = 50


def query_rows(queries: list[dict]) -> list[dict]:
    return [{"key": q["query_id"], "text": q["query"]} for q in queries]


def turn_rows(turns: list[dict]) -> list[dict]:
    rows = []
    for t in turns:
        rows.append({"key": f"{t['conv_id']}:{t['turn']}:user", "text": t["user"]})
        rows.append({"key": f"{t['conv_id']}:{t['turn']}:rewrite", "text": t["rewrite"]})
    return rows


def retrieve_all(retriever: HybridRetriever, rows: list[dict], out: Path) -> None:
    tmp = out.with_name(out.name + ".part")
    with open(tmp, "w", encoding="utf-8") as f:
        for start in range(0, len(rows), 256):
            batch = rows[start:start + 256]
            for row, top in zip(batch, retriever.search([r["text"] for r in batch])):
                f.write(json.dumps({"key": row["key"], "top": top}) + "\n")
            logging.info("ricerca: %d/%d", start + len(batch), len(rows))
    tmp.rename(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("data/pilot"))
    parser.add_argument("--index-dir", type=Path, default=Path("data/index"))
    parser.add_argument("--conv-prompt", help="override run.json (prompt trials)")
    parser.add_argument("--retrieval-only", action="store_true", help="stop after the hybrid search (step 1)")
    parser.add_argument("--limit", type=int, help="rerank only the first N kept queries (trial)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    run = Run.load(args.run_dir)
    corpus = {p["passage_id"]: p["text"] for p in read_jsonl(run.corpus)}
    queries = list(iter_queries(WorkQueue(run.gen_queue("questions")).results()))
    pairs = {p["pair_id"]: p for p in read_jsonl(run.pairs)}
    turns = list(iter_turns(WorkQueue(run.gen_queue("conversations", args.conv_prompt)).results(), pairs))
    run.mining.mkdir(parents=True, exist_ok=True)

    # One retrieval file for the A/B queries, one per conversation prompt version.
    todo_files = {path: rows for path, rows in [
        (run.query_retrieval, query_rows(queries)),
        (run.turn_retrieval(args.conv_prompt), turn_rows(turns)),
    ] if not path.exists()}
    if todo_files:
        retriever = HybridRetriever(list(corpus), list(corpus.values()), args.index_dir)
        for path, rows in todo_files.items():
            retrieve_all(retriever, rows, path)
        del retriever
        free_gpu()
    if args.retrieval_only:
        logging.info("FATTO (solo ricerca)")
        return
    top = {row["key"]: row["top"] for row in read_jsonl(run.query_retrieval)}

    t = Thresholds()
    checks = query_checks(queries, corpus, top, faithfulness_scores(run), t)
    kept = [q for q in queries if all(checks[q["query_id"]].values())]
    logging.info("filtri prima del reranker: %d query tenute su %d", len(kept), len(queries))
    if args.limit:
        kept = kept[:args.limit]

    stage1 = WorkQueue(run.rerank_queue)
    todo = stage1.pending([q["query_id"] for q in kept])
    logging.info("reranker: %d query da fare su %d", len(todo), len(kept))
    by_id = {q["query_id"]: q for q in kept}
    if todo:
        reranker = Reranker()
        for n, query_id in enumerate(todo, 1):
            q = by_id[query_id]
            candidates = [pid for pid in top[query_id] if pid != q["positive"]][:N_CANDIDATES]
            scores = reranker.score(q["query"], [corpus[q["positive"]]] + [corpus[c] for c in candidates])
            stage1.complete(query_id, {"positive_score": scores[0], "candidates": candidates, "scores": scores[1:]})
            if n % 200 == 0:
                logging.info("reranker: %d/%d", n, len(todo))
        del reranker
        free_gpu()
    if not run.teacher:
        logging.info("FATTO")
        return

    first = stage1.results()
    stage2 = WorkQueue(run.teacher_queue)
    todo = stage2.pending([q["query_id"] for q in kept])
    logging.info("teacher %s: %d query da fare su %d", run.teacher, len(todo), len(kept))
    if todo:
        teacher = Reranker(RERANKERS[run.teacher])
        for n, query_id in enumerate(todo, 1):
            q = by_id[query_id]
            candidates = cascade_candidates(first[query_id], t)
            logits = teacher.logits(q["query"], [corpus[q["positive"]]] + [corpus[c] for c in candidates])
            stage2.complete(query_id, {"positive_logit": round(logits[0], 4), "candidates": candidates,
                                       "logits": [round(x, 4) for x in logits[1:]]})
            if n % 100 == 0:
                logging.info("teacher: %d/%d", n, len(todo))
        del teacher
        free_gpu()
    logging.info("FATTO")


def free_gpu() -> None:
    """Release the GPU memory of deleted models before loading the next one."""
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
