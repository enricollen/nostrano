"""Relabel the false negatives of the queries left with few negatives (RLHN-style).

Runs after build_records.py (it reads the kept A/B records). For every kept record flagged
``pochi_negativi`` (fewer than ``few_negatives`` negatives after the logit margin), Qwen judges
each candidate the margin dropped, with the D prompts (relevance 0-3, "contains the answer").
build_records.py then turns the candidates that answer into ``positives_extra`` and puts the
others back among the negatives. Needs the Qwen server. Resumable per query; a query whose
dropped candidates changed since its judgment is judged again.
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

from nostrano.filters.rules import Thresholds, margin_false_negatives
from nostrano.generate.llm import LLMClient
from nostrano.generate.queue import WorkQueue
from nostrano.jsonl import read_jsonl
from nostrano.judge.decisions import judge_candidate
from nostrano.run import Run


def judge_query(client: LLMClient, query: str, candidates: list[str], corpus: dict[str, str]) -> dict:
    return {"candidates": candidates,
            "judgments": {pid: judge_candidate(client, query, corpus[pid]) for pid in candidates}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("data/v0"))
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--limit", type=int, help="judge only the first N queries (trials)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    t = Thresholds()

    run = Run.load(args.run_dir)
    if not run.teacher:
        raise SystemExit("rietichettatura: serve un run con la cascata (teacher in run.json)")
    records = {r["query_id"]: r for ds in "AB" for r in read_jsonl(run.records / f"{ds}.jsonl")
               if r.get("pochi_negativi")}
    teacher = WorkQueue(run.teacher_queue).results()
    dropped = {qid: [c for c, _ in margin_false_negatives(teacher[qid], t)] for qid in records}
    corpus = {p["passage_id"]: p["text"] for p in read_jsonl(run.corpus)}

    queue = WorkQueue(run.relabel_queue)
    done = queue.results()
    stale = {qid for qid, r in done.items() if qid in dropped and r["candidates"] != dropped[qid]}
    todo = [qid for qid in sorted(records) if qid in stale or qid in queue.pending([qid])]
    todo = todo[: args.limit] if args.limit else todo
    logging.info("rietichettatura: %d query da giudicare su %d con pochi negativi (%d candidati)",
                 len(todo), len(records), sum(len(dropped[q]) for q in todo))

    client = LLMClient()
    with ThreadPoolExecutor(args.parallel) as pool:
        futures = {pool.submit(judge_query, client, records[qid]["query"], dropped[qid], corpus): qid
                   for qid in todo}
        for n, future in enumerate(as_completed(futures), 1):
            qid = futures[future]
            try:
                queue.complete(qid, future.result())
            except httpx.HTTPError as error:
                queue.fail(qid, str(error))
            if n % 100 == 0:
                logging.info("rietichettatura: %d/%d", n, len(todo))
    logging.info("FATTO: rietichettatura, %s", dict(queue.counts()))


if __name__ == "__main__":
    main()
