"""Faithfulness judgment for every A and B query (filter adopted after the pilot).

Qwen reads passage + question (+ answer for B) and we read P("sì"). The queries of
one passage run in sequence on one worker, so the passage prefix is cached.
Needs the Qwen server. Resumable per passage.
"""

from __future__ import annotations

import argparse
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

from nostrano.generate.llm import LLMClient
from nostrano.generate.outputs import iter_queries
from nostrano.generate.queue import WorkQueue
from nostrano.jsonl import read_jsonl
from nostrano.judge.yes_no import FAITHFULNESS_PROMPT, faithfulness
from nostrano.run import Run


def judge_passage(client: LLMClient, text: str, queries: list[dict]) -> dict:
    scores = {}
    for q in queries:
        p_yes, mass = faithfulness(client, text, q["query"], q.get("answer"))
        scores[q["query_id"]] = {"p_yes": round(p_yes, 4), "mass": round(mass, 4)}
    return {"prompt": FAITHFULNESS_PROMPT, "scores": scores}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("data/pilot"))
    parser.add_argument("--parallel", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    r = Run.load(args.run_dir)
    passages = {p["passage_id"]: p["text"] for p in read_jsonl(r.passages)}
    generated = WorkQueue(r.gen_queue("questions")).results()
    by_passage: dict[str, list[dict]] = defaultdict(list)
    for q in iter_queries(generated):
        by_passage[q["positive"]].append(q)

    queue = WorkQueue(r.faithfulness_queue)
    todo = queue.pending(sorted(by_passage))
    logging.info("fedeltà: %d passaggi da giudicare su %d", len(todo), len(by_passage))
    client = LLMClient()
    with ThreadPoolExecutor(args.parallel) as pool:
        futures = {pool.submit(judge_passage, client, passages[pid], by_passage[pid]): pid for pid in todo}
        for n, future in enumerate(as_completed(futures), 1):
            pid = futures[future]
            try:
                queue.complete(pid, future.result())
            except httpx.HTTPError as error:
                queue.fail(pid, str(error))
            if n % 100 == 0:
                logging.info("fedeltà: %d/%d", n, len(todo))
    logging.info("FATTO %s", dict(queue.counts()))


if __name__ == "__main__":
    main()
