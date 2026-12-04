"""Teacher selection benchmark, step 2: Qwen reference judgments on the sampled pairs.

Relevance 0-3 and "contains the answer", read from logprobs as for dataset D
(D-pert-v1, D-ans-v1). Needs the Qwen server. Resumable per query.
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

from nostrano.generate.llm import LLMClient
from nostrano.generate.queue import WorkQueue
from nostrano.jsonl import read_jsonl
from nostrano.judge.decisions import judge_candidate

PROMPTS = ("D-pert-v1", "D-ans-v1")  # fixed: the comparison of 21/11 was judged with these
from nostrano.run import Run

OUT = Path("data/compare")


def reference_queue() -> WorkQueue:
    return WorkQueue(OUT / f"reference-{PROMPTS[0]}-{PROMPTS[1]}")


def judge_query(client: LLMClient, row: dict, corpus: dict[str, str]) -> dict:
    return {pid: judge_candidate(client, row["query"], corpus[pid], PROMPTS) for pid in row["candidates"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("data/pilot"))
    parser.add_argument("--parallel", type=int, default=16)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    corpus = {p["passage_id"]: p["text"] for p in read_jsonl(Run.load(args.run_dir).corpus)}
    rows = {r["query_id"]: r for r in read_jsonl(OUT / "sample.jsonl")}
    queue = reference_queue()
    todo = queue.pending(sorted(rows))
    logging.info("riferimento Qwen: %d query da giudicare su %d", len(todo), len(rows))
    client = LLMClient()
    with ThreadPoolExecutor(args.parallel) as pool:
        futures = {pool.submit(judge_query, client, rows[qid], corpus): qid for qid in todo}
        for n, future in enumerate(as_completed(futures), 1):
            qid = futures[future]
            try:
                queue.complete(qid, future.result())
            except httpx.HTTPError as error:
                queue.fail(qid, str(error))
            if n % 20 == 0:
                logging.info("riferimento Qwen: %d/%d", n, len(todo))
    logging.info("FATTO")


if __name__ == "__main__":
    main()
