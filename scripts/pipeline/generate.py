"""Generate questions (A+B) for each passage of a run, then conversations (C) for each pair.

Needs an OpenAI-compatible llama.cpp server for Qwen with 8 parallel slots (NOSTRANO_LLM_URL). Resumable: rerun after an
interruption, finished items are skipped and failed ones retried. Prompt versions
come from ``<run_dir>/run.json``; ``--question-prompt``/``--conv-prompt`` override
them for prompt trials (their output goes to a separate queue).

Example:
    nohup python scripts/pipeline/generate.py --run-dir data/v0 > $NOSTRANO_ROOT/logs/v0_generate.log 2>&1 &
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
from pathlib import Path

from nostrano.generate.llm import LLMClient
from nostrano.generate.queue import WorkQueue
from nostrano.generate.runner import run
from nostrano.generate.tasks import TASKS
from nostrano.jsonl import read_jsonl
from nostrano.run import Run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("data/pilot"))
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--question-prompt", help="override run.json (prompt trials)")
    parser.add_argument("--conv-prompt", help="override run.json (prompt trials)")
    parser.add_argument("--max-items", type=int, help="only the first N passages/pairs (prompt trials)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    r = Run.load(args.run_dir)

    passages = {p["passage_id"]: p for p in read_jsonl(r.passages)}
    pairs = {p["pair_id"]: {**p, "passages": [passages[i] for i in p["passages"]]} for p in read_jsonl(r.pairs)}
    items_by_task = {"questions": passages, "conversations": pairs}
    if args.max_items:
        items_by_task = {k: dict(list(v.items())[:args.max_items]) for k, v in items_by_task.items()}
    prompts = {"questions": args.question_prompt or r.question_prompt,
               "conversations": args.conv_prompt or r.conv_prompt}

    client = LLMClient()
    if not client.health():
        raise SystemExit("server non raggiungibile: avviare il server llama.cpp di Qwen (8 slot) su NOSTRANO_LLM_URL")
    for name in args.tasks:
        task = dataclasses.replace(TASKS[name], prompt_version=prompts[name])
        run(task, items_by_task[name], WorkQueue(r.gen_queue(name, prompts[name])), client, args.parallel)
    logging.info("FATTO")


if __name__ == "__main__":
    main()
