"""Run a generation task over a work queue with parallel requests.

Each item gets one request; if the output does not validate, one retry with a
different seed. Items are written as they finish.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx
from pydantic import ValidationError

from nostrano.generate.llm import LLMClient
from nostrano.generate.queue import DISCARDED, DONE, WorkQueue
from nostrano.generate.tasks import Task, item_seed

log = logging.getLogger(__name__)


def _generate_one(client: LLMClient, task: Task, item_id: str, item: dict) -> tuple[dict, str]:
    seed = item_seed(item_id)
    last_error = ""
    for attempt in range(2):
        messages, persona = task.messages(item, seed + attempt)
        completion = client.chat(messages, schema=task.schema, temperature=task.temperature,
                                 max_tokens=task.max_tokens, seed=seed + attempt)
        try:
            output = task.schema.model_validate_json(completion.text)
        except ValidationError as error:
            last_error = str(error)
            continue
        status = DISCARDED if getattr(output, "rispondibile", True) is False else DONE
        return {
            "output": output.model_dump(),
            "persona": persona,
            "prompt": task.prompt_version,
            "seed": seed + attempt,
            "attempts": attempt + 1,
            "prompt_tokens": completion.prompt_tokens,
            "completion_tokens": completion.completion_tokens,
            "gen_ms": round(completion.gen_ms),
        }, status
    raise ValueError(f"output non valido dopo 2 tentativi: {last_error}")


def run(task: Task, items: dict[str, dict], queue: WorkQueue, client: LLMClient, parallel: int) -> None:
    todo = queue.pending(list(items))
    log.info("%s: %d da fare su %d (%s)", task.name, len(todo), len(items), dict(queue.counts()))
    start, done = time.perf_counter(), 0
    with ThreadPoolExecutor(parallel) as pool:
        futures = {pool.submit(_generate_one, client, task, i, items[i]): i for i in todo}
        for future in as_completed(futures):
            item_id = futures[future]
            try:
                result, status = future.result()
                queue.complete(item_id, result, status)
            except (ValueError, httpx.HTTPError) as error:
                queue.fail(item_id, str(error))
                log.warning("%s: errore su %s: %s", task.name, item_id, str(error)[:200])
            done += 1
            if done % 50 == 0 or done == len(todo):
                rate = done / (time.perf_counter() - start) * 3600
                log.info("%s: %d/%d, %.0f elementi/ora, %s", task.name, done, len(todo), rate, dict(queue.counts()))
