"""Judge again, on the corrected text, the D test records whose query the LLM review corrected.

Runs after apply_test_review.py, which lists them in <final>/test/D_da_rigiudicare.json. Same
prompts and candidates as judge_decisions.py; results in a queue keyed by query id and text
(<run>/judge/rejudge-test-<prompts>), so rerunning apply_test_review.py then this step costs
nothing. Needs the Qwen server.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import runpy
from pathlib import Path

from nostrano.generate.llm import LLMClient
from nostrano.generate.queue import WorkQueue
from nostrano.jsonl import read_jsonl
from nostrano.judge.decisions import ANSWER_PROMPT, RELEVANCE_PROMPT, judge_candidate
from nostrano.run import Run

to_record = runpy.run_path(str(Path(__file__).with_name("judge_decisions.py")))["to_record"]


def key(query_id: str, text: str) -> str:
    return f"{query_id}#{hashlib.sha1(text.encode()).hexdigest()[:12]}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("data/v0"))
    parser.add_argument("--split-dir", type=Path, help="default: <run-dir>/final")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run = Run.load(args.run_dir)
    test = (args.split_dir or run.dir / "final") / "test"
    todo: dict[str, str] = json.loads((test / "D_da_rigiudicare.json").read_text())
    if not todo:
        logging.info("niente da rigiudicare")
        return
    corpus = {p["passage_id"]: p["text"] for p in read_jsonl(run.corpus)}
    positives = {r["query_id"]: r["positive"] for ds in ("A", "B") for r in read_jsonl(test / f"{ds}.jsonl")}
    rows = list(read_jsonl(test / "D.jsonl"))
    queue = WorkQueue(run.dir / "judge" / f"rejudge-test-{RELEVANCE_PROMPT}-{ANSWER_PROMPT}")
    client = LLMClient()
    for r in rows:
        qid = r["query_id"]
        if qid in todo:
            k = key(qid, todo[qid])
            if queue.pending([k]):
                judgments = {pid: judge_candidate(client, todo[qid], corpus[pid]) for pid in r["candidates"]}
                queue.complete(k, {"candidates": r["candidates"], "judgments": judgments})
    results = queue.results()
    out = []
    for r in rows:
        qid = r["query_id"]
        if qid in todo:
            r = {**to_record(qid, positives[qid], results[key(qid, todo[qid])]), "query": todo[qid]}
        out.append(r)
    with open(test / "D.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    (test / "D_da_rigiudicare.json").write_text("{}")
    logging.info("rigiudicate %d query D del test", len(todo))


if __name__ == "__main__":
    main()
