"""Dataset D: typed decisions on the candidates of a sample of kept A/B queries.

Runs after build_records.py (it reads the kept records). Queries: ``--n`` among kept
A and B records, half per source, excluding keyword queries ("contains the answer"
needs a question). Candidates: the positive and its hardest
negatives. Needs the Qwen server. Resumable per query; ``--build-only`` just
writes <run_dir>/records/D.jsonl from the judgments done so far.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

from nostrano.generate.llm import LLMClient
from nostrano.generate.queue import WorkQueue
from nostrano.jsonl import read_jsonl
from nostrano.judge.decisions import ANSWER_PROMPT, RELEVANCE_PROMPT, judge_candidate, nobody_answers
from nostrano.run import Run
from nostrano.schemas import DecisionRecord

N_CANDIDATES = 10
SEED = 20261117


def select_queries(run: Run, n: int, source_of) -> list[dict]:
    """``n`` kept question records (no keyword queries), half per source, seeded."""
    records = [r for ds in "AB" for r in read_jsonl(run.records / f"{ds}.jsonl")
               if r.get("query_type") != "ricerca_per_parole_chiave"]
    by_source: dict[str, list[dict]] = {}
    for r in sorted(records, key=lambda r: r["query_id"]):
        by_source.setdefault(source_of(r["positive"]), []).append(r)
    rng = random.Random(SEED)
    picked = []
    for i, source in enumerate(sorted(by_source)):
        want = n // len(by_source) + (1 if i < n % len(by_source) else 0)
        picked += rng.sample(by_source[source], min(want, len(by_source[source])))
    return picked


def candidates_of(record: dict) -> list[str]:
    return [record["positive"], *record["negatives"]][:N_CANDIDATES]


def judge_query(client: LLMClient, record: dict, corpus: dict[str, str]) -> dict:
    candidates = candidates_of(record)
    return {"candidates": candidates,
            "judgments": {pid: judge_candidate(client, record["query"], corpus[pid]) for pid in candidates}}


def to_record(query_id: str, positive: str, result: dict) -> dict:
    judgments = result["judgments"]
    p_answer = {pid: j["contiene_risposta"] for pid, j in judgments.items()}
    record = {
        "query_id": query_id,
        "candidates": result["candidates"],
        "decisions": {"pertinenza": {pid: j["pertinenza"] for pid, j in judgments.items()},
                      "contiene_risposta": p_answer,
                      "nessuno_risponde": nobody_answers(p_answer, positive)},
        "label_source": {"pertinenza": "qwen_logprob", "contiene_risposta": "qwen_logprob",
                         "nessuno_risponde": "costruzione"},
    }
    DecisionRecord.model_validate(record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("data/v0"))
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    run = Run.load(args.run_dir)
    corpus_rows = list(read_jsonl(run.corpus))
    corpus = {p["passage_id"]: p["text"] for p in corpus_rows}
    sources = {p["passage_id"]: p["source"] for p in corpus_rows}
    selected = {r["query_id"]: r for r in select_queries(run, args.n, sources.__getitem__)}
    queue = WorkQueue(run.dir / "judge" / f"decisions-{RELEVANCE_PROMPT}-{ANSWER_PROMPT}")

    if not args.build_only:
        # Candidates change if the records were rebuilt after the judgment (e.g. relabeling of the
        # false negatives): such queries are judged again; the latest result wins.
        stale = {qid for qid, r in queue.results().items()
                 if qid in selected and r["candidates"] != candidates_of(selected[qid])}
        todo = [qid for qid in sorted(selected) if qid in stale or qid in queue.pending([qid])]
        logging.info("decisioni: %d query da giudicare su %d (%d con candidati cambiati)", len(todo), len(selected), len(stale))
        client = LLMClient()
        with ThreadPoolExecutor(args.parallel) as pool:
            futures = {pool.submit(judge_query, client, selected[qid], corpus): qid for qid in todo}
            for n, future in enumerate(as_completed(futures), 1):
                qid = futures[future]
                try:
                    queue.complete(qid, future.result())
                except httpx.HTTPError as error:
                    queue.fail(qid, str(error))
                if n % 100 == 0:
                    logging.info("decisioni: %d/%d", n, len(todo))

    rows = [to_record(qid, selected[qid]["positive"], result)
            for qid, result in sorted(queue.results().items()) if qid in selected]
    out = run.records / "D.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    logging.info("FATTO: %d record D in %s", len(rows), out)


if __name__ == "__main__":
    main()
