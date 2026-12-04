"""Teacher selection benchmark, step 1: sample the evaluation queries from the pilot.

``--n-a`` A and ``--n-b`` B kept pilot queries (seeded); candidates = the positive and
the top ``--depth`` of the pilot hybrid search (BM25 + bge-m3). Writes data/compare/sample.jsonl.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from nostrano.jsonl import read_jsonl
from nostrano.run import Run

OUT = Path("data/compare")
SEED = 20261121


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("data/pilot"))
    parser.add_argument("--n-a", type=int, default=200)
    parser.add_argument("--n-b", type=int, default=100)
    parser.add_argument("--depth", type=int, default=20)
    args = parser.parse_args()
    run = Run.load(args.run_dir)

    top = {r["key"]: r["top"] for r in read_jsonl(run.query_retrieval)}
    rng = random.Random(SEED)
    rows = []
    for ds, n in (("A", args.n_a), ("B", args.n_b)):
        records = sorted(read_jsonl(run.records / f"{ds}.jsonl"), key=lambda r: r["query_id"])
        for r in rng.sample(records, n):
            others = [p for p in top[r["query_id"]] if p != r["positive"]][:args.depth]
            rows.append({"query_id": r["query_id"], "dataset": ds, "query": r["query"],
                         "query_type": r.get("query_type"), "positive": r["positive"],
                         "candidates": [r["positive"], *others]})
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "sample.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{len(rows)} query, {sum(len(r['candidates']) for r in rows)} coppie -> {OUT / 'sample.jsonl'}")


if __name__ == "__main__":
    main()
