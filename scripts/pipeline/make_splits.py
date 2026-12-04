"""Split the kept A, B, C, D records of a run by document.

Writes <run_dir>/final/{train,dev,test}/{A,B,C,D}.jsonl and <run_dir>/final/splits.json
(counts per split and dataset). Deterministic and CPU only: rerun freely.

The whole test is reviewed afterwards (by an LLM, with a human check; apply_test_review.py).

A/B queries flagged ``pochi_negativi`` (likely ambiguous: several passages answer) and their
D records never enter the test split: with a single positive, a model retrieving another valid
passage would be penalized (D-MERIT). They do not count toward the test targets;
if their document falls in test they are dropped (moving them would leak the document).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from nostrano.jsonl import read_jsonl
from nostrano.run import Run
from nostrano.splits.documents import DATASETS, assign_splits, doc_of

SEED = "it-ir-data-v0"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("data/v0"))
    args = parser.parse_args()
    run = Run.load(args.run_dir)

    records = {ds: list(read_jsonl(run.records / f"{ds}.jsonl")) for ds in DATASETS
               if (run.records / f"{ds}.jsonl").exists()}
    positive = {r["query_id"]: r["positive"] for ds in ("A", "B") for r in records.get(ds, [])}
    doc = {
        "A": lambda r: doc_of(r["positive"]),
        "B": lambda r: doc_of(r["positive"]),
        "C": lambda r: doc_of(r["passages"][0]),
        "D": lambda r: doc_of(positive[r["query_id"]]),
    }

    ambiguous = {r["query_id"] for ds in ("A", "B") for r in records.get(ds, []) if r.get("pochi_negativi")}

    def test_eligible(ds: str, r: dict) -> bool:
        return ds == "C" or r["query_id"] not in ambiguous

    # Only test-eligible records drive the split targets; a document without any goes to train.
    counts: dict[str, Counter] = defaultdict(Counter)
    for ds, rows in records.items():
        for r in rows:
            if test_eligible(ds, r):
                counts[doc[ds](r)][ds] += 1
    split_of = defaultdict(lambda: "train", assign_splits(counts, SEED))

    def split_of_record(ds: str, r: dict) -> str | None:
        split = split_of[doc[ds](r)]
        if split == "test" and not test_eligible(ds, r):
            return None  # dropped: moving it would leak its document
        return split

    out_dir = run.dir / "final"
    stats: dict[str, dict[str, int]] = defaultdict(dict)
    for split in ("train", "dev", "test"):
        (out_dir / split).mkdir(parents=True, exist_ok=True)
        for ds, rows in records.items():
            kept = [r for r in rows if split_of_record(ds, r) == split]
            with open(out_dir / split / f"{ds}.jsonl", "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
            stats[split][ds] = len(kept)
    stats["documenti"] = dict(Counter(split_of.values()))
    stats["esclusi_dal_test"] = {ds: sum(split_of[doc[ds](r)] == "test" and not test_eligible(ds, r) for r in rows)
                                 for ds, rows in records.items()}
    (out_dir / "splits.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
