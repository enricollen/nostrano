"""Lay out a finished run for publication, one subset per license.

Reads <run_dir>/final/{train,dev,test}/{A,B,C,D}.jsonl and the run's corpus; writes
<run_dir>/publish/{wiki,normattiva}/{train,dev,test}/{A,B,C,D}.jsonl and
<run_dir>/publish/{wiki,normattiva}/corpus.jsonl, matching the ``configs`` of the dataset card.

A record goes to the subset of its positive (C: of its passages; D: of its query's positive).
Records refer to passages by id only, and the hard negatives can come from the other subset:
the counts of such cross-subset references are printed, and the card says that using the
negatives needs both corpora. CPU only, deterministic: rerun freely.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from nostrano.jsonl import read_jsonl
from nostrano.run import Run

SPLITS = ("train", "dev", "test")
DATASETS = ("A", "B", "C", "D")
SUBSET_OF_SOURCE = {"wiki": "wiki", "normattiva": "normattiva"}


def subset_of(passage_id: str) -> str:
    return SUBSET_OF_SOURCE[passage_id.split(":", 1)[0]]


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("data/v0"))
    parser.add_argument("--split-dir", type=Path, help="default: <run-dir>/final")
    parser.add_argument("--out", type=Path, help="default: <run-dir>/publish")
    args = parser.parse_args()
    run = Run.load(args.run_dir)
    split_dir = args.split_dir or run.dir / "final"
    out = args.out or run.dir / "publish"

    positive = {}
    for split in SPLITS:
        for ds in ("A", "B"):
            path = split_dir / split / f"{ds}.jsonl"
            if path.exists():
                positive.update({r["query_id"]: r["positive"] for r in read_jsonl(path)})
    home = {
        "A": lambda r: subset_of(r["positive"]), "B": lambda r: subset_of(r["positive"]),
        "C": lambda r: subset_of(r["passages"][0]), "D": lambda r: subset_of(positive[r["query_id"]]),
    }

    stats: dict = defaultdict(lambda: defaultdict(dict))
    cross = Counter()
    for split in SPLITS:
        for ds in DATASETS:
            path = split_dir / split / f"{ds}.jsonl"
            if not path.exists():
                continue
            rows = list(read_jsonl(path))
            by_subset = defaultdict(list)
            for r in rows:
                subset = home[ds](r)
                by_subset[subset].append(r)
                ids = r.get("negatives", []) + r.get("positives_extra", []) + r.get("candidates", [])
                cross[subset] += sum(subset_of(pid) != subset for pid in ids)
            for subset in sorted(set(SUBSET_OF_SOURCE.values())):
                write(out / subset / split / f"{ds}.jsonl", by_subset[subset])
                stats[subset][split][ds] = len(by_subset[subset])

    corpus = defaultdict(list)
    for p in read_jsonl(run.corpus):
        corpus[subset_of(p["passage_id"])].append(p)
    for subset, rows in corpus.items():
        write(out / subset / "corpus.jsonl", rows)
        stats[subset]["corpus"] = len(rows)
        stats[subset]["licenze"] = dict(Counter(p["license"] for p in rows))
    summary = {"sottoinsiemi": stats, "riferimenti_ad_altro_sottoinsieme": dict(cross)}
    (out / "pubblicazione.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
