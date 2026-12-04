"""Document-level train/dev/test splits shared by the four datasets.

All passages of a document end up in the same split, in every dataset, so no test
text is seen in training, not even through another dataset. Documents are taken in
a seeded hash order: test first, until every dataset has at least its share and
its minimum; then dev, until every dataset has its share; the rest is train.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter

DATASETS = ("A", "B", "C", "D")
TEST_SHARE = DEV_SHARE = 0.03
TEST_MINIMUM = {"A": 500, "B": 300, "C": 200, "D": 300}


def doc_of(passage_id: str) -> str:
    return passage_id.rsplit(":p", 1)[0]


def _order(doc_id: str, seed: str) -> str:
    return hashlib.sha1(f"{seed}:{doc_id}".encode()).hexdigest()


def assign_splits(counts: dict[str, Counter], seed: str) -> dict[str, str]:
    """``counts[doc][dataset]`` = records of that dataset in that document -> ``{doc: split}``."""
    totals = Counter()
    for c in counts.values():
        totals.update(c)
    targets = {
        "test": {ds: max(math.ceil(TEST_SHARE * totals[ds]), TEST_MINIMUM.get(ds, 0)) for ds in totals},
        "dev": {ds: math.ceil(DEV_SHARE * totals[ds]) for ds in totals},
    }
    splits: dict[str, str] = {}
    filled = {"test": Counter(), "dev": Counter()}
    for doc in sorted(counts, key=lambda d: _order(d, seed)):
        for split in ("test", "dev"):
            missing = [ds for ds, want in targets[split].items() if filled[split][ds] < want]
            # A document joins a held-out split only if it brings records that split still needs.
            if missing and any(counts[doc][ds] for ds in missing):
                splits[doc] = split
                filled[split].update(counts[doc])
                break
        else:
            splits[doc] = "train"
    return splits
