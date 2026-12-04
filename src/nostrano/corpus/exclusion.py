"""Documents used by evaluation benchmarks, to be kept out of our corpus."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pyarrow.parquet as pq

from nostrano.corpus.dedup import NearDuplicateIndex

# Akoma Ntoso act types in JuriFindIT issued by the State, i.e. present in Normattiva.
_STATE_ACT_TYPES = {"constitution", "law", "dlgs", "dl", "decree", "rd", "dpr"}


def jurifindit_act_keys(corpus_parquet: Path) -> set[tuple[str, int | None]]:
    """``(date, number)`` of Italian State acts in JuriFindIT. Number is None when not numeric."""
    names = set(pq.read_table(corpus_parquet, columns=["file_name"]).column(0).to_pylist())
    keys = set()
    for name in names:
        parts = name.split("§")  # §akn§it§act§dlgs§STATO_ITALIANO§2023-03-31§0036§ITA
        if len(parts) < 9 or parts[2] != "it" or parts[4] not in _STATE_ACT_TYPES:
            continue
        number = int(parts[7]) if parts[7].isdigit() else None
        keys.add((parts[6], number))
    return keys


def is_jurifindit_act(date: str, number: str, keys: set[tuple[str, int | None]]) -> bool:
    num = int(number) if number.isdigit() else None
    return (date, num) in keys or (date, None) in keys


def mldr_index(corpus_jsonl_gz: Path, prefix_words: int = 300) -> NearDuplicateIndex:
    """Near-duplicate index over the opening of each MLDR-it document (Wikipedia articles)."""
    index = NearDuplicateIndex(threshold=0.5)
    with gzip.open(corpus_jsonl_gz, "rt", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            index.add(doc["docid"], " ".join(doc["text"].split()[:prefix_words]))
    return index
