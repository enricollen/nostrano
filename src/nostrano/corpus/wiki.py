"""Italian Wikipedia: sample articles and keep their prose paragraphs."""

from __future__ import annotations

import random
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

MIN_PROSE_WORDS = 12
# Year pages ("526", "37 a.C."), lists and disambiguation pages carry little prose.
_SKIP_TITLE = re.compile(r"^(\d+( a\.C\.)?|Anni \d+.*|Elenco .*|Lista .*|Liste .*|.*\(disambigua\))$")
_PROSE_END = re.compile(r"[.!?;:»”\")]$")


@dataclass
class WikiDoc:
    doc_id: str
    title: str
    url: str
    paragraphs: list[str]


def prose_paragraphs(text: str) -> list[str]:
    """Lines that look like running text, not headings, list items or link sections."""
    return [line.strip() for line in text.split("\n")
            if len(line.split()) >= MIN_PROSE_WORDS and _PROSE_END.search(line.strip())]


def iter_sampled_docs(parquet_dir: Path, n_docs: int, seed: int) -> Iterator[WikiDoc]:
    """A uniform random sample of ``n_docs`` articles across all parquet files."""
    files = sorted(parquet_dir.glob("*.parquet"))
    sizes = [pq.ParquetFile(f).metadata.num_rows for f in files]
    total = sum(sizes)
    rng = random.Random(seed)
    chosen = sorted(rng.sample(range(total), n_docs))

    offset, cursor = 0, 0
    for file, size in zip(files, sizes):
        local = []
        while cursor < len(chosen) and chosen[cursor] < offset + size:
            local.append(chosen[cursor] - offset)
            cursor += 1
        offset += size
        if not local:
            continue
        table = pq.read_table(file, columns=["id", "url", "title", "text"]).take(local)
        for row in table.to_pylist():
            if _SKIP_TITLE.match(row["title"]):
                continue
            yield WikiDoc(f"wiki:{row['id']}", row["title"], row["url"], prose_paragraphs(row["text"]))
