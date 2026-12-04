"""Small helpers for JSONL files: append-only writes, tolerant reads.

Appending one line per record and flushing makes every script resumable: on
restart we read what is already there and skip it. A truncated last line (from
a crash mid-write) is ignored.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path


def read_jsonl(path: Path | str) -> Iterator[dict]:
    path = Path(path)
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue  # partial line left by an interruption


def append_jsonl(path: Path | str, record: dict, durable: bool = False) -> None:
    """Append one record. ``durable`` also forces it to disk (fsync), so it survives
    a power cut before anything written after it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        if durable:
            os.fsync(f.fileno())
