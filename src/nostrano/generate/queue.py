"""File-backed work queue with a status per item.

Statuses are appended to a JSONL log, the last line for an item wins. Results
go to a separate JSONL file. An interruption loses at most the requests in
flight; on restart, items marked ``fatto`` or ``scartato`` are skipped and
``errore`` items are retried.
"""

from __future__ import annotations

import threading
from collections import Counter
from pathlib import Path

from nostrano.jsonl import append_jsonl, read_jsonl

DONE = "fatto"
DISCARDED = "scartato"
ERROR = "errore"
FINAL = {DONE, DISCARDED}


class WorkQueue:
    def __init__(self, directory: Path | str):
        directory = Path(directory)
        self.status_path = directory / "status.jsonl"
        self.results_path = directory / "results.jsonl"
        self._lock = threading.Lock()  # appends come from worker threads
        self._status: dict[str, str] = {}
        for row in read_jsonl(self.status_path):
            self._status[row["id"]] = row["status"]

    def pending(self, item_ids: list[str]) -> list[str]:
        """Items not yet in a final state (``da_fare`` or ``errore``), in the given order."""
        return [i for i in item_ids if self._status.get(i) not in FINAL]

    def complete(self, item_id: str, result: dict, status: str = DONE) -> None:
        with self._lock:
            # The result must be on disk before its status says "done": after a power
            # cut an item can be redone, but never marked done without its result.
            append_jsonl(self.results_path, {"id": item_id, **result}, durable=True)
            append_jsonl(self.status_path, {"id": item_id, "status": status})
            self._status[item_id] = status

    def fail(self, item_id: str, error: str) -> None:
        with self._lock:
            append_jsonl(self.status_path, {"id": item_id, "status": ERROR, "error": error[:500]})
            self._status[item_id] = ERROR

    def counts(self) -> Counter:
        return Counter(self._status.values())

    def results(self) -> dict[str, dict]:
        """Latest result per item."""
        return {row["id"]: row for row in read_jsonl(self.results_path)}
