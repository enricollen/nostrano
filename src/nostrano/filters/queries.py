"""Filters of the A/B queries of a run that need no reranker.

Shared by mine.py (the reranker scores only the queries that pass) and build_records.py,
so both steps see the same kept queries. Deterministic: same inputs, same order, same result.
"""

from __future__ import annotations

from nostrano.corpus.dedup import NearDuplicateIndex
from nostrano.filters.rules import Thresholds, check_query
from nostrano.generate.queue import WorkQueue
from nostrano.run import Run


def faithfulness_scores(run: Run) -> dict[str, float]:
    """P("sì") of the faithfulness judge per query id."""
    scores: dict[str, float] = {}
    for row in WorkQueue(run.faithfulness_queue).results().values():
        scores.update({qid: s["p_yes"] for qid, s in row["scores"].items()})
    return scores


def query_checks(queries: list[dict], passages: dict[str, str], top: dict[str, list[str]],
                 faithful: dict[str, float], t: Thresholds) -> dict[str, dict[str, bool]]:
    """Pass/fail per filter for every query, in the given order (the first of near duplicates wins)."""
    dedup = NearDuplicateIndex(threshold=0.8, shingle=2)
    checks = {}
    for q in queries:
        c = check_query(q, passages[q["positive"]], top[q["query_id"]], faithful.get(q["query_id"]), t)
        c["duplicati"] = dedup.add(q["query_id"], q["query"])
        checks[q["query_id"]] = c
    return checks
