"""Build a staged review page for the test split.

One batch at a time: a seeded, source-stratified sample of test records not reviewed in earlier
batches (``--reviewed`` holds the exported ratings). The page is a standalone HTML file: ratings
are kept in the browser (localStorage) and exported as JSON with a button, so no server or
artifact store is needed. Put the exported files in ``--reviewed``.

Per dataset:
- A/B: the query (B: answer and rationale) on its positive, with the supporting sentence
  highlighted; the 3 hardest negatives can be checked for false negatives (optional).
- C: the three turns (question, rewrite, answer, rank signals) on the two passages.
- D: the query and its 10 candidates with Qwen's labels preselected (relevance 0-3 and
  "contains the answer"); the reviewer confirms or corrects each one.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from nostrano.jsonl import read_jsonl
from nostrano.run import Run

from passage_view import best_sentence, passage_view, sentences

TEMPLATE = Path(__file__).with_name("template_test.html")
DATASETS = ("A", "B", "C", "D")
N_NEGATIVES_SHOWN = 3


def reviewed_ids(directory: Path) -> set[str]:
    """Item ids rated in the exported batches (any verdict)."""
    ids: set[str] = set()
    for path in sorted(directory.glob("*.json")) if directory.exists() else []:
        data = json.loads(path.read_text(encoding="utf-8"))
        ids.update(i for i, r in data.get("valutazioni", {}).items() if r.get("voto"))
    return ids


def query_item(record: dict, dataset: str, corpus: dict) -> dict:
    clue = record["query"] + " " + (record.get("answer") or "")
    item = {"id": record["query_id"], "dataset": dataset, "query": record["query"],
            "type": record.get("query_type") or record.get("reasoning_type"),
            "passages": [passage_view(corpus[record["positive"]], [clue])],
            "negatives": [passage_view(corpus[pid], [clue]) for pid in record["negatives"][:N_NEGATIVES_SHOWN]]}
    if dataset == "B":
        item.update(answer=record.get("answer"), rationale=record.get("rationale"))
    return item


def conversation_item(record: dict, corpus: dict) -> dict:
    views = []
    for pid in record["passages"]:
        clues = [t["answer"] + " " + t["rewrite"] for t in record["turns"] if t["gold_passage"] == pid]
        views.append(passage_view(corpus[pid], clues))
    turns = [{**t, "passage_index": record["passages"].index(t["gold_passage"])} for t in record["turns"]]
    return {"id": record["conv_id"], "dataset": "C", "turns": turns, "passages": views}


def decision_item(record: dict, query: dict, corpus: dict) -> dict:
    decisions = record["decisions"]
    candidates = []
    for pid in record["candidates"]:
        dist = decisions["pertinenza"][pid]
        view = passage_view(corpus[pid], [query["query"]])
        view.update(is_positive=pid == query["positive"], pertinenza=dist,
                    pertinenza_qwen=int(max(dist, key=dist.get)) if dist else None,
                    contiene=decisions["contiene_risposta"][pid])
        candidates.append(view)
    # "D:" prefix: the same query can also be an A/B test item, and ratings are keyed by item id
    return {"id": f"D:{record['query_id']}", "query_id": record["query_id"], "dataset": "D", "query": query["query"],
            "type": query.get("query_type") or query.get("reasoning_type"), "candidates": candidates}


def stratified_sample(records: list[dict], n: int, source_of, seed: str) -> list[dict]:
    """Half from each source when possible; sorted input, so the sample depends only on the seed."""
    rng = random.Random(seed)
    by_source: dict[str, list[dict]] = {}
    for r in records:
        by_source.setdefault(source_of(r), []).append(r)
    picked = []
    for i, source in enumerate(sorted(by_source)):
        want = n // len(by_source) + (1 if i < n % len(by_source) else 0)
        pool = by_source[source]
        picked += rng.sample(pool, min(want, len(pool)))
    return picked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("data/v0"))
    parser.add_argument("--split-dir", type=Path, help="default: <run-dir>/final")
    parser.add_argument("--batch", required=True, help="e.g. m3-test-g1")
    parser.add_argument("--n", type=int, nargs=4, default=[40, 40, 30, 10], metavar=("A", "B", "C", "D"))
    parser.add_argument("--reviewed", type=Path, default=Path("results/m3/revisione_test"))
    parser.add_argument("--out", type=Path, help="default: results/m3/<batch>.html")
    parser.add_argument("--ids", type=Path, help="JSON list of item ids: build the page from exactly these (audit)")
    parser.add_argument("--objections", type=Path, help="verification mode: JSON {item id: rating of the LLM reviewer}")
    args = parser.parse_args()

    run = Run.load(args.run_dir)
    test_dir = (args.split_dir or run.dir / "final") / "test"
    corpus = {p["passage_id"]: p for p in read_jsonl(run.corpus)}
    source = lambda pid: corpus[pid]["source"]  # noqa: E731
    done = reviewed_ids(args.reviewed)
    test = {ds: sorted(read_jsonl(test_dir / f"{ds}.jsonl"), key=lambda r: r.get("query_id") or r["conv_id"])
            for ds in DATASETS if (test_dir / f"{ds}.jsonl").exists()}
    queries = {r["query_id"]: r for ds in ("A", "B") for r in read_jsonl(run.records / f"{ds}.jsonl")}

    items = []
    wanted = set(json.loads(args.ids.read_text())) if args.ids else None
    for ds, n in zip(DATASETS, args.n):
        if wanted is not None:
            prefix = "D:" if ds == "D" else ""
            for r in test.get(ds, []):
                if prefix + (r.get("query_id") or r.get("conv_id")) in wanted:
                    items.append(decision_item(r, queries[r["query_id"]], corpus) if ds == "D" else
                                 conversation_item(r, corpus) if ds == "C" else query_item(r, ds, corpus))
            continue
        prefix = "D:" if ds == "D" else ""
        todo = [r for r in test.get(ds, []) if prefix + (r.get("query_id") or r.get("conv_id")) not in done]
        if ds == "D":
            todo = [r for r in todo if "decisions" in r]  # judgments may still be running
        key = {"C": lambda r: source(r["passages"][0]), "D": lambda r: source(queries[r["query_id"]]["positive"])}.get(
            ds, lambda r: source(r["positive"]))
        for r in stratified_sample(todo, n, key, f"{args.batch}:{ds}"):
            if ds == "C":
                items.append(conversation_item(r, corpus))
            elif ds == "D":
                items.append(decision_item(r, queries[r["query_id"]], corpus))
            else:
                items.append(query_item(r, ds, corpus))
    random.Random(args.batch).shuffle(items)
    mode = None
    if args.objections:
        mode = "verifica"
        objections = json.loads(args.objections.read_text())
        for item in items:
            item["objection"] = {k: objections[item["id"]].get(k) for k in ("voto", "motivi", "nota")}

    out = args.out or Path("results/m3") / f"{args.batch}.html"
    totals = {ds: len(rows) for ds, rows in test.items()}
    payload = json.dumps({"batch": args.batch, "mode": mode, "totals": totals, "reviewed_before": len(done), "items": items},
                         ensure_ascii=False).replace("</", "<\\/")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(TEMPLATE.read_text(encoding="utf-8").replace("__REVIEW_DATA__", payload), encoding="utf-8")
    counts = {ds: sum(i["dataset"] == ds for i in items) for ds in DATASETS}
    print(f"{out}: {counts} (test: {totals}; già rivisti: {len(done)})")


if __name__ == "__main__":
    main()
