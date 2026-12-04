"""Collect the exported test-review ratings and measure quality.

Reads every ``<batch>.json`` exported by the review pages (``build_test_review.py``) in
``--reviewed``; when an item was rated more than once, the latest rating wins. Writes a JSON
summary (``--out``) and prints it:

- A, B, C: verdicts, error rate with a 95% Wilson interval, reasons, negatives marked as
  answering (false negatives found by hand);
- D: agreement of Qwen's labels with the reviewer's (relevance: exact and within one grade;
  "contains the answer": accuracy and expected calibration error of P(yes)).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from nostrano.jsonl import read_jsonl
from nostrano.run import Run


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)


def expected_calibration_error(probs: list[float], labels: list[bool], bins: int = 10) -> float:
    total, ece = len(probs), 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(probs) if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        if idx:
            confidence = sum(probs[i] for i in idx) / len(idx)
            accuracy = sum(labels[i] for i in idx) / len(idx)
            ece += len(idx) / total * abs(confidence - accuracy)
    return round(ece, 4)


def load_ratings(directory: Path) -> dict[str, dict]:
    ratings: dict[str, dict] = {}
    for path in sorted(directory.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for item_id, r in data.get("valutazioni", {}).items():
            if r.get("voto") and r.get("aggiornato", "") >= ratings.get(item_id, {}).get("aggiornato", ""):
                ratings[item_id] = {**r, "lotto": data.get("batch")}
    return ratings


def summarize_queries(rated: list[dict]) -> dict:
    votes = Counter(r["voto"] for r in rated)
    wrong = votes["sbagliato"]
    return {"valutati": len(rated), "voti": dict(votes),
            "quota_sbagliati": round(wrong / len(rated), 4) if rated else None,
            "ic95_sbagliati": wilson(wrong, len(rated)),
            "motivi": dict(Counter(m for r in rated for m in r.get("motivi", [])).most_common()),
            "negativi_che_rispondono": sum(len(r.get("negativi_validi", [])) for r in rated),
            "query_con_negativi_che_rispondono": sum(bool(r.get("negativi_validi")) for r in rated)}


def summarize_decisions(rated: dict[str, dict], d_records: dict[str, dict]) -> dict:
    exact = within_one = n = 0
    p_yes, human_yes = [], []
    for item_id, r in rated.items():
        if r["voto"] != "confermato":
            continue
        decisions = d_records[item_id.removeprefix("D:")]["decisions"]
        for pid, human in r["giudizi"].items():
            dist = decisions["pertinenza"][pid]
            qwen_grade = int(max(dist, key=dist.get))
            n += 1
            exact += qwen_grade == human["pertinenza"]
            within_one += abs(qwen_grade - human["pertinenza"]) <= 1
            p_yes.append(decisions["contiene_risposta"][pid])
            human_yes.append(bool(human["contiene"]))
    correct_yes = sum((p >= 0.5) == y for p, y in zip(p_yes, human_yes))
    return {"query_confermate": sum(r["voto"] == "confermato" for r in rated.values()),
            "query_scartate": sum(r["voto"] == "sbagliato" for r in rated.values()),
            "etichette_cambiate": sum(r.get("modificati", 0) for r in rated.values()),
            "candidati": n,
            "pertinenza_esatta": round(exact / n, 4) if n else None,
            "pertinenza_entro_un_grado": round(within_one / n, 4) if n else None,
            "contiene_accuratezza": round(correct_yes / n, 4) if n else None,
            "contiene_ece": expected_calibration_error(p_yes, human_yes) if n else None,
            "nota": "le etichette di Qwen erano preselezionate nella pagina: l'accordo può essere sovrastimato"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("data/v0"))
    parser.add_argument("--split-dir", type=Path, help="default: <run-dir>/final")
    parser.add_argument("--reviewed", type=Path, default=Path("results/m3/revisione_test"))
    parser.add_argument("--out", type=Path, default=Path("results/m3/revisione_test.json"))
    args = parser.parse_args()

    run = Run.load(args.run_dir)
    test_dir = (args.split_dir or run.dir / "final") / "test"
    ratings = load_ratings(args.reviewed)
    by_ds = {ds: {i: r for i, r in ratings.items() if r.get("dataset") == ds} for ds in "ABCD"}
    totals = {ds: sum(1 for _ in read_jsonl(test_dir / f"{ds}.jsonl")) for ds in "ABCD"
              if (test_dir / f"{ds}.jsonl").exists()}
    # Pages may be built on a provisional split: ratings of items no longer in the test are reported.
    test_ids = {("D:" if ds == "D" else "") + (r.get("query_id") or r["conv_id"])
                for ds in totals for r in read_jsonl(test_dir / f"{ds}.jsonl")}
    outside = sorted(i for i in ratings if i not in test_ids)
    ratings = {i: r for i, r in ratings.items() if i in test_ids}
    by_ds = {ds: {i: r for i, r in ratings.items() if r.get("dataset") == ds} for ds in "ABCD"}
    summary = {"lotti": sorted({r["lotto"] for r in ratings.values()}), "test": totals,
               "valutazioni_fuori_dal_test": outside}
    for ds in "ABC":
        summary[ds] = summarize_queries(list(by_ds[ds].values()))
    d_records = {r["query_id"]: r for r in read_jsonl(test_dir / "D.jsonl")} if "D" in totals else {}
    summary["D"] = summarize_decisions(by_ds["D"], d_records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
