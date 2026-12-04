"""Apply the LLM review of the test to <run_dir>/final/test.

Inputs: the review ratings (results/m3/revisione_test/llm-*.json, Sonnet with prompt R-v1), the
corrections of the items rated "sbagliato" (results/m3/correzioni_llm/fix-*.json, R-fix-v1) and
their second review (verifica-*.json), and the manual verification of a sample of objections
(results/m3/revisione_umana/m3-verifica-*.json).

For A, B, C every test record gets ``revisione``. Records rated "sbagliato" are replaced by their
correction if it exists, is not "irreparabile" and its second review is not "sbagliato"
(original fields kept in ``originale``); otherwise they are dropped. For corrected A/B queries the
negatives and teacher scores were mined for the original query; for corrected C turns the rank
signals refer to the original turns (``segnali_originali``: true).

D records get ``query`` (the text judged). D records of a corrected query must be judged again on
the new text: they are listed in final/test/D_da_rigiudicare.json (judge_decisions.py --rejudge).

The test as written by make_splits is kept in final/test_prima_della_revisione/ and is the input of
every rerun, so this step is idempotent.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from nostrano.jsonl import read_jsonl
from nostrano.run import Run

REVIEWS = Path("results/m3/revisione_test")
FIXES = Path("results/m3/correzioni_llm")
HUMAN = Path("results/m3/revisione_umana")
FIELDS = {"A": ("query", "query_type"), "B": ("query", "reasoning_type", "answer", "rationale"), "C": ("turns",)}


def merged(paths, key: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for path in sorted(paths):
        out.update(json.loads(path.read_text())[key])
    return out


def write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def corrected(ds: str, record: dict, fix: dict) -> dict:
    if ds == "C":
        turns = [{**t, "user": f["user"], "rewrite": f["rewrite"], "answer": f["answer"]}
                 for t, f in zip(record["turns"], fix["turns"])]
        return {**record, "turns": turns}
    return {**record, **{k: fix[k] for k in FIELDS[ds]}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("data/v0"))
    parser.add_argument("--split-dir", type=Path, help="default: <run-dir>/final")
    args = parser.parse_args()
    run = Run.load(args.run_dir)
    final = args.split_dir or run.dir / "final"
    source, target = final / "test_prima_della_revisione", final / "test"
    if not source.exists():
        shutil.copytree(target, source)

    ratings = merged(REVIEWS.glob("llm-*.json"), "valutazioni")
    fixes = merged(FIXES.glob("fix-*.json"), "correzioni")
    second = merged(FIXES.glob("verifica-*.json"), "valutazioni")
    human = merged(HUMAN.glob("m3-verifica-*.json"), "valutazioni")

    stats = {}
    texts = {r["query_id"]: r["query"] for ds in ("A", "B") for r in read_jsonl(run.records / f"{ds}.jsonl")}
    rejudge, dropped = {}, set()
    for ds in ("A", "B", "C"):
        kept, counts = [], Counter()
        for r in read_jsonl(source / f"{ds}.jsonl"):
            rid = r.get("query_id") or r["conv_id"]
            rating = ratings.get(rid)
            if rating is None:
                raise SystemExit(f"{rid}: nessuna revisione (il test è cambiato? rifare la revisione LLM)")
            r = {k: v for k, v in r.items() if k != "rivisto"}
            review = {"revisore": rating["revisore"], "prompt": rating["prompt"], "voto": rating["voto"],
                      "motivi": rating["motivi"], "nota": rating["nota"]}
            if ds == "B" and rating.get("negativi_validi"):
                review["negativi_che_rispondono"] = rating["negativi_validi"]
            if rid in human:
                review["verifica_umana_obiezione"] = human[rid]["voto"]
            if rating["voto"] == "sbagliato":
                fix = fixes.get(rid)
                if fix is None or fix.get("irreparabile") is True or second.get(rid, {}).get("voto", "sbagliato") == "sbagliato":
                    counts["tolti"] += 1
                    dropped.add(rid)
                    continue
                original = {k: r[k] for k in FIELDS[ds]}
                r = corrected(ds, r, fix)
                review.update(corretto=True, correzione=fix["modifica"], voto_dopo_correzione=second[rid]["voto"])
                r["originale"] = original
                if ds == "C":
                    review["segnali_originali"] = True
                else:
                    review["negativi_della_query_originale"] = True
                    rejudge[rid] = r["query"]
                counts["corretti"] += 1
            counts[f"voto_{review.get('voto_dopo_correzione', review['voto'])}"] += 1
            r["revisione"] = review
            kept.append(r)
            if ds != "C":
                texts[rid] = r["query"]
        write(target / f"{ds}.jsonl", kept)
        stats[ds] = {"prima": sum(1 for _ in read_jsonl(source / f"{ds}.jsonl")), "dopo": len(kept), **counts}

    d_all = list(read_jsonl(source / "D.jsonl"))
    d_rows = [{**r, "query": texts[r["query_id"]]} for r in d_all if r["query_id"] not in dropped]
    write(target / "D.jsonl", d_rows)
    to_judge = {qid: text for qid, text in rejudge.items() if any(r["query_id"] == qid for r in d_rows)}
    (target / "D_da_rigiudicare.json").write_text(json.dumps(to_judge, indent=1, ensure_ascii=False))
    stats["D"] = {"prima": len(d_all), "dopo": len(d_rows), "tolti_con_la_query": len(d_all) - len(d_rows),
                  "da_rigiudicare": len(to_judge)}
    (final / "revisione_test.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
