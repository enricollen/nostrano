"""Apply the filters and write the A, B, C records of a run, plus the filter report.

Inputs: generation, faithfulness judgments, retrieval and reranker outputs.
Outputs: <run_dir>/records/{A,B,C}.jsonl (kept, spec format), {A,B,C}_scartati.jsonl
(with the failed filters), and the filter report (--report). Pure CPU, cheap: rerun freely.

Teacher: with a cascade (``teacher`` in run.json, v0) the second-stage model's raw logits,
false negatives dropped by logit margin; otherwise the single reranker's scores (pilot).
Rejected queries were never reranked, so they carry no negatives.

Cascade only: queries left with fewer than ``few_negatives`` negatives are flagged
``pochi_negativi``; once relabel_false_negatives.py has judged their dropped candidates, those
that answer become ``positives_extra`` and the others go back among the negatives.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from nostrano.filters.queries import faithfulness_scores, query_checks
from nostrano.filters.rules import (Thresholds, check_conversation, turn_signals, select_negatives, select_negatives_by_margin,
                                teacher_coherent, relabeled)
from nostrano.generate.outputs import iter_queries, iter_turns
from nostrano.generate.queue import WorkQueue
from nostrano.jsonl import read_jsonl
from nostrano.mine.models import RERANKERS
from nostrano.mine.retrieval import RERANKER
from nostrano.run import Run
from nostrano.schemas import ConversationRecord, ReasoningRecord, RetrievalRecord


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def summarize(checks: list[dict[str, bool]]) -> dict:
    total = len(checks)
    fails = Counter(name for c in checks for name, ok in c.items() if not ok)
    kept = sum(all(c.values()) for c in checks)
    return {"totale": total, "tenuti": kept, "quota_tenuti": round(kept / total, 3) if total else 0,
            "scarti_per_filtro": {k: {"n": v, "quota": round(v / total, 3)} for k, v in fails.most_common()}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("data/pilot"))
    parser.add_argument("--report", type=Path, default=Path("results/m2/filtri.json"))
    parser.add_argument("--conv-prompt", help="override run.json (prompt trials)")
    args = parser.parse_args()
    t = Thresholds()

    run = Run.load(args.run_dir)
    corpus = {p["passage_id"]: p for p in read_jsonl(run.corpus)}
    gen = WorkQueue(run.gen_queue("questions")).results()
    queries = list(iter_queries(gen))
    faithful = faithfulness_scores(run)
    top = {r["key"]: r["top"] for r in read_jsonl(run.query_retrieval)}
    all_checks = query_checks(queries, {pid: p["text"] for pid, p in corpus.items()}, top, faithful, t)
    rerank = WorkQueue(run.rerank_queue).results()
    teacher = WorkQueue(run.teacher_queue).results() if run.teacher else None
    teacher_repo = RERANKERS[run.teacher].repo if run.teacher else RERANKER.repo
    relabel = WorkQueue(run.relabel_queue).results() if run.teacher else {}
    n_negatives = Counter()
    relabel_stats = Counter()

    kept, rejected, checks_by_ds = defaultdict(list), defaultdict(list), defaultdict(list)
    for q in queries:
        qid = q["query_id"]
        passage = corpus[q["positive"]]
        checks = dict(all_checks[qid])
        scores = teacher if teacher is not None else rerank
        if all(checks.values()):
            # Kept by the cheap filters: mine.py must have scored it (a missing score is a bug or an unfinished run).
            checks["punteggi_teacher"] = qid in scores
        if t.teacher_coherence and qid in rerank:
            checks["coerenza_teacher"] = teacher_coherent(rerank[qid], t)
        checks_by_ds[q["dataset"]].append(checks)
        record = {"query_id": qid, "query": q["query"], "persona": q["persona"], "positive": q["positive"],
                  "gen": q["gen"], "license": passage["license"]}
        if qid in scores:
            if teacher is not None:
                negatives, neg_scores = select_negatives_by_margin(teacher[qid], t)
                positive_score = teacher[qid]["positive_logit"]
                few = len(negatives) < t.few_negatives
                record["pochi_negativi"] = few
                if few and qid in relabel:
                    extra, extra_scores, not_false = relabeled(teacher[qid], relabel[qid], q.get("query_type"), t)
                    negatives, neg_scores = select_negatives_by_margin(teacher[qid], t, not_false)
                    record["positives_extra"] = extra
                    relabel_stats.update(query_rietichettate=1, positivi_extra=len(extra), tornati_negativi=len(not_false))
            else:
                negatives, neg_scores = select_negatives(rerank[qid], t)
                positive_score = rerank[qid]["positive_score"]
            record.update(negatives=negatives, teacher={"model": teacher_repo, "scores": [positive_score, *neg_scores]})
            if record.get("positives_extra"):
                record["teacher"]["scores_positives_extra"] = extra_scores
        if q["dataset"] == "A":
            record["query_type"] = q["query_type"]
            RetrievalRecord.model_validate(record)
        else:
            record.update(reasoning_type=q["reasoning_type"], rationale=q["rationale"], answer=q["answer"])
            ReasoningRecord.model_validate(record)
        if all(checks.values()):
            kept[q["dataset"]].append(record)
            n_negatives[len(record["negatives"])] += 1
            if record.get("pochi_negativi"):
                relabel_stats[f"pochi_negativi_{q['dataset']}"] += 1
                relabel_stats["ancora_pochi_negativi"] += len(record["negatives"]) < t.few_negatives
        else:
            rejected[q["dataset"]].append({**record, "filtri_falliti": [k for k, ok in checks.items() if not ok],
                                           "p_fedelta": faithful.get(qid)})

    pairs = {p["pair_id"]: p for p in read_jsonl(run.pairs)}
    conv_results = WorkQueue(run.gen_queue("conversations", args.conv_prompt)).results()
    turn_top = {r["key"]: r["top"] for r in read_jsonl(run.turn_retrieval(args.conv_prompt))}
    turns_by_conv = defaultdict(list)
    for turn in iter_turns(conv_results, pairs):
        turns_by_conv[turn["conv_id"]].append(turn)
    for conv_id, turns in turns_by_conv.items():
        pair = pairs[conv_id.removeprefix("C:")]
        checks = check_conversation(turns, turn_top, t)
        checks_by_ds["C"].append(checks)
        record = {
            "conv_id": conv_id, "passages": pair["passages"], "persona": turns[0]["persona"],
            "turns": [{**{k: turn[k] for k in ("user", "rewrite", "answer", "gold_passage")},
                       "segnali": turn_signals(turn, turn_top)} for turn in turns],
            "gen": turns[0]["gen"], "license": corpus[pair["passages"][0]]["license"],
        }
        ConversationRecord.model_validate(record)
        if all(checks.values()):
            kept["C"].append(record)
        else:
            rejected["C"].append({**record, "filtri_falliti": [k for k, ok in checks.items() if not ok]})

    records_dir = run.records
    for ds in ("A", "B", "C"):
        write(records_dir / f"{ds}.jsonl", kept[ds])
        write(records_dir / f"{ds}_scartati.jsonl", rejected[ds])
    report = {
        "soglie": t.__dict__,
        "generazione": {"passaggi": len(gen), "scartati_dal_modello": sum(not r["output"]["rispondibile"] for r in gen.values()),
                        "conversazioni": len(conv_results)},
        "teacher": {"modello": teacher_repo, "cascata": run.teacher is not None,
                    "record_per_numero_di_negativi": dict(sorted(n_negatives.items())),
                    "rietichettatura": dict(sorted(relabel_stats.items()))},
        **{ds: summarize(checks_by_ds[ds]) for ds in ("A", "B", "C")},
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
