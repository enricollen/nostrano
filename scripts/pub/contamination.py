"""Contamination check before publication: how much of each benchmark is already in our data.

Word 13-grams (lowercased, letters and digits only) of every benchmark document are looked up in the
13-grams of our corpus (data/corpus/corpus.jsonl, which trains every model through A and B); word
8-grams of every benchmark query in those of our train queries (A, B, C rewrites). A document counts
as contaminated when at least half of its 13-grams are in our corpus; a query is affected when one of
its relevant documents is contaminated or it shares an 8-gram with our queries. Writes
results/contaminazione.json (per benchmark: counts, share of affected queries, the affected ids).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "m5"))
from bootstrap import nanobeir  # noqa: E402

from nostrano.eval.benchmarks import BENCHMARKS  # noqa: E402
from nostrano.train.small_embedding import read_jsonl  # noqa: E402

WORD = re.compile(r"\w+")
DOC_N, QUERY_N, DOC_SHARE = 13, 8, 0.5


def grams(text: str, n: int) -> set[int]:
    w = WORD.findall(text.lower())
    return {hash(tuple(w[i:i + n])) for i in range(len(w) - n + 1)}


def main() -> None:
    run = Path("data/v0")
    ours_docs: set[int] = set()
    for p in read_jsonl(run.parent / "corpus/corpus.jsonl"):
        ours_docs |= grams(p["text"], DOC_N)
    ours_q: set[int] = set()
    for ds in ("A", "B"):
        for r in read_jsonl(run / "final/train" / f"{ds}.jsonl"):
            ours_q |= grams(r["query"], QUERY_N)
    for r in read_jsonl(run / "final/train/C.jsonl"):
        for t in r["turns"]:
            ours_q |= grams(t["user"], QUERY_N) | grams(t["rewrite"], QUERY_N)
    print("13-grammi del corpus", len(ours_docs), "| 8-grammi delle query", len(ours_q), flush=True)
    benches = {"NanoBEIR-it": nanobeir(), **{name: {name: load()} for name, load in BENCHMARKS.items()}}
    out = {"soglie": {"ngramma_documenti": DOC_N, "ngramma_query": QUERY_N, "quota_documento": DOC_SHARE}}
    for bench, sets in benches.items():
        docs_hit, docs_any, docs_total, queries_hit, queries_total, ids = 0, 0, 0, 0, 0, {}
        for name, (queries, corpus, relevant) in sets.items():
            bad_docs = set()
            for d, text in corpus.items():
                g = grams(text, DOC_N)
                if not g:
                    continue
                share = len(g & ours_docs) / len(g)
                docs_total += 1
                docs_any += share > 0
                if share >= DOC_SHARE:
                    bad_docs.add(d)
            docs_hit += len(bad_docs)
            bad_q = [q for q in queries if relevant.get(q, set()) & bad_docs or grams(queries[q], QUERY_N) & ours_q]
            queries_hit += len(bad_q)
            queries_total += len(queries)
            ids[name] = sorted(bad_q)
        out[bench] = {"documenti": docs_total, "documenti_con_qualche_sovrapposizione": docs_any,
                      "documenti_contaminati": docs_hit, "query": queries_total, "query_toccate": queries_hit,
                      "quota_query_toccate": round(queries_hit / queries_total, 4), "query_toccate_id": ids}
        print(bench, {k: v for k, v in out[bench].items() if k != "query_toccate_id"}, flush=True)
    Path("results/contaminazione.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
