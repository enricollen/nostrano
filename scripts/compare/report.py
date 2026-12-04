"""Teacher selection benchmark, step 5: metrics and report.

Reference: Qwen 27B relevance (expected grade 0-3) and P(contains the answer) for each
sampled pair. For each reranker:
- nDCG@10 and Spearman against the expected grade (per query, averaged);
- positive ranked first;
- false negatives (non-positive with P(contains) >= 0.5, question queries only):
  AUC of logit - logit(positive), precision/recall of the 95% rule of section 6;
- the 10 negatives that mining would keep: share that are false negatives, mean grade;
- speed (pairs/s, peak VRAM) and hours for all v0 queries x 51 candidates.
Embedders: recall@20/100 and MRR@10 of the positive (dense alone and hybrid).
Writes results/compare/metriche.json and results/compare/rapporto.md. CPU only.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from nostrano.generate.outputs import iter_queries
from nostrano.generate.queue import WorkQueue
from nostrano.jsonl import read_jsonl
from nostrano.mine.models import EMBEDDERS, RERANKERS
from nostrano.run import Run
from judge_reference import reference_queue  # same directory

OUT = Path("data/compare")
RESULTS = Path("results/compare")
FN_THRESHOLD = 0.5
RULE = 0.95  # section 6: a candidate >= 95% of the positive's score is a probable false negative
KEEP = 10
N_CANDIDATES_V0 = 51
KEYWORD = "ricerca_per_parole_chiave"


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def expected_grade(dist: dict[str, float]) -> float:
    return sum(int(g) * p for g, p in dist.items())


def ndcg_at(scores: np.ndarray, gains: np.ndarray, k: int = 10) -> float:
    discount = 1 / np.log2(np.arange(2, k + 2))
    dcg = (gains[np.argsort(-scores, kind="stable")][:k] * discount[:min(k, len(gains))]).sum()
    ideal = (np.sort(gains)[::-1][:k] * discount[:min(k, len(gains))]).sum()
    return float(dcg / ideal) if ideal else float("nan")


def auc(scores: list[float], labels: list[bool]) -> float:
    pos = sum(labels)
    neg = len(labels) - pos
    if not pos or not neg:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[np.asarray(labels)].sum() - pos * (pos + 1) / 2) / (pos * neg))


def reranker_metrics(rows: list[dict], reference: dict, logits: dict[str, list[float]]) -> dict:
    ndcg, rho, top1 = [], [], []
    fn_scores, fn_labels, flagged, kept_fn, kept_grade = [], [], [], [], []
    for r in rows:
        if r["query_id"] not in logits or r["query_id"] not in reference:
            continue
        judg = reference[r["query_id"]]
        cands = r["candidates"]
        s = np.asarray(logits[r["query_id"]])
        g = np.asarray([expected_grade(judg[p]["pertinenza"]) for p in cands])
        a = [judg[p]["contiene_risposta"] for p in cands]
        ndcg.append(ndcg_at(s, g))
        if np.ptp(g) > 0 and np.ptp(s) > 0:
            rho.append(spearmanr(s, g).statistic)
        top1.append(int(np.argmax(s)) == 0)
        # mining as in section 6: drop candidates >= 95% of the positive, keep the 10 hardest
        p_pos = sigmoid(s[0])
        order = sorted(range(1, len(cands)), key=lambda i: -s[i])
        survivors = [i for i in order if sigmoid(s[i]) < RULE * p_pos][:KEEP]
        kept_grade += [g[i] for i in survivors]
        if r.get("query_type") == KEYWORD:
            continue
        for i in range(1, len(cands)):
            fn_scores.append(s[i] - s[0])
            fn_labels.append(a[i] >= FN_THRESHOLD)
            flagged.append(sigmoid(s[i]) >= RULE * p_pos)
        kept_fn += [a[i] >= FN_THRESHOLD for i in survivors]
    tp = sum(f and l for f, l in zip(flagged, fn_labels))
    return {
        "queries": len(ndcg),
        "ndcg@10": round(float(np.nanmean(ndcg)), 4),
        "spearman": round(float(np.mean(rho)), 4),
        "positivo_primo": round(float(np.mean(top1)), 4),
        "falsi_negativi": {"auc": round(auc(fn_scores, fn_labels), 4),
                           "regola95_precisione": round(tp / sum(flagged), 4) if sum(flagged) else None,
                           "regola95_richiamo": round(tp / sum(fn_labels), 4) if sum(fn_labels) else None,
                           "scartati_per_query": round(sum(flagged) / max(1, len(ndcg)), 2)},
        "negativi_tenuti": {"quota_falsi_negativi": round(float(np.mean(kept_fn)), 4) if kept_fn else None,
                            "pertinenza_media": round(float(np.mean(kept_grade)), 4) if kept_grade else None},
    }


def speed(name: str, v0_queries: int) -> dict | None:
    path = OUT / "rerank" / f"{name}.timing.jsonl"
    if not path.exists():
        return None
    t = list(read_jsonl(path))
    pps = sum(x["pairs"] for x in t) / sum(x["seconds"] for x in t)
    return {"coppie_al_secondo": round(pps, 1), "vram_picco_gb": max(x["peak_vram_gb"] for x in t),
            "ore_v0_51": round(v0_queries * N_CANDIDATES_V0 / pps / 3600, 1),
            "ore_v0_15": round(v0_queries * 15 / pps / 3600, 1)}


def fmt(x) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else (f"{x:.3f}" if isinstance(x, float) else str(x))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v0-dir", type=Path, default=Path("data/v0"))
    args = parser.parse_args()

    rows = list(read_jsonl(OUT / "sample.jsonl"))
    reference = reference_queue().results()
    v0 = Run.load(args.v0_dir)
    v0_queries = sum(1 for _ in iter_queries(WorkQueue(v0.gen_queue("questions")).results()))

    # "coppie": minus 1 for the "id" field of each reference record
    out = {"riferimento": {"query": len(reference), "coppie": sum(len(v) - 1 for v in reference.values())},
           "v0_query": v0_queries, "reranker": {}, "embedding": {}}
    for name, spec in RERANKERS.items():
        path = OUT / "rerank" / f"{name}.jsonl"
        if not path.exists():
            continue
        logits = {x["query_id"]: x["logits"] for x in read_jsonl(path)}
        out["reranker"][name] = {"repo": spec.repo, "revision": spec.revision,
                                 **reranker_metrics(rows, reference, logits), "velocita": speed(name, v0_queries)}
    for name in EMBEDDERS:
        path = OUT / "embed" / f"{name}.json"
        if path.exists():
            out["embedding"][name] = json.loads(path.read_text())

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "metriche.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    lines = ["# Confronto embedding e reranker", "",
             f"Riferimento: Qwen 27B (D-pert-v1, D-ans-v1) su {out['riferimento']['query']} query del pilota, "
             f"{out['riferimento']['coppie']} coppie. Ore stimate su {v0_queries} query di v0.", "",
             "## Reranker", "",
             "| Modello | nDCG@10 | Spearman | Positivo primo | AUC falsi neg. | Regola 95%: prec. / rich. "
             "| Falsi neg. tra i 10 tenuti | Pertinenza media tenuti | Coppie/s | VRAM GB | Ore v0 (51) | Ore v0 (15) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, m in sorted(out["reranker"].items(), key=lambda kv: -kv[1]["ndcg@10"]):
        fn, kept, v = m["falsi_negativi"], m["negativi_tenuti"], m["velocita"] or {}
        lines.append(f"| {name} | {fmt(m['ndcg@10'])} | {fmt(m['spearman'])} | {fmt(m['positivo_primo'])} "
                     f"| {fmt(fn['auc'])} | {fmt(fn['regola95_precisione'])} / {fmt(fn['regola95_richiamo'])} "
                     f"| {fmt(kept['quota_falsi_negativi'])} | {fmt(kept['pertinenza_media'])} "
                     f"| {fmt(v.get('coppie_al_secondo'))} | {fmt(v.get('vram_picco_gb'))} "
                     f"| {fmt(v.get('ore_v0_51'))} | {fmt(v.get('ore_v0_15'))} |")
    lines += ["", "## Embedding", "",
              "| Modello | Denso R@20 | Denso R@100 | Denso MRR@10 | Ibrido R@20 | Ibrido R@100 | Ibrido MRR@10 "
              "| Secondi carico + corpus* | Secondi query |", "|---|---|---|---|---|---|---|---|---|"]
    for name, m in out["embedding"].items():
        d, h = m["dense"], m["hybrid"]
        lines.append(f"| {name} | {d['recall@20']} | {d['recall@100']} | {d['mrr@10']} | {h['recall@20']} "
                     f"| {h['recall@100']} | {h['mrr@10']} | {m['seconds']['load_and_corpus']} "
                     f"| {m['seconds']['queries']} |")
    if out["embedding"]:
        n = next(iter(out["embedding"].values()))["queries"]
        lines += ["", f"Query: {n} (tutte quelle generate nel pilota). "
                  "\\* Se i vettori del corpus erano già in cache (`data/index/`), solo il caricamento del modello."]
    (RESULTS / "rapporto.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
