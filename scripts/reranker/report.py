"""Reranker benchmark, step 3: table of every evaluated reranker + paired bootstrap of ours against each.

Reads results/reranker/per_query/*.json and the first-stage numbers of the candidates; writes
results/reranker/rapporto.md and results/reranker/bootstrap.json. Speed columns from
results/reranker/velocita.json (scripts/reranker/speed.py), when present. Benchmark score = mean nDCG@10
(NanoBEIR-it: mean of its 13 set means). "Esterni" = mean of the four public benchmarks;
"giuridici" = NanoMuPLeR-it and JuriFindIT.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "m5"))
from bootstrap import bootstrap  # noqa: E402

PER_QUERY = Path("results/reranker/per_query")
SPEED = Path("results/reranker/velocita.json")
CANDIDATES = Path("/mnt/e/it-ir-data/reranker/candidates")
BENCHES = ["test-A", "test-B", "NanoBEIR-it", "NanoMuPLeR-it", "JuriFindIT", "MLDR-it"]
EXTERNAL = ["NanoBEIR-it", "NanoMuPLeR-it", "JuriFindIT", "MLDR-it"]
LEGAL = ["NanoMuPLeR-it", "JuriFindIT"]


def bench_mean(sets: dict) -> float:
    return float(np.mean([np.mean(list(v.values())) for v in sets.values()]))


def strata(sets: dict, keys: dict) -> list[np.ndarray]:
    return [np.array([sets[s][q] for q in keys[s]]) for s in keys]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ours", default="setaccio-v2")
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--per-query", type=Path, default=PER_QUERY)
    parser.add_argument("--candidates", type=Path, default=CANDIDATES)
    parser.add_argument("--first-stage", default="BM25 + bge-m3")
    parser.add_argument("--out", type=Path, default=Path("results/reranker"))
    parser.add_argument("--speed", type=Path, default=SPEED)
    parser.add_argument("--top", type=int, help="only print the names of the N best other models (external mean)")
    args = parser.parse_args()
    models = {p.stem: json.loads(p.read_text()) for p in sorted(args.per_query.glob("*.json"))}
    speed = json.loads(args.speed.read_text()) if args.speed.exists() else {}
    first = {}
    for b in BENCHES:
        path = args.candidates / f"{b}.json"
        if path.exists():
            sets = json.loads(path.read_text())
            first[b] = float(np.mean([s["primo_stadio"]["ndcg@10"] for s in sets.values()]))
    rows = []
    for name, m in models.items():
        score = {b: bench_mean(m["ndcg@10"][b]) for b in BENCHES if b in m["ndcg@10"]}
        rows.append((name, m, score, float(np.mean([score[b] for b in EXTERNAL])),
                     float(np.mean([score[b] for b in LEGAL]))))
    rows.sort(key=lambda r: -r[3])
    if args.top:
        print(" ".join([r[0] for r in rows if not models[r[0]]["gruppo"].startswith(("nostro", "controllo"))][: args.top]))
        return
    lines = ["# Setaccio: confronto con i reranker esistenti", "",
             f"nDCG@10 dopo il riordino dei primi 50 candidati ({args.first_stage}, RRF), stessi candidati per tutti; "
             "input troncati a 512 token. Esterni = media dei 4 benchmark pubblici; giuridici = NanoMuPLeR-it e "
             "JuriFindIT. Test A/B sono i nostri (in dominio per il nostro modello e per il teacher Nemotron-8B). "
             "Pesi in bf16 per tutti. Velocità alla pari (scripts/reranker/speed.py): GPU = coppie al secondo "
             "in bf16, stesso campione di 5.000 coppie e stesso batch (32), RTX 3090; CPU = secondi per "
             "riordinare i 50 candidati di una domanda, float32, 8 thread, mediana su 10 domande (solo modelli "
             "fino a ~650M). jina-reranker-v3 è listwise (tutti i candidati in un solo input): "
             "la sua velocità non è confrontabile coppia per coppia.", "",
             "| Modello | Gruppo | Anno | Parametri (M) | GPU coppie/s | CPU s/domanda | " + " | ".join(BENCHES) +
             " | Esterni | Giuridici |", "|" + "---|" * (len(BENCHES) + 8)]
    lines.append(f"| primo stadio ({args.first_stage}) | | | | | | " +
                 " | ".join(f"{first.get(b, float('nan')):.3f}" for b in BENCHES) +
                 f" | {np.mean([first[b] for b in EXTERNAL]):.3f} | {np.mean([first[b] for b in LEGAL]):.3f} |"
                 if all(b in first for b in BENCHES) else "")
    for name, m, score, ext, legal in rows:
        bold = "**" if name == args.ours else ""
        gpu = speed.get(name, {}).get("cuda", {}).get("coppie_al_secondo")
        cpu = speed.get(name, {}).get("cpu", {}).get("ms_per_query_mediana")
        lines.append(f"| {bold}{name}{bold} | {m['gruppo']} | {m['anno']} | {m['parametri'] / 1e6:.0f} | "
                     f"{'' if gpu is None else f'{gpu:.0f}'} | {'' if cpu is None else f'{cpu / 1000:.1f}'} | " + " | ".join(f"{score.get(b, float('nan')):.3f}" for b in BENCHES)
                     + f" | {ext:.3f} | {legal:.3f} |")
    results = {}
    if args.ours in models:
        ours = models[args.ours]["ndcg@10"]
        keys = {b: {s: sorted(v) for s, v in ours[b].items()} for b in BENCHES}
        lines += ["", f"## Bootstrap appaiato: {args.ours} contro ciascun modello", "",
                  "Differenza di nDCG@10 (nostro meno l'altro), IC 95%; * = IC che esclude lo zero.", "",
                  "| Contro | " + " | ".join(BENCHES) + " |", "|" + "---|" * (len(BENCHES) + 1)]
        for name, m, *_ in rows:
            if name == args.ours:
                continue
            results[name] = {b: bootstrap(strata(m["ndcg@10"][b], keys[b]), strata(ours[b], keys[b]),
                                          args.resamples, 42) for b in BENCHES}
            cells = []
            for b in BENCHES:
                r = results[name][b]
                star = "*" if r["ic95"][0] > 0 or r["ic95"][1] < 0 else ""
                cells.append(f"{r['guadagno']:+.3f}{star}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "rapporto.md").write_text("\n".join(lines) + "\n")
    (args.out / "bootstrap.json").write_text(json.dumps(
        {"nostro": args.ours, "ricampionamenti": args.resamples, **results}, indent=2, ensure_ascii=False))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
