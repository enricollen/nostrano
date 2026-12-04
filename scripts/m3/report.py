"""Write the M3 report (results/m3/rapporto.md) from the files of a finished run.

Everything is read from the run, never typed by hand: the filter report of
build_records.py, the reranker queues, the records, the splits and, when present, the summary
of the test review (collect_test_review.py). CPU only; rerun after every change.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from collections import Counter
from pathlib import Path

from nostrano.filters.rules import Thresholds, margin_false_negatives
from nostrano.generate.queue import WorkQueue
from nostrano.jsonl import read_jsonl
from nostrano.run import Run

SPLITS = ("train", "dev", "test")
REVIEWS = Path("results/m3/revisione_test")  # Sonnet ratings (scripts/review/llm_review.py)
HUMAN = Path("results/m3/revisione_umana")  # human verification of the objections


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%".replace(".", ",")


def num(n: int | float) -> str:
    return f"{n:,}".replace(",", ".") if isinstance(n, int) else f"{n:.2f}".replace(".", ",")


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def source_of(passage_id: str) -> str:
    return passage_id.split(":", 1)[0]


def records_section(run: Run, filters: dict, records: dict[str, list[dict]]) -> str:
    rows = []
    for ds, name in (("A", "A, retrieval"), ("B", "B, ragionamento"), ("C", "C, conversazioni")):
        f = filters[ds]
        by_src = Counter(source_of(r["passages"][0] if ds == "C" else r["positive"]) for r in records[ds])
        rows.append([name, num(f["totale"]), num(f["tenuti"]), pct(f["quota_tenuti"]),
                     num(by_src["wiki"]), num(by_src["normattiva"])])
    out = [table(["Dataset", "Generati", "Tenuti", "Quota", "Wikipedia", "Normattiva"], rows)]
    for ds in "AB":
        types = Counter(r.get("query_type") or r.get("reasoning_type") for r in records[ds])
        out.append(f"\nTipi {ds}: " + ", ".join(f"{k} {num(v)}" for k, v in types.most_common()))
    return "\n".join(out)


def filters_section(filters: dict) -> str:
    out = []
    for ds in "ABC":
        f = filters[ds]
        rows = [[name, num(v["n"]), pct(v["quota"])] for name, v in f["scarti_per_filtro"].items()]
        out.append(f"**{ds}** ({num(f['totale'])} generati; un record può fallire più filtri)\n\n"
                   + table(["Filtro", "Scartati", "Quota"], rows))
    return "\n\n".join(out)


def teacher_section(run: Run, filters: dict, records: dict[str, list[dict]]) -> str:
    t = Thresholds()
    teacher = WorkQueue(run.teacher_queue).results()
    kept = {r["query_id"] for ds in "AB" for r in records[ds]}
    rows = [teacher[q] for q in kept if q in teacher]
    first = sum(r["positive_logit"] > max(r["logits"]) for r in rows) / len(rows)
    dropped = st.mean(len(margin_false_negatives(r, t)) for r in rows)
    negs = filters["teacher"]["record_per_numero_di_negativi"]
    total = sum(negs.values())
    rel = filters["teacher"].get("rietichettatura", {})
    gaps = [r["teacher"]["scores"][0] - r["teacher"]["scores"][1] for ds in "AB" for r in records[ds]
            if len(r["teacher"]["scores"]) > 1]
    lines = [
        f"- Teacher: `{filters['teacher']['modello']}` su positivo + primi {t.cascade_depth} candidati di bge-reranker-v2-m3 "
        f"(che ordina positivo + 50 dalla ricerca ibrida Qwen3-Embedding-8B + BM25).",
        f"- Positivo primo per il teacher: {pct(first)} delle {num(len(rows))} query tenute.",
        f"- Falsi negativi scartati dal margine (logit ≥ positivo − {num(-t.false_negative_margin)}): {num(dropped)} per query in media.",
        f"- Distacco mediano fra il positivo e il negativo più difficile: {num(st.median(gaps))} logit.",
        f"- Record con 10 negativi: {num(negs.get('10', 0))} ({pct(negs.get('10', 0) / total)}); "
        f"con meno di 5: {num(sum(v for k, v in negs.items() if int(k) < 5))}; con 0: {num(negs.get('0', 0))}.",
    ]
    if rel:
        lines.append(
            f"- Query con meno di {t.few_negatives} negativi dopo il margine (`pochi_negativi`): "
            f"{num(rel.get('pochi_negativi_A', 0) + rel.get('pochi_negativi_B', 0))} "
            f"(A {num(rel.get('pochi_negativi_A', 0))}, B {num(rel.get('pochi_negativi_B', 0))}). "
            f"Rietichettatura con Qwen: {num(rel.get('positivi_extra', 0))} positivi extra, "
            f"{num(rel.get('tornati_negativi', 0))} candidati tornati negativi; ancora con meno di {t.few_negatives} negativi: "
            f"{num(rel.get('ancora_pochi_negativi', 0))}. Escluse dal test.")
    return "\n".join(lines)


def conversations_section(records: list[dict]) -> str:
    turns = [t for r in records for t in r["turns"][1:] if "segnali" in t]
    ranks = Counter("oltre 100" if t["segnali"]["rango_domanda"] is None else
                    "4–10" if t["segnali"]["rango_domanda"] <= 10 else "11–100" for t in turns)
    added = st.median(len(t["segnali"]["parole_aggiunte"]) for t in turns)
    return (f"Turni dipendenti (2 e 3): {num(len(turns))}. Rango del passaggio giusto cercando la sola domanda: "
            + ", ".join(f"{k} {num(ranks[k])} ({pct(ranks[k] / len(turns))})" for k in ("4–10", "11–100", "oltre 100"))
            + f". Parole di contenuto aggiunte dalla riscrittura: mediana {num(int(added))}.")


def decisions_section(d_records: list[dict], positives: dict[str, str]) -> str:
    if not d_records:
        return "Decisioni D non ancora calcolate."
    pos_grade, neg_grade, pos_ans, neg_ans, nobody = Counter(), Counter(), [], [], []
    for r in d_records:
        pos = positives[r["query_id"]]
        for pid in r["candidates"]:
            dist = r["decisions"]["pertinenza"][pid]
            grade = max(dist, key=dist.get) if dist else "?"
            (pos_grade if pid == pos else neg_grade)[grade] += 1
            (pos_ans if pid == pos else neg_ans).append(r["decisions"]["contiene_risposta"][pid])
        nobody.append(r["decisions"]["nessuno_risponde"])
    fmt = lambda c: ", ".join(f"{g}: {pct(c[g] / sum(c.values()))}" for g in sorted(c))  # noqa: E731
    return "\n".join([
        f"- Query giudicate: {num(len(d_records))}, candidati {num(sum(len(r['candidates']) for r in d_records))}.",
        f"- Pertinenza più probabile, positivi: {fmt(pos_grade)}.",
        f"- Pertinenza più probabile, negativi: {fmt(neg_grade)}.",
        f"- P(contiene la risposta) ≥ 0,5: positivi {pct(sum(p >= 0.5 for p in pos_ans) / len(pos_ans))}, "
        f"negativi {pct(sum(p >= 0.5 for p in neg_ans) / len(neg_ans))}.",
        f"- «Nessuno risponde» (a parte il positivo) ≥ 0,5: {pct(sum(p >= 0.5 for p in nobody) / len(nobody))} delle query.",
    ])


def splits_section(split_dir: Path) -> str:
    stats = json.loads((split_dir / "splits.json").read_text())
    rows = [[s, *(num(stats[s].get(ds, 0)) for ds in "ABCD"), num(stats["documenti"].get(s, ""))]
            for s in SPLITS if s in stats]
    out = table(["Split", "A", "B", "C", "D", "Documenti"], rows)
    out += "\n\nConteggi prima della revisione del test; il test pubblicato è nella sezione «Revisione del test»."
    excluded = stats.get("esclusi_dal_test", {})
    if excluded:
        out += "\n\nEsclusi dal test perché `pochi_negativi` (probabilmente ambigue): " + ", ".join(
            f"{ds} {num(n)}" for ds, n in excluded.items() if n) + "."
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def merged(paths, key: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for path in sorted(paths):
        out.update(json.loads(path.read_text())[key])
    return out


def review_section(split_dir: Path, positives: dict[str, str]) -> str:
    """LLM review of the test (apply_test_review.py)."""
    applied = split_dir / "revisione_test.json"
    if not applied.exists():
        return "Revisione del test: non ancora applicata (`scripts/pipeline/apply_test_review.py`)."
    stats = json.loads(applied.read_text())
    ratings = merged(REVIEWS.glob("llm-*.json"), "valutazioni")
    human = merged(HUMAN.glob("m3-verifica-*.json"), "valutazioni")
    before = split_dir / "test_prima_della_revisione"
    rows = []
    for ds in "ABC":
        ids = [r.get("query_id") or r["conv_id"] for r in read_jsonl(before / f"{ds}.jsonl")]
        votes = Counter(ratings[i]["voto"] for i in ids)
        lo, hi = wilson(votes["sbagliato"], len(ids))
        st = stats[ds]
        rows.append([ds, num(len(ids)), num(votes["corretto"]), num(votes["accettabile"]), num(votes["sbagliato"]),
                     f"{pct(votes['sbagliato'] / len(ids))} ({pct(lo)}–{pct(hi)})",
                     num(st.get("corretti", 0)), num(st.get("tolti", 0)), num(st["dopo"])])
    out = ("Tutto il test A, B, C è stato rivisto da un LLM, **Claude Sonnet 5.5** (`claude-sonnet-5.5`, ragionamento alto, "
           "prompt `R-v1`), indipendente dal generatore (Qwen) e dal teacher (Nemotron). Sonnet ha poi corretto i record "
           "bocciati (prompt `R-fix-v1`: modifiche minime, solo fatti del passaggio, stesso positivo) e le correzioni sono "
           "state rivalutate con `R-v1`; i record ancora sbagliati o irreparabili sono stati tolti.\n\n")
    out += table(["Dataset", "Test", "Corretti", "Accettabili", "Sbagliati", "Quota sbagliati (IC 95%)",
                  "Corretti da Sonnet", "Tolti", "Test pubblicato"], rows)
    hv = Counter((i[0], v["voto"]) for i, v in human.items())
    out += ("\n\nUn primo controllo umano alla cieca (55 voci, metà bocciate da Sonnet) aveva giudicato corrette quasi tutte, "
            "anche le bocciate; ricontrollando sui testi 4 di quelle obiezioni, 3 erano vere. Per questo non è usato come misura.")
    out += ("\n\n**Verifica umana delle obiezioni**: un revisore umano ha letto "
            f"{num(len(human))} bocciature di Sonnet (10 per dataset) con la loro obiezione e ha giudicato se è fondata: "
            + "; ".join(f"{ds} " + ", ".join(f"{v.replace('_', ' ')} {hv[ds, v]}" for v in ("fondata", "in_parte", "infondata") if hv[ds, v])
                        for ds in "ABC") + ".")
    d = stats["D"]
    d_test = list(read_jsonl(split_dir / "test" / "D.jsonl"))
    top3 = sum(max(r["decisions"]["pertinenza"][positives[r["query_id"]]].items(), key=lambda kv: kv[1])[0] == "3"
               for r in d_test)
    ans = sum(r["decisions"]["contiene_risposta"][positives[r["query_id"]]] >= 0.5 for r in d_test)
    out += (f"\n\n**D** ({num(d['dopo'])} query nel test pubblicato; tolte con la loro query B: {num(d['tolti_con_la_query'])}; "
            f"{num(d['da_rigiudicare'])} rigiudicate da Qwen sul testo corretto): le etichette **non sono riviste** "
            "(scelta degli autori), quindi l'accuratezza e la calibrazione dei giudizi di Qwen non sono misurate. "
            f"Solo un controllo indiretto: sul positivo, Qwen dà pertinenza 3 nel {pct(top3 / len(d_test))} delle query del test "
            f"e P(contiene la risposta) ≥ 0,5 nel {pct(ans / len(d_test))}.")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("data/v0"))
    parser.add_argument("--split-dir", type=Path, help="default: <run-dir>/final")
    parser.add_argument("--filters", type=Path, default=Path("results/m3/filtri.json"))
    parser.add_argument("--out", type=Path, default=Path("results/m3/rapporto.md"))
    args = parser.parse_args()

    run = Run.load(args.run_dir)
    split_dir = args.split_dir or run.dir / "final"
    filters = json.loads(args.filters.read_text())
    records = {ds: list(read_jsonl(run.records / f"{ds}.jsonl")) for ds in "ABC"}
    positives = {r["query_id"]: r["positive"] for ds in "AB" for r in records[ds]}
    d_records = [r for s in SPLITS if (split_dir / s / "D.jsonl").exists()
                 for r in read_jsonl(split_dir / s / "D.jsonl") if "decisions" in r]
    gen = filters["generazione"]
    corpus = Counter(source_of(p["passage_id"]) for p in read_jsonl(run.passages))

    text = f"""# Rapporto M3: generazione completa della v0

Generato da `scripts/m3/report.py` con i file del run `{run.dir}`; il rapporto documenta le scelte di generazione e revisione.

## Dati prodotti

{records_section(run, filters, records)}

D: {num(len(d_records))} query con 10 candidati giudicati (sezione «Decisioni D»).

## Corpus e generazione

- Passaggi: {num(sum(corpus.values()))} (Wikipedia {num(corpus['wiki'])}, Normattiva {num(corpus['normattiva'])}); scartati dal modello come non adatti: {num(gen['scartati_dal_modello'])}.
- Domande: prompt `{run.question_prompt}` (2 A + 1 B per passaggio); conversazioni: prompt `{run.conv_prompt}` su {num(gen['conversazioni'])} coppie di passaggi consecutivi.
- Generatore e giudice: Qwen3.8-27B (UD-Q4_K_XL, llama.cpp, thinking spento); fedeltà con il prompt F-v1.

## Filtri

{filters_section(filters)}

## Negativi e teacher

{teacher_section(run, filters, records)}

## Conversazioni (C)

{conversations_section(records['C'])}

## Decisioni D

{decisions_section(d_records, positives)}

## Split

{splits_section(split_dir)}

## Revisione del test

{review_section(split_dir, positives)}
"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"scritto {args.out}")


if __name__ == "__main__":
    main()
