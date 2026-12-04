"""LLM review of the test split with Claude Sonnet through pi.

The review is declared as an LLM review in the card; a sample of its objections is then checked by hand.

    make  define the batches (ids per batch) from <split>/test, in a manifest
    run   one non-interactive pi call per batch, no tools: instructions (prompt R-v1) as the
          system prompt, the batch as an attached file; the answer is one JSON line per item,
          validated; items missing or invalid are retried in a later call
    cost  credits used, read from the pi session files (1 GitHub AI credit = $0.01)
    fix         Sonnet corrects the items it rated "sbagliato" (prompt R-fix-v1), given its objection;
                or marks them "irreparabile"; written to results/m3/correzioni_llm/
    fix-review  the corrected items are reviewed again with R-v1, as new items

Ratings are written like the exports of the review page (results/m3/revisione_test/llm-<batch>.json,
with ``revisore``), so collect_test_review.py reads them the same way.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from nostrano.generate.prompts import load_template
from nostrano.jsonl import read_jsonl
from nostrano.run import Run

PROMPT = "R-v1"
MODEL = "github-copilot/claude-sonnet-5.5"  # --model overrides (e.g. claude-haiku-5.5 for the train filter)
SPLIT = "test"  # --split: which split of <split-dir> is reviewed
WORK = Path("/mnt/e/it-ir-data/data/v0/review_llm")
OUT = Path("results/m3/revisione_test")
BATCH_SIZE = {"A": 50, "B": 20, "C": 20}
N_NEGATIVES = 3  # B: the hardest negatives are checked for false negatives

CRITERI = {
    "A": """Ogni voce: una QUERY scritta come la scriverebbe un utente (tipo: domanda_specifica, domanda_generica o ricerca_per_parole_chiave) e il PASSAGGIO POSITIVO, cioè il passaggio che dovrebbe rispondere.
Controlla:
1. La query contiene solo fatti presenti nel passaggio o compatibili con esso: niente fatti inventati o travisati (nomi, date, numeri, chi fa cosa).
2. Il passaggio risponde davvero alla query (per le ricerche a parole chiave: il passaggio è un risultato pertinente per quelle parole).
3. La query è naturale e abbastanza specifica: non così generica che moltissimi testi diversi risponderebbero allo stesso modo.
4. Il tipo dichiarato è plausibile (una domanda_specifica chiede un'informazione precisa; una ricerca_per_parole_chiave è un elenco di parole, non una frase).
Non penalizzare piccole imperfezioni di stile.""",
    "B": """Ogni voce: una QUERY di ragionamento, il TIPO di ragionamento (implicazione, applicazione_a_un_caso, confronto, calcolo), la RISPOSTA attesa e la SPIEGAZIONE scritte dal generatore, il PASSAGGIO POSITIVO e 3 NEGATIVI (passaggi simili che dovrebbero NON rispondere).
Controlla:
1. Niente fatti inventati o travisati nella query, nella risposta o nella spiegazione.
2. Il passaggio permette davvero di arrivare alla risposta, con un passo di ragionamento; la risposta è corretta e risponde alla forma della domanda.
3. Serve davvero un ragionamento: non è una semplice ricerca di un fatto scritto alla lettera nel passaggio.
4. Il tipo di ragionamento è plausibile.
5. NEGATIVI: per ciascuno dei 3 negativi, indica se anch'esso permette di rispondere alla query in modo completo e corretto (falso negativo). Sii prudente: segna solo i negativi che rispondono davvero, non quelli solo sullo stesso argomento.""",
    "C": """Ogni voce: una conversazione di 3 turni fra un utente e un sistema di ricerca, su due passaggi P1 e P2 dello stesso documento. Per ogni turno: la DOMANDA dell'utente, la RISCRITTURA completa (che deve essere comprensibile senza la conversazione), la RISPOSTA e il passaggio di riferimento.
Controlla:
1. I turni 2 e 3 dipendono davvero dal contesto (riferimenti impliciti come «e quando...», «lui», «quella legge»), ma restano comprensibili leggendo la conversazione.
2. Ogni riscrittura è autosufficiente e ha lo stesso significato della domanda nel contesto.
3. Ogni risposta è corretta secondo il passaggio di riferimento indicato, senza fatti inventati.
4. La conversazione è naturale.""",
}
MOTIVI = {
    "A": {"inventato": "fatto inventato", "travisa": "travisa il testo", "non_risponde": "il passaggio non risponde",
          "generica": "troppo generica", "innaturale": "query innaturale", "tipo": "tipo sbagliato"},
    "B": {"inventato": "fatto inventato", "travisa": "travisa il testo", "risposta": "risposta o spiegazione sbagliata",
          "ricerca": "semplice ricerca, nessun ragionamento", "non_risponde": "il passaggio non risponde",
          "tipo": "tipo di ragionamento sbagliato"},
    "C": {"non_dipendente": "turno 2 o 3 non dipendente dal contesto", "riscrittura": "riscrittura sbagliata",
          "risposta": "risposta sbagliata", "inventato": "fatto inventato", "innaturale": "conversazione innaturale"},
}
FORMATO = {
    "A": '{"id": "<id della voce>", "voto": "corretto|accettabile|sbagliato", "motivi": ["<codice>", ...], "nota": "<testo>"}',
    "B": '{"id": "<id della voce>", "voto": "corretto|accettabile|sbagliato", "motivi": ["<codice>", ...], "nota": "<testo>", "negativi_validi": ["<id del negativo>", ...]}',
    "C": '{"id": "<id della voce>", "voto": "corretto|accettabile|sbagliato", "motivi": ["<codice>", ...], "nota": "<testo>"}',
}
EXTRA = {"B": '- "negativi_validi": gli id dei negativi che rispondono anch\'essi alla query; lista vuota se nessuno.'}
VOTI = {"corretto", "accettabile", "sbagliato"}


def system_prompt(ds: str) -> str:
    return load_template(PROMPT).format(
        dataset={"A": "A (retrieval)", "B": "B (ragionamento)", "C": "C (conversazioni)"}[ds],
        criteri=CRITERI[ds], motivi="\n".join(f"- {k}: {v}" for k, v in MOTIVI[ds].items()),
        formato=FORMATO[ds], extra=EXTRA.get(ds, ""))


def passage_block(label: str, p: dict) -> str:
    return f"{label} [{p['passage_id']}] {p['title']}\n{p['text']}"


def render_item(n: int, ds: str, r: dict, corpus: dict) -> str:
    if ds == "C":
        lines = [f"### VOCE {n}", f"id: {r['conv_id']}"]
        for i, pid in enumerate(r["passages"], 1):
            lines.append(passage_block(f"P{i}", corpus[pid]))
        for t, turn in enumerate(r["turns"], 1):
            ref = r["passages"].index(turn["gold_passage"]) + 1
            lines.append(f"TURNO {t} (riferimento P{ref})\nDOMANDA: {turn['user']}\nRISCRITTURA: {turn['rewrite']}\nRISPOSTA: {turn['answer']}")
        return "\n\n".join(lines)
    lines = [f"### VOCE {n}", f"id: {r['query_id']}", f"tipo: {r.get('query_type') or r.get('reasoning_type')}",
             f"QUERY: {r['query']}"]
    if ds == "B":
        lines += [f"RISPOSTA: {r.get('answer')}", f"SPIEGAZIONE: {r.get('rationale')}"]
    lines.append(passage_block("PASSAGGIO POSITIVO", corpus[r["positive"]]))
    if ds == "B":
        lines += [passage_block(f"NEGATIVO {i}", corpus[pid]) for i, pid in enumerate(r["negatives"][:N_NEGATIVES], 1)]
    return "\n\n".join(lines)


def record_id(r: dict) -> str:
    return r.get("query_id") or r["conv_id"]


def load_test(split_dir: Path) -> dict[str, dict[str, dict]]:
    """Records of the reviewed split(s): ``SPLIT`` may be "train+dev"."""
    out: dict[str, dict[str, dict]] = {ds: {} for ds in BATCH_SIZE}
    for split in SPLIT.split("+"):
        # the test as written by make_splits: apply_test_review.py rewrites final/test with the corrections
        if split == "test" and (split_dir / "test_prima_della_revisione").exists():
            split = "test_prima_della_revisione"
        for ds in BATCH_SIZE:
            path = split_dir / split / f"{ds}.jsonl"
            if path.exists():
                out[ds].update({record_id(r): r for r in read_jsonl(path)})
    return out


def manifest_path() -> Path:
    return WORK / ("manifest.json" if SPLIT == "test" else f"manifest-{SPLIT}.json")


def cmd_make(args, run: Run) -> None:
    test = load_test(args.split_dir)
    manifest = {}
    for ds, size in BATCH_SIZE.items():
        if args.dataset and ds != args.dataset:
            continue
        ids = sorted(test[ds])
        random.Random(f"llm-review:{ds}").shuffle(ids)  # mix sources and documents across batches
        for i in range(0, len(ids), size):
            prefix = "llm" if SPLIT == "test" else f"llm-{SPLIT}"
            manifest[f"{prefix}-{ds}-{i // size + 1:03d}"] = {"dataset": ds, "ids": ids[i:i + size]}
    WORK.mkdir(parents=True, exist_ok=True)
    manifest_path().write_text(json.dumps(manifest, indent=1))
    print({ds: sum(b["dataset"] == ds for b in manifest.values()) for ds in BATCH_SIZE}, "lotti")


def out_path(batch: str) -> Path:
    return OUT / f"{batch}.json"


def done_ids(batch: str) -> dict:
    path = out_path(batch)
    return json.loads(path.read_text())["valutazioni"] if path.exists() else {}


def parse(text: str, ds: str, items: dict[str, dict]) -> dict[str, dict]:
    """Valid ratings by id; lines that do not parse or validate are skipped (retried later)."""
    ratings = {}
    for line in text.splitlines():
        line = line.strip().removeprefix("```json").removeprefix("```").strip()
        if not line.startswith("{"):
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        item = items.get(r.get("id"))
        if item is None or r.get("voto") not in VOTI:
            continue
        motivi = [m for m in r.get("motivi") or [] if m in MOTIVI[ds]]
        nota = str(r.get("nota") or "").strip()
        if r["voto"] != "corretto" and not (motivi or nota):
            continue
        rating = {"voto": r["voto"], "motivi": motivi if r["voto"] != "corretto" else [], "nota": nota, "dataset": ds}
        if ds == "B":
            allowed = set(item["negatives"][:N_NEGATIVES])
            rating["negativi_validi"] = [p for p in r.get("negativi_validi") or [] if p in allowed]
        ratings[r["id"]] = rating
    return ratings


def call_pi(batch: str, ds: str, text: str, thinking: str) -> tuple[str, Path]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_dir = WORK / "raw" / batch
    session_dir = WORK / "sessions" / f"{batch}_{stamp}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    session_dir.mkdir(parents=True, exist_ok=True)
    batch_file = raw_dir / f"{stamp}_lotto.md"
    batch_file.write_text(text, encoding="utf-8")
    cmd = ["pi", "-p", "--model", MODEL, "--thinking", thinking, "--no-tools", "--no-skills", "--no-extensions",
           "--no-context-files", "--no-prompt-templates", "--no-mcp", "--no-themes", "--session-dir", str(session_dir),
           "--system-prompt", system_prompt(ds), f"@{batch_file}",
           "Giudica tutte le voci del lotto allegato e rispondi solo con le righe JSON richieste."]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, cwd="/tmp")
    (raw_dir / f"{stamp}_risposta.txt").write_text(result.stdout + ("\n--- stderr ---\n" + result.stderr if result.stderr else ""))
    return result.stdout, session_dir


def review_batch(batch: str, spec: dict, test: dict, corpus: dict, thinking: str, max_calls: int) -> str:
    ds = spec["dataset"]
    for _ in range(max_calls):
        ratings = done_ids(batch)
        todo = [i for i in spec["ids"] if i not in ratings]
        if not todo:
            break
        items = {i: test[ds][i] for i in todo}
        text = "\n\n".join(render_item(n, ds, items[i], corpus) for n, i in enumerate(todo, 1))
        stdout, _ = call_pi(batch, ds, text, thinking)
        new = parse(stdout, ds, items)
        now = datetime.now(timezone.utc).isoformat()
        ratings.update({i: {**r, "revisore": MODEL.split("/")[-1], "prompt": PROMPT, "aggiornato": now} for i, r in new.items()})
        OUT.mkdir(parents=True, exist_ok=True)
        out_path(batch).write_text(json.dumps({"batch": batch, "esportato": now, "valutazioni": ratings}, indent=1, ensure_ascii=False))
    missing = len([i for i in spec["ids"] if i not in done_ids(batch)])
    return f"{batch}: {len(spec['ids']) - missing}/{len(spec['ids'])}"


def session_cost(directory: Path) -> float:
    total = 0.0
    for path in directory.rglob("*.jsonl"):
        for row in read_jsonl(path):
            usage = (row.get("message") or {}).get("usage") if isinstance(row.get("message"), dict) else None
            if usage:
                total += usage["cost"]["total"]
    return total


def cmd_run(args, run: Run) -> None:
    manifest = json.loads(manifest_path().read_text())
    batches = [b for b in manifest if (not args.only or b in args.only) and (not args.dataset or manifest[b]["dataset"] == args.dataset)]
    batches = [b for b in batches if len(done_ids(b)) < len(manifest[b]["ids"])][: args.limit]
    test = load_test(args.split_dir)
    corpus = {p["passage_id"]: p for p in read_jsonl(run.corpus)}
    print(f"{len(batches)} lotti da fare", flush=True)
    start = time.time()
    with ThreadPoolExecutor(args.parallel) as pool:
        for line in pool.map(lambda b: review_batch(b, manifest[b], test, corpus, args.thinking, args.max_calls), batches):
            print(f"{datetime.now():%H:%M:%S} {line} (crediti finora: {session_cost(WORK / 'sessions') * 100:.0f})", flush=True)
    print(f"fatto in {time.time() - start:.0f} s")


FIX_PROMPT = "R-fix-v1"
FIXES = Path("results/m3/correzioni_llm")
FIX_BATCH = 10
FIX_RULES = {
    "A": "Correggi la QUERY (e, se serve, il tipo). Per una ricerca a parole chiave troppo generica aggiungi i termini che identificano l'argomento, per esempio il nome dell'entità del passaggio.",
    "B": "Correggi QUERY, RISPOSTA, SPIEGAZIONE e TIPO. La domanda deve richiedere un passo di ragionamento (implicazione, applicazione_a_un_caso, confronto, calcolo), non essere una semplice ricerca e non ripetere le parole chiave del passaggio; la risposta è breve, corretta e nella forma della domanda (sì/no solo a domande sì/no).",
    "C": "Correggi i 3 turni (DOMANDA, RISCRITTURA, RISPOSTA). Il turno 1 è autosufficiente; i turni 2 e 3 dipendono dal contesto con riferimenti impliciti ma interpretabili; ogni riscrittura è autosufficiente e ha lo stesso significato della domanda nel contesto; ogni risposta è corretta secondo il passaggio di riferimento indicato. Non cambiare quale passaggio è di riferimento per ciascun turno.",
}
FIX_FORMAT = {
    "A": '{"id": "<id>", "query": "<query corretta>", "query_type": "domanda_specifica|domanda_generica|ricerca_per_parole_chiave", "irreparabile": false, "modifica": "<testo>"}',
    "B": '{"id": "<id>", "query": "<query>", "reasoning_type": "implicazione|applicazione_a_un_caso|confronto|calcolo", "answer": "<risposta>", "rationale": "<spiegazione>", "irreparabile": false, "modifica": "<testo>"}',
    "C": '{"id": "<id>", "turns": [{"user": "<domanda>", "rewrite": "<riscrittura>", "answer": "<risposta>"}, {...}, {...}], "irreparabile": false, "modifica": "<testo>"}',
}
QUERY_TYPES = {"domanda_specifica", "domanda_generica", "ricerca_per_parole_chiave"}
REASONING_TYPES = {"implicazione", "applicazione_a_un_caso", "confronto", "calcolo"}


def fix_system_prompt(ds: str) -> str:
    return load_template(FIX_PROMPT).format(
        dataset={"A": "A (retrieval)", "B": "B (ragionamento)", "C": "C (conversazioni)"}[ds],
        regole=FIX_RULES[ds], formato=FIX_FORMAT[ds])


def llm_ratings() -> dict[str, dict]:
    ratings = {}
    for path in sorted(OUT.glob("llm-*.json")):
        ratings.update(json.loads(path.read_text())["valutazioni"])
    return ratings


def apply_fix(ds: str, record: dict, fix: dict) -> dict:
    """The record with the corrected fields (C: turns keep their gold passage and signals)."""
    if ds == "C":
        turns = [{**t, "user": f["user"], "rewrite": f["rewrite"], "answer": f["answer"]}
                 for t, f in zip(record["turns"], fix["turns"])]
        return {**record, "turns": turns}
    keys = ("query", "query_type") if ds == "A" else ("query", "reasoning_type", "answer", "rationale")
    return {**record, **{k: fix[k] for k in keys}}


def valid_fix(ds: str, f: dict) -> bool:
    if f.get("irreparabile") is True:
        return True
    if ds == "A":
        return bool(str(f.get("query") or "").strip()) and f.get("query_type") in QUERY_TYPES
    if ds == "B":
        return all(str(f.get(k) or "").strip() for k in ("query", "answer", "rationale")) and f.get("reasoning_type") in REASONING_TYPES
    turns = f.get("turns")
    return isinstance(turns, list) and len(turns) == 3 and all(
        isinstance(t, dict) and all(str(t.get(k) or "").strip() for k in ("user", "rewrite", "answer")) for t in turns)


def json_lines(text: str):
    for line in text.splitlines():
        line = line.strip().removeprefix("```json").removeprefix("```").strip()
        if line.startswith("{"):
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def call_pi_prompt(name: str, prompt: str, text: str, thinking: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    raw_dir, session_dir = WORK / "raw" / name, WORK / "sessions" / f"{name}_{stamp}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    session_dir.mkdir(parents=True, exist_ok=True)
    batch_file = raw_dir / f"{stamp}_lotto.md"
    batch_file.write_text(text, encoding="utf-8")
    cmd = ["pi", "-p", "--model", MODEL, "--thinking", thinking, "--no-tools", "--no-skills", "--no-extensions",
           "--no-context-files", "--no-prompt-templates", "--no-mcp", "--no-themes", "--session-dir", str(session_dir),
           "--system-prompt", prompt, f"@{batch_file}",
           "Lavora su tutte le voci del lotto allegato e rispondi solo con le righe JSON richieste."]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, cwd="/tmp")
    (raw_dir / f"{stamp}_risposta.txt").write_text(result.stdout + ("\n--- stderr ---\n" + result.stderr if result.stderr else ""))
    return result.stdout


def fix_batch(name: str, ds: str, ids: list[str], test: dict, corpus: dict, objections: dict, thinking: str,
              max_calls: int) -> str:
    path = FIXES / f"{name}.json"
    for _ in range(max_calls):
        fixes = json.loads(path.read_text())["correzioni"] if path.exists() else {}
        todo = [i for i in ids if i not in fixes]
        if not todo:
            break
        blocks = []
        for n, i in enumerate(todo, 1):
            o = objections[i]
            blocks.append(render_item(n, ds, test[ds][i], corpus)
                          + f"\n\nOBIEZIONE DEL REVISORE: [{', '.join(o['motivi'])}] {o['nota']}")
        stdout = call_pi_prompt(name, fix_system_prompt(ds), "\n\n".join(blocks), thinking)
        now = datetime.now(timezone.utc).isoformat()
        for f in json_lines(stdout):
            if f.get("id") in todo and valid_fix(ds, f):
                fixes[f["id"]] = {**f, "dataset": ds, "revisore": MODEL.split("/")[-1], "prompt": FIX_PROMPT, "aggiornato": now}
        FIXES.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"lotto": name, "correzioni": fixes}, indent=1, ensure_ascii=False))
    done = json.loads(path.read_text())["correzioni"] if path.exists() else {}
    return f"{name}: {sum(i in done for i in ids)}/{len(ids)} corrette, irreparabili {sum(done[i].get('irreparabile') is True for i in ids if i in done)}"


def load_fixes() -> dict[str, dict]:
    fixes = {}
    for path in sorted(FIXES.glob("fix-*.json")):
        fixes.update(json.loads(path.read_text())["correzioni"])
    return fixes


def cmd_fix(args, run: Run) -> None:
    test = load_test(args.split_dir)
    corpus = {p["passage_id"]: p for p in read_jsonl(run.corpus)}
    ratings = llm_ratings()
    jobs = []
    for ds in BATCH_SIZE:
        wrong = sorted(i for i, r in ratings.items() if r["dataset"] == ds and r["voto"] == "sbagliato" and i in test[ds])
        jobs += [(f"fix-{ds}-{k // FIX_BATCH + 1:03d}", ds, wrong[k:k + FIX_BATCH]) for k in range(0, len(wrong), FIX_BATCH)]
    print(f"{len(jobs)} lotti di correzione", flush=True)
    with ThreadPoolExecutor(args.parallel) as pool:
        for line in pool.map(lambda j: fix_batch(*j, test, corpus, ratings, args.thinking, args.max_calls), jobs):
            print(f"{datetime.now():%H:%M:%S} {line}", flush=True)


def cmd_fix_review(args, run: Run) -> None:
    """Review the corrected items with R-v1; ratings in results/m3/correzioni_llm/verifica-*.json."""
    test = load_test(args.split_dir)
    corpus = {p["passage_id"]: p for p in read_jsonl(run.corpus)}
    fixes = {i: f for i, f in load_fixes().items() if f.get("irreparabile") is not True}
    for ds in BATCH_SIZE:
        ids = sorted(i for i, f in fixes.items() if f["dataset"] == ds and i in test[ds])
        fixed = {i: apply_fix(ds, test[ds][i], fixes[i]) for i in ids}
        for k in range(0, len(ids), BATCH_SIZE[ds]):
            name = f"verifica-{ds}-{k // BATCH_SIZE[ds] + 1:03d}"
            path = FIXES / f"{name}.json"
            ratings = json.loads(path.read_text())["valutazioni"] if path.exists() else {}
            todo = [i for i in ids[k:k + BATCH_SIZE[ds]] if i not in ratings]
            if not todo:
                continue
            items = {i: fixed[i] for i in todo}
            text = "\n\n".join(render_item(n, ds, items[i], corpus) for n, i in enumerate(todo, 1))
            stdout = call_pi_prompt(name, system_prompt(ds), text, args.thinking)
            now = datetime.now(timezone.utc).isoformat()
            ratings.update({i: {**r, "revisore": MODEL.split("/")[-1], "prompt": PROMPT, "aggiornato": now}
                            for i, r in parse(stdout, ds, items).items()})
            path.write_text(json.dumps({"lotto": name, "valutazioni": ratings}, indent=1, ensure_ascii=False))
            votes = [r["voto"] for r in ratings.values()]
            print(f"{datetime.now():%H:%M:%S} {name}: {len(ratings)} voci, " + ", ".join(f"{v} {votes.count(v)}" for v in sorted(set(votes))), flush=True)


def cmd_cost(args, run: Run) -> None:
    manifest = json.loads(manifest_path().read_text())
    by_ds: dict[str, list] = {}
    for batch, spec in manifest.items():
        cost = sum(session_cost(d) for d in (WORK / "sessions").glob(f"{batch}_*"))
        by_ds.setdefault(spec["dataset"], []).append((len(done_ids(batch)), len(spec["ids"]), cost))
    for ds, rows in by_ds.items():
        done = sum(r[0] for r in rows)
        total = sum(r[1] for r in rows)
        cost = sum(r[2] for r in rows)
        per_item = cost / done if done else 0
        print(f"{ds}: {done}/{total} voci, {cost * 100:.0f} crediti finora, {per_item * 100:.1f} crediti per voce, "
              f"stima per tutto {per_item * total * 100:.0f}")


def main() -> None:
    global MODEL, SPLIT, OUT, FIXES
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["make", "run", "cost", "fix", "fix-review"])
    parser.add_argument("--run-dir", type=Path, default=Path("data/v0"))
    parser.add_argument("--split-dir", type=Path, help="default: <run-dir>/final")
    parser.add_argument("--only", nargs="*", help="batch names")
    parser.add_argument("--dataset", choices=sorted(BATCH_SIZE))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--thinking", default="medium")
    parser.add_argument("--max-calls", type=int, default=3, help="calls per batch, for missing or invalid items")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--split", default="test", help='split(s) to review, e.g. "train+dev"')
    parser.add_argument("--out-dir", type=Path, default=OUT, help="where the ratings go")
    parser.add_argument("--fixes-dir", type=Path, default=FIXES, help="where the corrections go")
    args = parser.parse_args()
    MODEL, SPLIT, OUT, FIXES = args.model, args.split, args.out_dir, args.fixes_dir
    run = Run.load(args.run_dir)
    args.split_dir = args.split_dir or run.dir / "final"
    {"make": cmd_make, "run": cmd_run, "cost": cmd_cost, "fix": cmd_fix, "fix-review": cmd_fix_review}[args.command](args, run)


if __name__ == "__main__":
    main()
