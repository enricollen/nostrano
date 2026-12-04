"""M1: build the passage corpus from the raw sources.

Stage 1, per source: documents -> filtered passages in data/corpus/pool_<source>.jsonl.
Stage 2: data/corpus/corpus.jsonl with the target number of passages per source.
Resumable: a finished pool file is reused; an interrupted one is rebuilt (it is
written to .part and renamed at the end). Discard counts go to results/m1/.

Example:
    python scripts/m1/build_corpus.py --wiki-docs 30000 --target-per-source 18000
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download

from nostrano.corpus.build import from_act, from_wiki, select_passages
from nostrano.corpus.dedup import NearDuplicateIndex
from nostrano.corpus.exclusion import is_jurifindit_act, jurifindit_act_keys, mldr_index
from nostrano.corpus.normattiva import iter_acts
from nostrano.corpus.wiki import iter_sampled_docs
from nostrano.jsonl import append_jsonl, read_jsonl
from nostrano.schemas import Passage

log = logging.getLogger("build_corpus")


def benchmark_file(cfg: dict) -> Path:
    return Path(hf_hub_download(cfg["repo"], cfg["file"], repo_type="dataset", revision=cfg.get("revision")))


def normattiva_docs(cfg: dict, raw_dir: Path):
    seen = set()
    for zip_path in sorted((raw_dir / "normattiva").glob("*.zip")):
        for act in iter_acts(zip_path):
            if act.doc_id not in seen:  # an act can sit in several collections
                seen.add(act.doc_id)
                yield from_act(act, cfg)


def build_pool(source: str, docs, is_excluded, out: Path, stats_path: Path, seed: int) -> None:
    if out.exists():
        log.info("%s: pool già pronto, salto", source)
        return
    part = out.with_name(out.name + ".part")
    part.unlink(missing_ok=True)
    stats: Counter = Counter()
    for record in select_passages(docs, NearDuplicateIndex(), stats, seed, is_excluded):
        Passage.model_validate(record)
        append_jsonl(part, record)
        if stats["passaggi_tenuti"] % 2000 == 0:
            log.info("%s: %s", source, dict(stats))
    part.rename(out)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(dict(stats), indent=2, ensure_ascii=False))
    log.info("%s: fatto %s", source, dict(stats))


def assemble(pools: dict[str, Path], target: int, out: Path, seed: int) -> dict[str, int]:
    """Take whole documents in random order until each source reaches its target."""
    counts = {}
    part = out.with_name(out.name + ".part")
    with open(part, "w", encoding="utf-8") as f:  # one handle: much faster than per-record appends on E:
        for source, pool in pools.items():
            by_doc: dict[str, list[dict]] = {}
            for record in read_jsonl(pool):
                by_doc.setdefault(record["doc_id"], []).append(record)
            doc_ids = sorted(by_doc)
            random.Random(f"{seed}:{source}").shuffle(doc_ids)
            taken = 0
            for doc_id in doc_ids:
                if taken >= target:
                    break
                for record in by_doc[doc_id]:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    taken += 1
            counts[source] = taken
    part.rename(out)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", type=Path, default=Path("configs/sources.yaml"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/corpus"))
    parser.add_argument("--stats-dir", type=Path, default=Path("results/m1"))
    parser.add_argument("--wiki-docs", type=int, default=30000)
    parser.add_argument("--target-per-source", type=int, default=18000)
    parser.add_argument("--seed", type=int, default=20261115)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    cfg = yaml.safe_load(args.sources.read_text())
    bench = cfg["benchmarks"]
    pools = {s: args.out_dir / f"pool_{s}.jsonl" for s in ("normattiva", "wiki")}

    if not pools["normattiva"].exists():
        keys = jurifindit_act_keys(benchmark_file(bench["jurifindit"]))
        log.info("JuriFindIT: %d atti dello Stato da escludere", len(keys))
        build_pool("normattiva", normattiva_docs(cfg["normattiva"], args.raw_dir),
                   lambda doc: is_jurifindit_act(doc.extra["date"], doc.extra["number"], keys),
                   pools["normattiva"], args.stats_dir / "stats_normattiva.json", args.seed)

    if not pools["wiki"].exists():
        mldr = mldr_index(benchmark_file(bench["mldr_it"]))
        log.info("MLDR-it: indice pronto")
        docs = (from_wiki(d, cfg["wiki"]) for d in
                iter_sampled_docs(args.raw_dir / "wiki" / cfg["wiki"]["config"], args.wiki_docs, args.seed))
        build_pool("wiki", docs,
                   lambda doc: mldr.is_duplicate(" ".join(" ".join(doc.passages).split()[:300])),
                   pools["wiki"], args.stats_dir / "stats_wiki.json", args.seed)

    counts = assemble(pools, args.target_per_source, args.out_dir / "corpus.jsonl", args.seed)
    (args.stats_dir / "corpus_counts.json").write_text(json.dumps(counts, indent=2))
    log.info("corpus: %s", counts)


if __name__ == "__main__":
    main()
