"""M3: prepare the full v0 run directory from the corpus.

- run.json: corpus and prompt versions (A-v5, C-v2);
- passages.jsonl: every corpus passage;
- pairs.jsonl: for each document, every two consecutive passages (p0-p1, p1-p2, ...).
  A passage can be in two conversations; splits are per document, so this does
  not leak between train and test.

Deterministic and cheap: rerun freely, but not after generation has started
with a different corpus (the queues are keyed by passage and pair ids).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nostrano.generate.tasks import TASKS
from nostrano.jsonl import read_jsonl


def passage_index(passage_id: str) -> int:
    return int(passage_id.rsplit(":p", 1)[1])


def consecutive_pairs(doc_id: str, source: str, passages: list[dict]) -> list[dict]:
    ordered = sorted(passages, key=lambda p: passage_index(p["passage_id"]))
    return [{"pair_id": f"{doc_id}:{passage_index(a['passage_id'])}-{passage_index(b['passage_id'])}",
             "doc_id": doc_id, "source": source, "passages": [a["passage_id"], b["passage_id"]]}
            for a, b in zip(ordered, ordered[1:])]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    tmp.rename(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus/corpus.jsonl"))
    parser.add_argument("--run-dir", type=Path, default=Path("data/v0"))
    args = parser.parse_args()

    passages = list(read_jsonl(args.corpus))
    by_doc: dict[tuple[str, str], list[dict]] = {}
    for p in passages:
        by_doc.setdefault((p["source"], p["doc_id"]), []).append(p)
    pairs = [pair for (source, doc_id), ps in sorted(by_doc.items()) for pair in consecutive_pairs(doc_id, source, ps)]

    args.run_dir.mkdir(parents=True, exist_ok=True)
    config = {"corpus": str(args.corpus), "question_prompt": TASKS["questions"].prompt_version,
              "conv_prompt": TASKS["conversations"].prompt_version}
    (args.run_dir / "run.json").write_text(json.dumps(config, indent=1) + "\n")
    write_jsonl(args.run_dir / "passages.jsonl", passages)
    write_jsonl(args.run_dir / "pairs.jsonl", pairs)
    print(f"{args.run_dir}: {len(passages)} passaggi, {len(pairs)} coppie, {config}")


if __name__ == "__main__":
    main()
