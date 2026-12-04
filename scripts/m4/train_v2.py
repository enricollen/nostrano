"""M4 (matched pair of training runs): continue ItColBERT v1 with a KD stage on one source.

Starts from v1 (~/PROJECTS/it-colbert/outputs/final_round1) and runs the v1 phase-2 recipe
(PyLate Distillation, 11 ways, batch 4, lr 2e-6, documents 512, bf16) on the rows written by
scripts/m5/compare_data.py --full (query, kd_docs = positive + 10 negatives, kd_scores = teacher
logits). PyLate's loss has no temperature: the teacher logits are divided by --temperature, so that
both teachers give the same median P(positive) (Nemotron 0.525, mxbai 1.168).
Run with the it-colbert venv:
  PYTHONPATH=~/PROJECTS/it-colbert/src ~/PROJECTS/it-colbert/.venv/bin/python scripts/m4/train_v2.py ...
Rerun-safe: skips if <out>/<name>/final exists, resumes from the last checkpoint otherwise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import Dataset
from pylate import losses, utils
from sentence_transformers import SentenceTransformerTrainer

from it_colbert.model_utils import build_colbert, enable_cuda_fast_kernels, make_training_args

V1 = Path.home() / "PROJECTS/it-colbert/outputs/final_round1"


def kd_rows(path: Path, temperature: float, limit: int | None) -> Dataset:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return Dataset.from_dict({"query": [r["query"] for r in rows], "documents": [r["kd_docs"] for r in rows],
                              "scores": [[s / temperature for s in r["kd_scores"]] for r in rows]})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", default=str(V1))
    parser.add_argument("--out", type=Path, default=Path("/mnt/e/it-ir-data/m4"))
    parser.add_argument("--limit", type=int, help="first N rows only (smoke test)")
    args = parser.parse_args()
    final = args.out / args.name / "final"
    if (final / "model.safetensors").exists():
        print("già fatto:", final)
        return
    enable_cuda_fast_kernels()
    data = kd_rows(args.rows, args.temperature, args.limit)
    model = build_colbert(model_name_or_path=args.model, document_length=512, query_length=32, compile_model=False)
    targs = make_training_args(output_dir=str(args.out / args.name), run_name=f"itcolbert-v2-{args.name}",
                               num_train_epochs=1.0, per_device_train_batch_size=4, learning_rate=2e-6,
                               warmup_ratio=0.01, logging_steps=200, save_steps=2000, save_total_limit=1)
    trainer = SentenceTransformerTrainer(model=model, args=targs, train_dataset=data,
                                         loss=losses.Distillation(model=model),
                                         data_collator=utils.ColBERTCollator(tokenize_fn=model.tokenize))
    resume = any((args.out / args.name).glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=resume or None)
    model.save(str(final))
    print("salvato:", final)


if __name__ == "__main__":
    main()
