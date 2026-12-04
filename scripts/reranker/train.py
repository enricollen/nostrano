"""Italian monolingual reranker: a cross-encoder on Italian-ModernBERT distilled from a reranker teacher.

Rows from scripts/m5/compare_data.py --full: query, kd_docs (positive + 10 negatives), kd_scores
(teacher logits: Nemotron-3.5-Rerank-8B for our A+B, mxbai-rerank for the LightOn control).
ListNet loss: cross-entropy between the model's softmax over the 11 documents and the softmax of
teacher logits / temperature (same median P(positive) 0.57 for both teachers).
Rerun-safe: skips if <out>/<name>/final exists.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import Dataset
from sentence_transformers.cross_encoder import (CrossEncoder, CrossEncoderTrainer,
                                                 CrossEncoderTrainingArguments)
from sentence_transformers.cross_encoder.losses import ListNetLoss

BASE = "DeepMount00/Italian-ModernBERT-base"


def rows(path: Path, temperature: float, limit: int | None) -> Dataset:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out.append({"query": r["query"], "docs": r["kd_docs"], "labels": [s / temperature for s in r["kd_scores"]]})
            if limit and len(out) >= limit:
                break
    return Dataset.from_list(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch", type=int, default=4, help="queries per forward pass (x 11 documents)")
    parser.add_argument("--accum", type=int, default=4, help="gradient accumulation: 4 x 4 = 16 queries per step")
    parser.add_argument("--out", type=Path, default=Path("/mnt/e/it-ir-data/reranker/models"))
    parser.add_argument("--limit", type=int, help="first N rows only (smoke test)")
    args = parser.parse_args()
    final = args.out / args.name / "final"
    if (final / "config.json").exists():
        print("già fatto:", final)
        return
    model = CrossEncoder(args.base, num_labels=1, max_length=512)
    data = rows(args.rows, args.temperature, args.limit)
    targs = CrossEncoderTrainingArguments(
        output_dir=str(args.out / args.name), num_train_epochs=args.epochs, per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr, warmup_steps=0.1, lr_scheduler_type="linear", bf16=True, logging_steps=100,
        save_strategy="steps", save_steps=1000, save_total_limit=1, seed=42, report_to="none",
        dataloader_num_workers=0, disable_tqdm=True)
    trainer = CrossEncoderTrainer(model=model, args=targs, train_dataset=data, loss=ListNetLoss(model))
    resume = any((args.out / args.name).glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=resume or None)
    model.save_pretrained(str(final))
    print("salvato:", final, flush=True)


if __name__ == "__main__":
    main()
