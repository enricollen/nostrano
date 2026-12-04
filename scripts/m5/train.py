"""M5 training of the small Italian embedding: from pruned Italian-ModernBERT
(--layers) or by fine-tuning an existing embedding model (--base), on train A (and B).

Stage 1, contrastive: CachedMultipleNegativesRankingLoss (in-batch + 3 random mined negatives),
wrapped in MatryoshkaLoss (384, 256, 128). Stage 2, distillation: DistillKLDivLoss on the
Nemotron logits of positive + 10 negatives, cosine student scores. Each stage saves a model under
<out>/<name>-stage{1,2}; a stage whose model already exists is skipped (rerun-safe).
e5 models are trained with their "query: " / "passage: " prompts.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers import losses, util
from sentence_transformers.training_args import BatchSamplers

from nostrano.train.small_embedding import build, contrastive_rows, corpus_texts, distillation_rows, read_jsonl

DIMS = [384, 256, 128]


def e5_prompts(columns: list[str]) -> dict[str, str]:
    return {c: "query: " if c == "query" else "passage: " for c in columns if c != "label"}


def train(model, data: Dataset, loss, out: Path, batch: int, lr: float, epochs: float, no_duplicates: bool,
          prompts: dict | None = None) -> None:
    args = SentenceTransformerTrainingArguments(prompts=prompts,
        output_dir=str(out / "checkpoints"), num_train_epochs=epochs, per_device_train_batch_size=batch,
        learning_rate=lr, warmup_ratio=0.1, bf16=True, logging_steps=20, save_strategy="no", report_to="none",
        batch_sampler=BatchSamplers.NO_DUPLICATES if no_duplicates else BatchSamplers.BATCH_SAMPLER,
        dataloader_num_workers=0, seed=42)
    SentenceTransformerTrainer(model=model, args=args, train_dataset=data, loss=loss).train()
    model.save(str(out))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("data/v0"))
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--base", help="existing embedding model to fine-tune (instead of pruned ModernBERT)")
    parser.add_argument("--datasets", default="A", help='"A" or "A,B"')
    parser.add_argument("--lr1", type=float, default=8e-5)
    parser.add_argument("--lr2", type=float, default=2e-5)
    parser.add_argument("--name", default="modernbert-6L")
    parser.add_argument("--out", type=Path, default=Path("/mnt/e/it-ir-data/m5"))
    parser.add_argument("--stages", default="1,2")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--limit", type=int, help="first N train records only (smoke test)")
    parser.add_argument("--teacher-temperature", type=float, default=0.5)
    parser.add_argument("--rows", type=Path, help="stage 1 rows from this JSONL (query, positive, negatives): "
                                                  "the dataset comparison, scripts/m5/compare_data.py")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    records, text = [], {}
    if not args.rows:
        records = [r for ds in args.datasets.split(",") for r in read_jsonl(args.run_dir / "final/train" / f"{ds}.jsonl")]
        records = records[: args.limit]
        text = corpus_texts(args.run_dir.parent / "corpus/corpus.jsonl")
    stages = args.stages.split(",")
    stage1, stage2 = args.out / f"{args.name}-stage1", args.out / f"{args.name}-stage2"
    e5 = args.base is not None and "e5" in args.base

    if "1" in stages and not (stage1 / "modules.json").exists():
        model = SentenceTransformer(args.base, device="cuda") if args.base else build(args.layers)
        model.max_seq_length = 512
        if args.rows:
            rows = list(read_jsonl(args.rows))
            n = len(rows[0]["negatives"])
            data = Dataset.from_dict({"query": [r["query"] for r in rows], "positive": [r["positive"] for r in rows],
                                      **{f"negative_{i + 1}": [r["negatives"][i] for r in rows] for i in range(n)}})
        else:
            data = Dataset.from_dict(contrastive_rows(records, text, 3, 42))
        loss = losses.MatryoshkaLoss(model, losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=32), DIMS)
        train(model, data, loss, stage1, batch=128, lr=args.lr1, epochs=args.epochs, no_duplicates=True,
              prompts=e5_prompts(data.column_names) if e5 else None)
    if "2" in stages and not (stage2 / "modules.json").exists():
        model = SentenceTransformer(str(stage1), device="cuda")
        model.max_seq_length = 512
        if args.rows:
            rows = [r for r in read_jsonl(args.rows)]
            data = Dataset.from_dict({"query": [r["query"] for r in rows], "positive": [r["kd_docs"][0] for r in rows],
                                      **{f"negative_{i}": [r["kd_docs"][i] for r in rows] for i in range(1, 11)},
                                      "label": [r["kd_scores"] for r in rows]})
        else:
            data = Dataset.from_dict(distillation_rows(records, text, 10))
        loss = losses.DistillKLDivLoss(model, similarity_fct=util.pairwise_cos_sim, student_temperature=0.05,
                                       teacher_temperature=args.teacher_temperature)  # Nemotron logits span ~1.6: P(positive) 0.27 at T=1, 0.57 at 0.5
        train(model, data, loss, stage2, batch=16, lr=args.lr2, epochs=args.epochs, no_duplicates=False,
              prompts=e5_prompts(data.column_names) if e5 else None)


if __name__ == "__main__":
    main()
