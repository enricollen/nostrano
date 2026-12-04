"""Train a conversational query rewriter on C (LoRA SFT, loss on the rewrite only).

Qwen3 with thinking off: the prompt is the chat template with an empty think block, the target
is the reference rewrite. Saves the LoRA adapter to <out>/<name>; skipped if it already exists.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from nostrano.train.rewriter import examples

MAX_LEN = 768


def tokenized(tokenizer, rows: list[dict]) -> Dataset:
    ids, labels = [], []
    for r in rows:
        prompt = tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
        p = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        t = tokenizer(r["rewrite"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        seq = (p + t)[:MAX_LEN]
        ids.append(seq)
        labels.append(([-100] * len(p) + t)[:MAX_LEN])
    return Dataset.from_dict({"input_ids": ids, "labels": labels})


def collate(pad_id: int):
    def fn(batch):
        n = max(len(b["input_ids"]) for b in batch)
        pad = lambda seq, v: seq + [v] * (n - len(seq))  # noqa: E731
        return {"input_ids": torch.tensor([pad(b["input_ids"], pad_id) for b in batch]),
                "labels": torch.tensor([pad(b["labels"], -100) for b in batch]),
                "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"]))
                                                for b in batch])}
    return fn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--run-dir", type=Path, default=Path("data/v0"))
    parser.add_argument("--out", type=Path, default=Path("/mnt/e/it-ir-data/m5/rewriter"))
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = args.out / args.name
    if (out / "adapter_config.json").exists():
        logging.info("già addestrato: %s", out)
        return
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rows = examples(args.run_dir / "final/train/C.jsonl")[: args.limit]
    data = tokenized(tokenizer, rows)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    # 0.6B at batch 16 already fills the 24 GB (logits over a 151k vocabulary): bigger models use
    # half the batch with 2 accumulation steps (same effective batch) and gradient checkpointing.
    big = sum(p.numel() for p in model.parameters()) > 1e9
    if big:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    targs = TrainingArguments(output_dir=str(out / "checkpoints"), num_train_epochs=args.epochs,
                              per_device_train_batch_size=args.batch // (2 if big else 1),
                              gradient_accumulation_steps=2 if big else 1, learning_rate=args.lr,
                              lr_scheduler_type="cosine", warmup_steps=0.03,  # transformers 5: a float is a ratio
                              bf16=True, logging_steps=50,
                              save_strategy="no", report_to="none", dataloader_num_workers=0, seed=42,
                              remove_unused_columns=False)
    Trainer(model=model, args=targs, train_dataset=data, data_collator=collate(tokenizer.pad_token_id)).train()
    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))


if __name__ == "__main__":
    main()
