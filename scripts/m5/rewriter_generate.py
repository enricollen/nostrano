"""Generate rewrites of the dependent turns of C (dev and test) with one rewriter.

Sources: a Hugging Face model (zero-shot), the same with a LoRA adapter (--adapter), or Qwen 27B
through the llama.cpp server (--llm). Greedy decoding, same prompt for all. Writes
<out>/<name>.jsonl (id, split, rewrite, seconds); ids already there are skipped.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from nostrano.train.rewriter import clean, examples

SPLITS = ("dev", "test")


def hf_rewriter(model_id: str, adapter: str | None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.eval()

    def rewrite(batch: list[list[dict]]) -> list[str]:
        prompts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False) for m in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        return [clean(t) for t in tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
    return rewrite


def llm_rewriter():
    from nostrano.generate.llm import LLMClient
    client = LLMClient()
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(4)  # the server runs with 4 slots
    return lambda batch: list(pool.map(lambda m: clean(client.chat(m, temperature=0.0, max_tokens=128).text), batch))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", help="Hugging Face model id")
    parser.add_argument("--adapter", help="LoRA adapter directory")
    parser.add_argument("--llm", action="store_true", help="Qwen 27B on the llama.cpp server")
    parser.add_argument("--run-dir", type=Path, default=Path("data/v0"))
    parser.add_argument("--out", type=Path, default=Path("/mnt/e/it-ir-data/m5/rewriter/rewrites"))
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--limit", type=int, help="first N turns only (smoke test)")
    args = parser.parse_args()
    path = args.out / f"{args.name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in open(path)} if path.exists() else set()
    rows = [{**e, "split": s} for s in SPLITS for e in examples(args.run_dir / "final" / s / "C.jsonl")]
    rows = [r for r in rows if r["id"] not in done][: args.limit]
    if not rows:
        return
    rewrite = llm_rewriter() if args.llm else hf_rewriter(args.model, args.adapter)
    with open(path, "a", encoding="utf-8") as f:
        for i in range(0, len(rows), args.batch):
            batch = rows[i:i + args.batch]
            start = time.perf_counter()
            outs = rewrite([r["messages"] for r in batch])
            sec = (time.perf_counter() - start) / len(batch)
            for r, o in zip(batch, outs):
                f.write(json.dumps({"id": r["id"], "split": r["split"], "rewrite": o, "secondi": round(sec, 3)},
                                   ensure_ascii=False) + "\n")
            f.flush()
            print(f"{args.name}: {i + len(batch)}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
