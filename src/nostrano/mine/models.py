"""Embedding and reranker candidates for the teacher selection benchmark.

Every model is pinned to a revision. All load through
sentence-transformers; the LLM rerankers score logit(yes) - logit(no).
"""

from __future__ import annotations

import torch

from nostrano.mine.retrieval import BGE_M3, RERANKER, ModelSpec

BF16 = {"dtype": torch.bfloat16}
LLM_MAX_LENGTH = 1024  # passage (<= ~600 tokens) + query + the reranker's instruction template

RERANKERS: dict[str, ModelSpec] = {s.name: s for s in [
    RERANKER,
    ModelSpec("Qwen/Qwen3-Reranker-0.6B", "e61197ed45024b0ed8a2d74b80b4d909f1255473",
              LLM_MAX_LENGTH, 32, BF16),
    ModelSpec("Qwen/Qwen3-Reranker-4B", "22e683669bc0f0bd69640a1354a6d0aebcfeede5",
              LLM_MAX_LENGTH, 16, BF16),
    ModelSpec("KaLM-Embedding/KaLM-Reranker-V1-Nano-R2", "400860c419323fadbf901fd3008fb54a797b8379",
              LLM_MAX_LENGTH, 32, {**BF16, "chunk_size": 4}),
    ModelSpec("KaLM-Embedding/KaLM-Reranker-V1-Small-R2", "b0ff01bcd174b4bf868955921a9d40537c2f45f7",
              LLM_MAX_LENGTH, 16, {**BF16, "chunk_size": 4}),
    ModelSpec("KaLM-Embedding/KaLM-Reranker-V1-Large-R2", "b3c172978a449cdd62c7073961904569fa6bd1d6",
              LLM_MAX_LENGTH, 8, {**BF16, "chunk_size": 4}),
    ModelSpec("nvidia/Nemotron-3.5-Rerank-8B-BF16", "f88f8d9104726747791283ab156d2fcdb29e90a7",
              LLM_MAX_LENGTH, 8, {**BF16, "attn_implementation": "sdpa"}),
]}

EMBEDDERS: dict[str, ModelSpec] = {s.name: s for s in [
    BGE_M3,
    ModelSpec("Qwen/Qwen3-Embedding-4B", "5cf2132abc99cad020ac570b19d031efec650f2b",
              batch_size=16, model_kwargs=BF16, query_prompt="query"),
    ModelSpec("Qwen/Qwen3-Embedding-8B", "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
              batch_size=8, model_kwargs=BF16, query_prompt="query"),
]}
