"""Small Italian embedding (M5): build a SentenceTransformer from Italian-ModernBERT with fewer layers.

In transformers 5 each ModernBERT layer takes its attention type (global or sliding window) from
``config.layer_types[layer_idx]``; pruning keeps that list in step with the kept layers, so every
layer keeps the attention it was pre-trained with, also after save and reload. Layer 0 is always
kept: it is the only one without the pre-attention norm.
"""

from __future__ import annotations

import torch
from sentence_transformers import SentenceTransformer, models

BASE = "DeepMount00/Italian-ModernBERT-base"
DIM = 384  # output size, like paraphrase-multilingual-MiniLM-L12-v2


def keep_layers(n_layers: int, n_keep: int) -> list[int]:
    """Evenly spread original layer indices, always with the first and the last."""
    if not 1 <= n_keep <= n_layers:
        raise ValueError(f"cannot keep {n_keep} of {n_layers} layers")
    if n_keep == 1:
        return [0]
    return sorted({round(i * (n_layers - 1) / (n_keep - 1)) for i in range(n_keep)})


def prune(encoder, n_keep: int) -> list[int]:
    """Keep ``n_keep`` layers of a ModernBERT encoder in place; returns the original indices."""
    config = encoder.config
    layers = keep_layers(config.num_hidden_layers, n_keep)
    encoder.layers = torch.nn.ModuleList(encoder.layers[i] for i in layers)
    for new, layer in enumerate(encoder.layers):
        layer.layer_idx = layer.attn.layer_idx = new
    config.layer_types = [config.layer_types[i] for i in layers]
    config.num_hidden_layers = len(layers)
    return layers


def build(n_layers: int | None = None, base: str = BASE, max_seq_length: int = 512,
          dim: int | None = DIM) -> SentenceTransformer:
    """Italian-ModernBERT, optionally pruned to ``n_layers``, mean pooling, linear projection to ``dim``."""
    word = models.Transformer(base, max_seq_length=max_seq_length)
    if n_layers is not None:
        prune(word.auto_model, n_layers)
    hidden = word.get_word_embedding_dimension()
    modules = [word, models.Pooling(hidden, "mean")]
    if dim is not None:
        modules.append(models.Dense(hidden, dim, activation_function=torch.nn.Identity()))
    return SentenceTransformer(modules=modules)


# --- training data -----------------------------------------------------------


def read_jsonl(path):
    import json
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def corpus_texts(path) -> dict[str, str]:
    return {p["passage_id"]: p["text"] for p in read_jsonl(path)}


def contrastive_rows(records: list[dict], text: dict[str, str], n_negatives: int, seed: int) -> dict[str, list]:
    """(query, positive, negative_1..n): negatives sampled at random among the mined ones.

    Random rather than hardest: the hardest negatives hold most of the residual false negatives.
    """
    import random
    rng = random.Random(seed)
    rows: dict[str, list] = {"query": [], "positive": [], **{f"negative_{i + 1}": [] for i in range(n_negatives)}}
    for r in records:
        if len(r["negatives"]) < n_negatives:
            continue
        rows["query"].append(r["query"])
        rows["positive"].append(text[r["positive"]])
        for i, pid in enumerate(rng.sample(r["negatives"], n_negatives)):
            rows[f"negative_{i + 1}"].append(text[pid])
    return rows


def distillation_rows(records: list[dict], text: dict[str, str], n_negatives: int) -> dict[str, list]:
    """(query, positive, negative_1..n) with ``label`` = teacher logits in the same order."""
    rows: dict[str, list] = {"query": [], "positive": [], **{f"negative_{i + 1}": [] for i in range(n_negatives)},
                             "label": []}
    for r in records:
        if len(r["negatives"]) < n_negatives:
            continue
        rows["query"].append(r["query"])
        rows["positive"].append(text[r["positive"]])
        for i, pid in enumerate(r["negatives"][:n_negatives]):
            rows[f"negative_{i + 1}"].append(text[pid])
        rows["label"].append(r["teacher"]["scores"][: n_negatives + 1])
    return rows
