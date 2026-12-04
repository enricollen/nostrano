"""Reranker benchmark, step 2: every reranker reorders the same candidates (scripts/reranker/candidates.py).

Per model: the score of each (query, candidate) pair, then per-query nDCG@10 (binary relevance) on
every benchmark set, pairs per second and parameters. One file per model in
results/reranker/per_query/<name>.json (skipped if present, so the run can be resumed or extended);
a model that fails to load or score is logged and skipped. Inputs truncated to 512 tokens and weights
in bf16 for every model.

Kinds: "ce" = sentence-transformers CrossEncoder (also the LLM rerankers that ship a template, which
score logit(yes) - logit(no)); "jina" = jina-reranker-v3/v3.5 listwise model.rerank();
"nemotron-v2" = llama-nemotron-rerank-1b-v2 with its "question: ... passage: ..." template.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

CANDIDATES = Path("/mnt/e/it-ir-data/reranker/candidates")
OUT = Path("results/reranker/per_query")
MAX_LENGTH = 512
BF16 = {"dtype": torch.bfloat16}
OURS = Path("/mnt/e/it-ir-data/reranker/models")
DEVICE = os.environ.get("RERANK_DEVICE", "cuda")  # "cpu" only for load tests


@dataclass
class Spec:
    name: str
    repo: str
    kind: str = "ce"
    batch: int = 64
    kwargs: dict = field(default_factory=lambda: dict(BF16))
    year: int = 0
    group: str = ""
    large: bool = False  # 4B and up: evaluated only with --large (out of scope of the main comparison)
    broken: str = ""  # why the model is left out of the default run (still runnable with --only)


MODELS = [
    # ours
    Spec("setaccio-v1", str(OURS / "setaccio-v1/final"), year=2026, group="nostro"),
    Spec("setaccio-v2", str(OURS / "setaccio-v2-t0.36/final"), year=2026, group="nostro v2"),
    Spec("modernbert-it-lighton", str(OURS / "lighton-modernbert/final"), year=2026, group="controllo"),
    # Italian rerankers already on the Hub
    Spec("vincolle-bert-italian", "vincolle/reranker-bert-italian-uncased-mmarco-mnrl", year=2026, group="italiano"),
    Spec("bge-reranker-v2-m3-italian", "albertobarnabo/bge-reranker-v2-m3-italian", batch=32, kwargs=BF16,
         year=2026, group="italiano"),
    Spec("osiria-minilm-l12-italian", "osiria/minilm-l12-h384-italian-cross-encoder", year=2023, group="italiano"),
    # multilingual, older
    Spec("bert-multilingual-msmarco", "amber-tech/bert-multilingual-passage-reranking-msmarco", year=2020,
         group="multilingue"),
    Spec("mmarco-mMiniLMv2-L12", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", year=2022, group="multilingue"),
    Spec("bge-reranker-large", "BAAI/bge-reranker-large", batch=32, kwargs=BF16, year=2023, group="multilingue"),
    # multilingual, 2024
    Spec("bge-reranker-v2-m3", "BAAI/bge-reranker-v2-m3", batch=32, kwargs=BF16, year=2024, group="multilingue"),
    Spec("jina-reranker-v2-multilingual", "jinaai/jina-reranker-v2-base-multilingual", batch=32, kwargs=BF16,
         year=2024, group="multilingue"),
    Spec("gte-multilingual-reranker", "Alibaba-NLP/gte-multilingual-reranker-base", batch=32, kwargs=BF16,
         year=2024, group="multilingue"),
    # multilingual, 2025-2026, small
    Spec("horizon-multilingual-small", "Horizon-Labs/multilingual-reranker-small", year=2026, group="multilingue"),
    Spec("horizon-multilingual-base", "Horizon-Labs/multilingual-reranker-base", batch=32, year=2026,
         group="multilingue"),
    Spec("mxbai-rerank-base-v2", "mixedbread-ai/mxbai-rerank-base-v2", batch=32, kwargs=BF16, year=2025,
         group="multilingue"),
    Spec("qwen3-reranker-0.6b", "Qwen/Qwen3-Reranker-0.6B", batch=32, kwargs=BF16, year=2025, group="multilingue"),
    Spec("jina-reranker-v3", "jinaai/jina-reranker-v3", kind="jina", year=2025, group="multilingue"),
    Spec("jina-reranker-v3.5", "jinaai/jina-reranker-v3.5", kind="jina", year=2026, group="multilingue", broken="remote code incompatible with transformers 5.23 (sliding window causal mask)"),
    Spec("kalm-reranker-nano-r2", "KaLM-Embedding/KaLM-Reranker-V1-Nano-R2", batch=32,
         kwargs={**BF16, "chunk_size": 4}, year=2025, group="multilingue"),
    Spec("llama-nemotron-rerank-1b-v2", "nvidia/llama-nemotron-rerank-1b-v2", kind="nemotron-v2", batch=32,
         year=2025, group="multilingue"),
    Spec("nemotron-3.5-rerank-1b", "nvidia/Nemotron-3.5-Rerank-1B-BF16", batch=16,
         kwargs={**BF16, "attn_implementation": "sdpa"}, year=2026, group="multilingue"),
    # multilingual, large
    Spec("mxbai-rerank-large-v2", "mixedbread-ai/mxbai-rerank-large-v2", batch=16, kwargs=BF16, year=2025,
         group="multilingue"),
    Spec("zerank-1-small", "zeroentropy/zerank-1-small-reranker", batch=16, kwargs=BF16, year=2025,
         group="multilingue"),
    Spec("bge-reranker-v2-gemma", "BAAI/bge-reranker-v2-gemma", batch=16, kwargs=BF16, year=2024,
         group="multilingue", broken="CrossEncoder does not apply its yes-token scoring: nDCG far below the first stage"),
    Spec("kalm-reranker-small-r2", "KaLM-Embedding/KaLM-Reranker-V1-Small-R2", batch=16,
         kwargs={**BF16, "chunk_size": 4}, year=2025, group="multilingue", broken="config fails to load with transformers 5.23"),
    Spec("qwen3-reranker-4b", "Qwen/Qwen3-Reranker-4B", batch=16, kwargs=BF16, year=2025, group="multilingue", large=True),
    Spec("zerank-2", "zeroentropy/zerank-2-reranker", batch=16, kwargs=BF16, year=2025, group="multilingue", large=True),
    Spec("qwen3-reranker-8b", "Qwen/Qwen3-Reranker-8B", batch=8, kwargs=BF16, year=2025, group="multilingue", large=True),
    Spec("kalm-reranker-large-r2", "KaLM-Embedding/KaLM-Reranker-V1-Large-R2", batch=8,
         kwargs={**BF16, "chunk_size": 4}, year=2025, group="multilingue", large=True),
    Spec("nemotron-3.5-rerank-8b", "nvidia/Nemotron-3.5-Rerank-8B-BF16", batch=8,
         kwargs={**BF16, "attn_implementation": "sdpa"}, year=2026, group="teacher", large=True),
]


def _compat_xlm_roberta() -> None:
    """jina-reranker-v2's remote code imports a helper that transformers 5 removed: put it back."""
    from transformers.models.xlm_roberta import modeling_xlm_roberta as m
    if not hasattr(m, "create_position_ids_from_input_ids"):
        def create_position_ids_from_input_ids(input_ids, padding_idx, past_key_values_length=0):
            mask = input_ids.ne(padding_idx).int()
            return ((torch.cumsum(mask, dim=1).type_as(mask) + past_key_values_length) * mask).long() + padding_idx
        m.create_position_ids_from_input_ids = create_position_ids_from_input_ids


class Scorer:
    """score(query, docs) -> one relevance score per document, higher = more relevant."""

    def __init__(self, spec: Spec, device: str = DEVICE, dtype: torch.dtype = torch.bfloat16):
        self.spec, self.device = spec, device
        if spec.kind == "ce":
            from sentence_transformers import CrossEncoder
            _compat_xlm_roberta()
            self.model = CrossEncoder(spec.repo, max_length=MAX_LENGTH, trust_remote_code=True, device=device,
                                      model_kwargs={**spec.kwargs, "dtype": dtype})
            self.params = sum(p.numel() for p in self.model.model.parameters())
        elif spec.kind == "jina":
            from transformers import AutoModel
            self.model = AutoModel.from_pretrained(spec.repo, dtype=dtype, trust_remote_code=True).to(device).eval()
            self.params = sum(p.numel() for p in self.model.parameters())
        elif spec.kind == "nemotron-v2":
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(spec.repo, trust_remote_code=True, padding_side="left")
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
            self.model = AutoModelForSequenceClassification.from_pretrained(
                spec.repo, trust_remote_code=True, dtype=dtype).to(device).eval()
            self.model.config.pad_token_id = self.tok.pad_token_id
            self.params = sum(p.numel() for p in self.model.parameters())
        else:
            raise ValueError(spec.kind)

    @torch.no_grad()
    def score(self, query: str, docs: list[str]) -> list[float]:
        if self.spec.kind == "ce":
            s = self.model.predict([(query, d) for d in docs], batch_size=self.spec.batch,
                                   activation_fn=torch.nn.Identity(), show_progress_bar=False)
            s = np.asarray(s, dtype=np.float32)
            return list(s[:, 1] - s[:, 0] if s.ndim == 2 else s)  # 2-label heads: relevant minus not relevant
        if self.spec.kind == "jina":
            out = [0.0] * len(docs)
            for r in self.model.rerank(query, docs):
                out[r["index"]] = float(r["relevance_score"])
            return out
        texts = [f"question:{query} \n \n passage:{d}" for d in docs]
        out = []
        for i in range(0, len(texts), self.spec.batch):
            enc = self.tok(texts[i:i + self.spec.batch], padding=True, truncation=True, max_length=MAX_LENGTH,
                           return_tensors="pt").to(self.device)
            out += self.model(**enc).logits[:, 0].float().cpu().tolist()
        return out


def ndcg10(ranking: list[str], rel: set[str]) -> float:
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(ranking[:10]) if d in rel)
    return dcg / sum(1 / math.log2(i + 2) for i in range(min(len(rel), 10)))


def evaluate(spec: Spec, benches: dict) -> dict:
    scorer = Scorer(spec)
    result, pairs, start = {}, 0, time.time()
    for bench, sets in benches.items():
        result[bench] = {}
        for name, s in sets.items():
            per_query = {}
            for qid, cands in s["candidates"].items():
                scores = scorer.score(s["queries"][qid], [s["docs"][d] for d in cands])
                ranking = [cands[i] for i in np.argsort(-np.asarray(scores), kind="stable")]
                per_query[qid] = ndcg10(ranking, set(s["relevant"][qid]))
                pairs += len(cands)
            result[bench][name] = per_query
        print(spec.name, bench, round(float(np.mean([np.mean(list(v.values())) for v in result[bench].values()])), 4),
              flush=True)
    seconds = time.time() - start
    return {"modello": spec.repo, "gruppo": spec.group, "anno": spec.year, "parametri": scorer.params, "precisione": "bf16",
            "coppie_al_secondo": round(pairs / seconds, 1), "ndcg@10": result}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", help="model names (default: all)")
    parser.add_argument("--limit", type=int, help="first N queries per set (smoke test, nothing written)")
    parser.add_argument("--large", action="store_true", help="also the 4B+ models")
    parser.add_argument("--candidates", type=Path, default=CANDIDATES)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    benches = {p.stem: json.loads(p.read_text()) for p in sorted(args.candidates.glob("*.json"))}
    if len(benches) < 6:
        raise SystemExit(f"candidati incompleti: {sorted(benches)}")
    if args.limit:
        for sets in benches.values():
            for s in sets.values():
                s["candidates"] = dict(list(s["candidates"].items())[: args.limit])
    args.out.mkdir(parents=True, exist_ok=True)
    for spec in MODELS:
        if args.only and spec.name not in args.only:
            continue
        if (spec.large and not args.large or spec.broken) and not args.only:
            continue
        path = args.out / f"{spec.name}.json"
        if path.exists() and not args.limit:
            continue
        if spec.repo.startswith("/") and not Path(spec.repo).exists():
            print("manca, salto:", spec.name, flush=True)
            continue
        try:
            result = evaluate(spec, benches)
        except Exception:  # one broken model must not stop the others
            print("ERRORE", spec.name, traceback.format_exc()[-1500:], flush=True)
            continue
        finally:
            gc.collect()
            torch.cuda.empty_cache()
        print(spec.name, "parametri", result["parametri"], "coppie/s", result["coppie_al_secondo"], flush=True)
        if not args.limit:
            path.write_text(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
