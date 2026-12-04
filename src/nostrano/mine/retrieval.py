"""Hybrid retriever over the passage corpus: BM25 (Italian stemming) + a dense embedder, fused with RRF.

Retrieves candidates for negatives and the retrievability filters. The embedder
and the reranker are ``ModelSpec``s (default: bge-m3 and bge-reranker-v2-m3); the
candidates for the model comparison are in ``nostrano.mine.models``.
Default embedder: Qwen3-Embedding-8B (chosen with that comparison).
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

import bm25s
import numpy as np
import Stemmer
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

log = logging.getLogger(__name__)

MAX_LENGTH = 512
RRF_K = 60


@dataclass(frozen=True)
class ModelSpec:
    """A Hugging Face model pinned to a revision, with how to load and call it."""

    repo: str
    revision: str
    max_length: int = MAX_LENGTH
    batch_size: int = 64
    model_kwargs: dict = field(default_factory=dict)
    query_prompt: str | None = None  # embedders: sentence-transformers prompt name for queries

    @property
    def name(self) -> str:
        return self.repo.rsplit("/", 1)[-1].lower()


BGE_M3 = ModelSpec("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181",
                   model_kwargs={"torch_dtype": torch.float16})
# Selected by comparing candidate models; the pilot used BGE_M3.
EMBEDDER = ModelSpec("Qwen/Qwen3-Embedding-8B", "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
                     batch_size=8, model_kwargs={"dtype": torch.bfloat16}, query_prompt="query")
RERANKER = ModelSpec("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
                     model_kwargs={"torch_dtype": torch.float16})


def corpus_digest(ids: list[str], texts: list[str]) -> str:
    """Short content hash: the dense-vector cache is valid only for the exact same corpus."""
    h = hashlib.sha1()
    for i, t in zip(ids, texts):
        h.update(i.encode())
        h.update(t.encode())
    return h.hexdigest()[:12]


class HybridRetriever:
    def __init__(self, ids: list[str], texts: list[str], cache_dir: Path, embedder: ModelSpec = EMBEDDER):
        self.ids = ids
        self.embedder = embedder
        self._stemmer = Stemmer.Stemmer("italian")
        self._bm25 = bm25s.BM25()
        self._bm25.index(bm25s.tokenize(texts, stopwords="it", stemmer=self._stemmer, show_progress=False),
                         show_progress=False)
        self._encoder = SentenceTransformer(embedder.repo, revision=embedder.revision,
                                            model_kwargs=embedder.model_kwargs)
        self._encoder.max_seq_length = embedder.max_length
        self._doc_vectors = self._load_or_encode(
            texts, cache_dir / f"{embedder.name}_{corpus_digest(ids, texts)}.npy")

    def _load_or_encode(self, texts: list[str], path: Path) -> np.ndarray:
        if path.exists():
            return np.load(path)
        log.info("codifica densa di %d passaggi", len(texts))
        vectors = self.encode(texts)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
        return vectors

    def encode(self, texts: list[str], prompt_name: str | None = None) -> np.ndarray:
        return self._encoder.encode(texts, batch_size=self.embedder.batch_size, normalize_embeddings=True,
                                    prompt_name=prompt_name, convert_to_numpy=True,
                                    show_progress_bar=False).astype(np.float32)

    def rankings(self, queries: list[str], depth: int = 200) -> tuple[np.ndarray, np.ndarray]:
        """BM25 and dense rankings (corpus indices, best first), ``depth`` per query."""
        depth = min(depth, len(self.ids))
        tokens = bm25s.tokenize(queries, stopwords="it", stemmer=self._stemmer, show_progress=False)
        bm25_idx, _ = self._bm25.retrieve(tokens, k=depth, show_progress=False)
        dense_scores = self.encode(queries, self.embedder.query_prompt) @ self._doc_vectors.T
        return bm25_idx, np.argsort(-dense_scores, axis=1)[:, :depth]

    def search(self, queries: list[str], k: int = 100, depth: int = 200) -> list[list[str]]:
        """Top-``k`` passage ids per query, by reciprocal rank fusion of BM25 and dense rankings."""
        bm25_idx, dense_idx = self.rankings(queries, depth)
        return [[self.ids[i] for i in rrf(lexical, dense, k)] for lexical, dense in zip(bm25_idx, dense_idx)]


def rrf(lexical, dense, k: int) -> list[int]:
    """Reciprocal rank fusion of two rankings of corpus indices: the top ``k`` indices."""
    fused: dict[int, float] = {}
    for ranking in (lexical, dense):
        for rank, doc in enumerate(ranking):
            fused[int(doc)] = fused.get(int(doc), 0.0) + 1.0 / (RRF_K + rank + 1)
    return sorted(fused, key=fused.get, reverse=True)[:k]


class Reranker:
    def __init__(self, spec: ModelSpec = RERANKER):
        self.spec = spec
        self._model = CrossEncoder(spec.repo, revision=spec.revision, max_length=spec.max_length,
                                   trust_remote_code=True, model_kwargs=spec.model_kwargs)

    def logits_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Raw relevance logits of (query, passage) pairs (LLM rerankers: logit(yes) - logit(no))."""
        scores = self._model.predict(pairs, batch_size=self.spec.batch_size,
                                     activation_fn=torch.nn.Identity(), show_progress_bar=False)
        return [float(s) for s in scores]

    def logits(self, query: str, texts: list[str]) -> list[float]:
        return self.logits_pairs([(query, t) for t in texts])

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Relevance in [0, 1] (sigmoid of the logit)."""
        return [round(float(torch.sigmoid(torch.tensor(x))), 5) for x in self.logits(query, texts)]
