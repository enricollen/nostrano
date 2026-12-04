"""External Italian retrieval benchmarks, for embedding models.

Each loader returns (queries, corpus, relevant): {id: text}, {id: text}, {query id: {doc ids}}.
NanoBEIR-it is evaluated with sentence-transformers' NanoBEIREvaluator instead (13 small sets).
The documents of JuriFindIT and MLDR-it were excluded from our corpus in M1.
"""

from __future__ import annotations

import ast
import gzip
import json

import pandas as pd
from huggingface_hub import hf_hub_download

NANOBEIR_IT = "lightonai/NanoBEIR-it"


def _parquet(repo: str, path: str) -> pd.DataFrame:
    return pd.read_parquet(hf_hub_download(repo, path, repo_type="dataset"))


def nanomupler_it():
    """EU law in Italian (hakari-bench/NanoMuPLeR, subset it): 200 queries, 10,000 passages."""
    repo = "hakari-bench/NanoMuPLeR"
    corpus = dict(zip(*_parquet(repo, "corpus/it-00000-of-00001.parquet")[["_id", "text"]].T.values))
    queries = dict(zip(*_parquet(repo, "queries/it-00000-of-00001.parquet")[["_id", "text"]].T.values))
    relevant: dict[str, set[str]] = {}
    for q, d in _parquet(repo, "qrels/it-00000-of-00001.parquet")[["query-id", "corpus-id"]].values:
        relevant.setdefault(str(q), set()).add(str(d))
    return {str(k): v for k, v in queries.items()}, {str(k): v for k, v in corpus.items()}, relevant


def jurifindit():
    """Italian statutory retrieval (jurifindit/JuriFindIT, CC BY-NC-SA: evaluation only): validation, 179 questions.

    The corpus is a tree of legal text nodes; nodes without real text (e.g. file roots) are kept,
    they simply never match.
    """
    repo = "jurifindit/JuriFindIT"
    nodes = _parquet(repo, "corpus/corpus.parquet")
    corpus = {str(i): str(c) for i, c in zip(nodes["id"], nodes["content"])}
    questions = _parquet(repo, "questions/validation.parquet")
    queries, relevant = {}, {}
    for n, (q, ids) in enumerate(zip(questions["question"], questions["relevant_doc_ids"])):
        queries[f"q{n}"] = q
        ids = ast.literal_eval(ids) if isinstance(ids, str) else list(ids)
        relevant[f"q{n}"] = {str(i) for i in ids}
    return queries, corpus, relevant


def mldr_it():
    """Long Wikipedia documents (Shitao/MLDR, it, test): 200 queries; documents are truncated by the model."""
    repo = "Shitao/MLDR"
    corpus = {}
    with gzip.open(hf_hub_download(repo, "mldr-v1.0-it/corpus.jsonl.gz", repo_type="dataset"), "rt") as f:
        for line in f:
            d = json.loads(line)
            corpus[d["docid"]] = d["text"]
    queries, relevant = {}, {}
    with gzip.open(hf_hub_download(repo, "mldr-v1.0-it/test.jsonl.gz", repo_type="dataset"), "rt") as f:
        for line in f:
            q = json.loads(line)
            queries[q["query_id"]] = q["query"]
            relevant[q["query_id"]] = {p["docid"] for p in q["positive_passages"]}
    return queries, corpus, relevant


BENCHMARKS = {"NanoMuPLeR-it": nanomupler_it, "JuriFindIT": jurifindit, "MLDR-it": mldr_it}
