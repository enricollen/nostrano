# Nostrano and Setaccio

Two resources for Italian information retrieval.

- **Nostrano** ("homegrown"): a retrieval and RAG dataset built from texts originally written in Italian, not translated: Italian Wikipedia and national legislation from Normattiva.
  - Questions are generated locally with Qwen 3.8 27B.
  - Hard negatives are scored by a reranker teacher (Nemotron-3.5-Rerank-8B).
  - The test split is reviewed.
  - Four subsets: A, retrieval; B, reasoning questions; C, conversations with query rewrites; D, typed decisions for RAG.
- **Setaccio** ("sieve"): a monolingual Italian cross-encoder reranker (Italian-ModernBERT, 135M parameters), distilled from the teacher on Nostrano.

| What | Name |
|---|---|
| Paper | [Nostrano: Native Italian Retrieval Data and a Compact Reranker Trained on It](https://arxiv.org/abs/2612.08384) (arXiv:2612.08384) |
| Dataset (Hugging Face) | [`enricollen/nostrano`](https://huggingface.co/datasets/enricollen/nostrano) |
| Reranker (Hugging Face) | [`enricollen/setaccio-reranker-base`](https://huggingface.co/enricollen/setaccio-reranker-base) |
| Interactive demo | [Setaccio on Hugging Face Spaces](https://huggingface.co/spaces/enricollen/Setaccio-demo) |
| Python package | `nostrano` |

The cards in `cards/` describe data, training, evaluation and limitations. In the reports, the two reranker versions are `setaccio-v1` (teacher temperature 0.525) and `setaccio-v2` (sharper teacher, 0.36). The published model is v2.

## Layout

| Path | Content |
|---|---|
| `src/nostrano/` | library: corpus, generation, filters, negative mining, judgments, splits, training and benchmark helpers |
| `scripts/m1/` | source download and corpus building |
| `scripts/m3/`, `scripts/pipeline/` | run preparation, generation, mining, decisions, splits, test review, publication, quality report |
| `scripts/review/` | LLM review of the test split and human check of its objections |
| `scripts/compare/` | choice of the teacher and of the mining embedding |
| `scripts/m5/`, `scripts/m4/` | dataset comparisons on embedding models (e5-small) and ColBERT (ItColBERT) |
| `scripts/reranker/` | Setaccio: training, first-stage candidates, comparison with other rerankers, speed, report |
| `scripts/pub/` | pre-release checks (benchmark contamination) |
| `configs/` | sources, personas, prompts |
| `cards/` | Hugging Face cards of the dataset and of the reranker |
| `demo/setaccio/` | browser-only reranker demo and ONNX export |
| `paper/` | LaTeX source and figures of the preprint |
| `results/` | reports and comparison results (in Italian) |
| `docs/licenze.md` | dataset and model licensing notes (in Italian) |

## Setup

- **Python:** managed with `uv` (`pyproject.toml`, `uv.lock`).
- **Generation:** needs an OpenAI-compatible server for Qwen 3.8 27B (llama.cpp) at `NOSTRANO_LLM_URL` (default `http://127.0.0.1:8090`).
- **Not in the repository:** data and model weights.

Tests: `uv run pytest -q tests`.

## Citation

```bibtex
@misc{nello2026nostrano,
  title         = {Nostrano: Native Italian Retrieval Data and a Compact Reranker Trained on It},
  author        = {Nello, Enrico},
  year          = {2026},
  eprint        = {2612.08384},
  archivePrefix = {arXiv},
  primaryClass  = {cs.IR},
  url           = {https://arxiv.org/abs/2612.08384}
}
```

## License

Code: Apache-2.0. The dataset and the model have their own licenses, described in their cards.
