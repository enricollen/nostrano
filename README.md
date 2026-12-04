# Nostrano e Setaccio

Due contributi per l'information retrieval in italiano.

- **Nostrano**: un dataset per l'IR nato in italiano, non tradotto. Testi di Wikipedia e della normativa italiana (Normattiva), domande generate in locale con Qwen 3.8 27B, negativi difficili con i punteggi di un reranker teacher (Nemotron-3.5-Rerank-8B). Quattro parti:
  - A, retrieval;
  - B, domande che richiedono ragionamento;
  - C, conversazioni;
  - D, decisioni tipizzate per RAG.

  Il test è rivisto.
- **Setaccio**: un reranker cross-encoder monolingua italiano (Italian-ModernBERT, 135M parametri), distillato dal teacher sui dati di Nostrano.

| Cosa | Nome |
|---|---|
| Repository | `enricollen/nostrano` |
| Pacchetto Python | `nostrano` |
| Dataset (Hugging Face) | `enricollen/nostrano` (versioni con i tag `v0`, `v1`, ...) |
| Reranker (Hugging Face) | `enricollen/setaccio-reranker-base` |

Nei rapporti le due versioni del reranker sono `setaccio-v1` (teacher a temperatura 1) e `setaccio-v2` (teacher più deciso, temperatura 0,36): quella pubblicata è la v2.

## Struttura

| Cartella | Contenuto |
|---|---|
| `src/nostrano/` | libreria: corpus, generazione, filtri, mining dei negativi, giudizi, split, addestramento, benchmark |
| `scripts/m1/` | download delle fonti e costruzione del corpus |
| `scripts/m3/`, `scripts/pipeline/` | preparazione della corsa, generazione, mining, decisioni, split, revisione del test, pubblicazione, rapporto di qualità |
| `scripts/review/` | revisione del test con un LLM e verifica umana delle obiezioni |
| `scripts/compare/` | scelta del teacher e dell'embedding del mining |
| `scripts/m5/`, `scripts/m4/` | confronti fra dataset su embedding (e5-small) e ColBERT (ItColBERT) |
| `scripts/reranker/` | Setaccio: addestramento, candidati del primo stadio, confronto con gli altri reranker, rapporto |
| `scripts/pub/` | controlli prima della pubblicazione (contaminazione dei benchmark) |
| `configs/` | fonti, personas, prompt |
| `scheda/` | scheda del dataset |
| `results/` | rapporti e risultati dei confronti |
| `docs/licenze.md` | verifiche delle licenze di dati e modelli |

## Ambiente

Python gestito con `uv` (`pyproject.toml`, `uv.lock`). La generazione richiede un server compatibile OpenAI che serva Qwen 3.8 27B (llama.cpp), all'indirizzo in `NOSTRANO_LLM_URL` (predefinito `http://127.0.0.1:8090`). I dati e i modelli non sono nel repository.

Test: `uv run pytest -q tests`.
