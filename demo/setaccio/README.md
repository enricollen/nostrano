---
title: Setaccio
emoji: 🔎
colorFrom: green
colorTo: yellow
sdk: static
app_file: index.html
short_description: Italian reranking with editable passages and score details
license: apache-2.0
models:
  - enricollen/setaccio-reranker-base
datasets:
  - enricollen/nostrano
tags:
  - italian
  - reranker
  - cross-encoder
  - webassembly
---

# Setaccio — demo interattiva

Prova [Setaccio](https://huggingface.co/enricollen/setaccio-reranker-base), un cross-encoder italiano da 135 milioni di parametri addestrato su [Nostrano](https://huggingface.co/datasets/enricollen/nostrano).

- **Riordina:** scrivi una domanda, modifica i passaggi nel corpus e confronta l'ordine in ingresso con il ranking del modello.
- **Come nasce il punteggio:** ispeziona una coppia domanda–passaggio, la lunghezza effettiva dell'input, l'eventuale troncamento e il logit. La sigmoide non è una probabilità calibrata. I token mostrano l'input, non il loro contributo al punteggio.

La demo riordina solo i passaggi forniti, non cerca nuovi documenti. Gli esempi sono illustrativi e non costituiscono consulenza legale.

Il modello gira nel browser con WebAssembly, senza inviare domande o passaggi a un server. Al primo utilizzo scarica la variante ONNX INT8 (~137 MB). Richiede un browser recente; i punteggi possono differire da quelli del checkpoint originale.

Paper: [arXiv:2612.08384](https://arxiv.org/abs/2612.08384). Codice: [enricollen/nostrano](https://github.com/enricollen/nostrano/tree/main/demo/setaccio). Ispirato alla [demo di ItColBERT](https://huggingface.co/spaces/enricollen/ItColBERT-demo).

## Esecuzione locale

Copia i file di questa cartella in una directory di staging, quindi genera gli asset del modello su CPU. L'export richiede PyTorch, Transformers, ONNX e ONNX Runtime.

```sh
python export_onnx.py --out models/setaccio
python -m http.server 8000
```

Apri `http://localhost:8000`. Gli asset generati non vanno nel repository GitHub.
