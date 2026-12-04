# Setaccio: confronto con i reranker esistenti

nDCG@10 dopo il riordino dei primi 50 candidati (BM25 + jina-v5-small, RRF), stessi candidati per tutti; input troncati a 512 token. Esterni = media dei 4 benchmark pubblici; giuridici = NanoMuPLeR-it e JuriFindIT. Test A/B sono i nostri (in dominio per il nostro modello e per il teacher Nemotron-8B). Pesi in bf16 per tutti. Velocità alla pari (scripts/reranker/speed.py): GPU = coppie al secondo in bf16, stesso campione di 5.000 coppie e stesso batch (32), RTX 3090; CPU = secondi per riordinare i 50 candidati di una domanda, float32, 8 thread, mediana su 10 domande (solo modelli fino a ~650M). jina-reranker-v3 è listwise (tutti i candidati in un solo input): la sua velocità non è confrontabile coppia per coppia.

| Modello | Gruppo | Anno | Parametri (M) | GPU coppie/s | CPU s/domanda | test-A | test-B | NanoBEIR-it | NanoMuPLeR-it | JuriFindIT | MLDR-it | Esterni | Giuridici |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| primo stadio (BM25 + jina-v5-small) | | | | | | 0.941 | 0.694 | 0.580 | 0.878 | 0.577 | 0.631 | 0.667 | 0.727 |
| nemotron-3.5-rerank-1b | multilingue | 2026 | 1555 | 70 |  | 0.983 | 0.909 | 0.656 | 0.988 | 0.721 | 0.581 | 0.736 | 0.855 |
| llama-nemotron-rerank-1b-v2 | multilingue | 2025 | 1236 | 62 |  | 0.972 | 0.866 | 0.639 | 0.981 | 0.723 | 0.567 | 0.728 | 0.852 |
| zerank-1-small | multilingue | 2025 | 1721 | 18 |  | 0.980 | 0.860 | 0.629 | 0.956 | 0.746 | 0.557 | 0.722 | 0.851 |
| bge-reranker-v2-m3 | multilingue | 2024 | 568 | 208 | 17.4 | 0.983 | 0.821 | 0.641 | 0.963 | 0.666 | 0.592 | 0.715 | 0.814 |
| bge-reranker-v2-m3-italian | italiano | 2026 | 568 | 204 | 17.3 | 0.985 | 0.833 | 0.637 | 0.969 | 0.660 | 0.593 | 0.715 | 0.815 |
| **setaccio-v2** | nostro v2 | 2026 | 135 | 304 | 7.6 | 0.982 | 0.913 | 0.573 | 0.975 | 0.629 | 0.550 | 0.682 | 0.802 |
| setaccio-v1 | nostro | 2026 | 135 | 312 | 7.6 | 0.982 | 0.905 | 0.576 | 0.971 | 0.614 | 0.564 | 0.681 | 0.793 |
| modernbert-it-lighton | controllo | 2026 | 135 | 312 | 7.5 | 0.964 | 0.803 | 0.577 | 0.943 | 0.633 | 0.532 | 0.671 | 0.788 |
| vincolle-bert-italian | italiano | 2026 | 135 | 304 | 7.5 | 0.796 | 0.673 | 0.485 | 0.930 | 0.497 | 0.359 | 0.568 | 0.713 |

## Bootstrap appaiato: setaccio-v2 contro ciascun modello

Differenza di nDCG@10 (nostro meno l'altro), IC 95%; * = IC che esclude lo zero.

| Contro | test-A | test-B | NanoBEIR-it | NanoMuPLeR-it | JuriFindIT | MLDR-it |
|---|---|---|---|---|---|---|
| nemotron-3.5-rerank-1b | -0.001 | +0.005 | -0.083* | -0.014* | -0.092* | -0.030 |
| llama-nemotron-rerank-1b-v2 | +0.010 | +0.047* | -0.066* | -0.007 | -0.094* | -0.017 |
| zerank-1-small | +0.002 | +0.054* | -0.056* | +0.019 | -0.117* | -0.007 |
| bge-reranker-v2-m3 | -0.001 | +0.093* | -0.068* | +0.012 | -0.036* | -0.042* |
| bge-reranker-v2-m3-italian | -0.003 | +0.080* | -0.065* | +0.005 | -0.031 | -0.043* |
| setaccio-v1 | -0.000 | +0.008 | -0.003 | +0.004 | +0.015 | -0.014 |
| modernbert-it-lighton | +0.018* | +0.110* | -0.004 | +0.031* | -0.004 | +0.018 |
| vincolle-bert-italian | +0.186* | +0.241* | +0.087* | +0.045* | +0.132* | +0.191* |
