# Setaccio: confronto con i reranker esistenti

nDCG@10 dopo il riordino dei primi 50 candidati (BM25 + jina-v5-small, RRF), stessi candidati per tutti; input troncati a 512 token. Esterni = media dei 4 benchmark pubblici; giuridici = NanoMuPLeR-it e JuriFindIT. Test A/B sono i nostri (in dominio per il nostro modello e per il teacher Nemotron-8B).

| Modello | Gruppo | Anno | Parametri (M) | Coppie/s | test-A | test-B | NanoBEIR-it | NanoMuPLeR-it | JuriFindIT | MLDR-it | Esterni | Giuridici |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| primo stadio (BM25 + jina-v5-small) | | | | | 0.941 | 0.694 | 0.580 | 0.878 | 0.577 | 0.631 | 0.667 | 0.727 |
| nemotron-3.5-rerank-1b | multilingue | 2026 | 1555 | 70 | 0.983 | 0.909 | 0.656 | 0.988 | 0.721 | 0.581 | 0.736 | 0.855 |
| llama-nemotron-rerank-1b-v2 | multilingue | 2025 | 1236 | 61 | 0.972 | 0.866 | 0.639 | 0.981 | 0.723 | 0.567 | 0.728 | 0.852 |
| zerank-1-small | multilingue | 2025 | 1721 | 16 | 0.980 | 0.860 | 0.629 | 0.956 | 0.746 | 0.557 | 0.722 | 0.851 |
| bge-reranker-v2-m3 | multilingue | 2024 | 568 | 202 | 0.983 | 0.821 | 0.641 | 0.963 | 0.666 | 0.592 | 0.715 | 0.814 |
| bge-reranker-v2-m3-italian | italiano | 2026 | 568 | 202 | 0.985 | 0.833 | 0.637 | 0.969 | 0.660 | 0.593 | 0.715 | 0.815 |
| **setaccio-v2** | nostro v2 | 2026 | 135 | 115 | 0.982 | 0.914 | 0.573 | 0.974 | 0.630 | 0.553 | 0.683 | 0.802 |
| setaccio-v1 | nostro | 2026 | 135 | 115 | 0.982 | 0.905 | 0.575 | 0.970 | 0.615 | 0.561 | 0.680 | 0.793 |
| modernbert-it-lighton | controllo | 2026 | 135 | 115 | 0.962 | 0.804 | 0.577 | 0.945 | 0.634 | 0.531 | 0.672 | 0.790 |
| vincolle-bert-italian | italiano | 2026 | 135 | 115 | 0.797 | 0.673 | 0.486 | 0.927 | 0.495 | 0.364 | 0.568 | 0.711 |

## Bootstrap appaiato: setaccio-v2 contro ciascun modello

Differenza di nDCG@10 (nostro meno l'altro), IC 95%; * = IC che esclude lo zero.

| Contro | test-A | test-B | NanoBEIR-it | NanoMuPLeR-it | JuriFindIT | MLDR-it |
|---|---|---|---|---|---|---|
| nemotron-3.5-rerank-1b | -0.001 | +0.005 | -0.082* | -0.014* | -0.091* | -0.027 |
| llama-nemotron-rerank-1b-v2 | +0.010 | +0.048* | -0.066* | -0.007 | -0.093* | -0.014 |
| zerank-1-small | +0.002 | +0.054* | -0.056* | +0.018 | -0.116* | -0.004 |
| bge-reranker-v2-m3 | -0.001 | +0.093* | -0.067* | +0.011 | -0.036* | -0.039* |
| bge-reranker-v2-m3-italian | -0.003 | +0.081* | -0.064* | +0.005 | -0.030 | -0.039* |
| setaccio-v1 | -0.000 | +0.009 | -0.002 | +0.004 | +0.015 | -0.008 |
| modernbert-it-lighton | +0.020* | +0.110* | -0.003 | +0.029* | -0.004 | +0.023 |
| vincolle-bert-italian | +0.185* | +0.241* | +0.087* | +0.047* | +0.135* | +0.190* |
