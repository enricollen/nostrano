# Setaccio: confronto con i reranker esistenti

nDCG@10 dopo il riordino dei primi 50 candidati (BM25 + bge-m3, RRF), stessi candidati per tutti; input troncati a 512 token. Esterni = media dei 4 benchmark pubblici; giuridici = NanoMuPLeR-it e JuriFindIT. Test A/B sono i nostri (in dominio per il nostro modello e per il teacher Nemotron-8B).

| Modello | Gruppo | Anno | Parametri (M) | Coppie/s | test-A | test-B | NanoBEIR-it | NanoMuPLeR-it | JuriFindIT | MLDR-it | Esterni | Giuridici |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| primo stadio (BM25 + bge-m3) | | | | | 0.933 | 0.692 | 0.565 | 0.893 | 0.564 | 0.619 | 0.660 | 0.728 |
| nemotron-3.5-rerank-1b | multilingue | 2026 | 1555 | 66 | 0.980 | 0.914 | 0.651 | 0.983 | 0.712 | 0.584 | 0.733 | 0.847 |
| llama-nemotron-rerank-1b-v2 | multilingue | 2025 | 1236 | 61 | 0.970 | 0.870 | 0.637 | 0.977 | 0.710 | 0.570 | 0.723 | 0.843 |
| zerank-1-small | multilingue | 2025 | 1721 | 17 | 0.978 | 0.871 | 0.621 | 0.954 | 0.725 | 0.569 | 0.717 | 0.839 |
| bge-reranker-v2-m3 | multilingue | 2024 | 568 | 200 | 0.980 | 0.826 | 0.636 | 0.958 | 0.661 | 0.593 | 0.712 | 0.810 |
| bge-reranker-v2-m3-italian | italiano | 2026 | 568 | 202 | 0.981 | 0.837 | 0.636 | 0.965 | 0.656 | 0.590 | 0.712 | 0.810 |
| jina-reranker-v3 | multilingue | 2025 | 597 | 12 | 0.978 | 0.864 | 0.625 | 0.939 | 0.680 | 0.581 | 0.706 | 0.809 |
| mxbai-rerank-large-v2 | multilingue | 2025 | 1544 | 46 | 0.930 | 0.787 | 0.628 | 0.952 | 0.683 | 0.534 | 0.699 | 0.817 |
| **setaccio-v2** | nostro v2 | 2026 | 135 | 115 | 0.979 | 0.915 | 0.568 | 0.968 | 0.626 | 0.554 | 0.679 | 0.797 |
| horizon-multilingual-base | multilingue | 2026 | 308 | 124 | 0.973 | 0.850 | 0.589 | 0.966 | 0.630 | 0.524 | 0.677 | 0.798 |
| setaccio-v1 | nostro | 2026 | 135 | 115 | 0.979 | 0.910 | 0.572 | 0.965 | 0.604 | 0.559 | 0.675 | 0.784 |
| qwen3-reranker-0.6b | multilingue | 2025 | 596 | 82 | 0.930 | 0.775 | 0.601 | 0.950 | 0.651 | 0.472 | 0.669 | 0.801 |
| modernbert-it-lighton | controllo | 2026 | 135 | 115 | 0.957 | 0.807 | 0.574 | 0.939 | 0.622 | 0.527 | 0.665 | 0.780 |
| kalm-reranker-nano-r2 | multilingue | 2025 | 786 | 156 | 0.957 | 0.741 | 0.603 | 0.891 | 0.580 | 0.568 | 0.661 | 0.736 |
| horizon-multilingual-small | multilingue | 2026 | 141 | 238 | 0.966 | 0.808 | 0.565 | 0.935 | 0.615 | 0.517 | 0.658 | 0.775 |
| mxbai-rerank-base-v2 | multilingue | 2025 | 494 | 130 | 0.904 | 0.679 | 0.561 | 0.927 | 0.622 | 0.516 | 0.657 | 0.774 |
| bge-reranker-large | multilingue | 2023 | 560 | 205 | 0.867 | 0.744 | 0.552 | 0.919 | 0.647 | 0.380 | 0.625 | 0.783 |
| bert-multilingual-msmarco | multilingue | 2020 | 167 | 170 | 0.928 | 0.685 | 0.560 | 0.850 | 0.549 | 0.526 | 0.621 | 0.700 |
| gte-multilingual-reranker | multilingue | 2024 | 306 | 392 | 0.951 | 0.800 | 0.593 | 0.852 | 0.565 | 0.469 | 0.620 | 0.709 |
| jina-reranker-v2-multilingual | multilingue | 2024 | 278 | 439 | 0.935 | 0.783 | 0.611 | 0.703 | 0.602 | 0.505 | 0.605 | 0.652 |
| osiria-minilm-l12-italian | italiano | 2023 | 33 | 386 | 0.943 | 0.666 | 0.558 | 0.927 | 0.455 | 0.387 | 0.582 | 0.691 |
| mmarco-mMiniLMv2-L12 | multilingue | 2022 | 118 | 392 | 0.945 | 0.667 | 0.560 | 0.926 | 0.456 | 0.383 | 0.581 | 0.691 |
| vincolle-bert-italian | italiano | 2026 | 135 | 115 | 0.793 | 0.678 | 0.484 | 0.922 | 0.477 | 0.364 | 0.562 | 0.699 |

## Bootstrap appaiato: setaccio-v2 contro ciascun modello

Differenza di nDCG@10 (nostro meno l'altro), IC 95%; * = IC che esclude lo zero.

| Contro | test-A | test-B | NanoBEIR-it | NanoMuPLeR-it | JuriFindIT | MLDR-it |
|---|---|---|---|---|---|---|
| nemotron-3.5-rerank-1b | -0.001 | +0.001 | -0.083* | -0.015* | -0.086* | -0.030 |
| llama-nemotron-rerank-1b-v2 | +0.009 | +0.044* | -0.069* | -0.009 | -0.083* | -0.016 |
| zerank-1-small | +0.001 | +0.044* | -0.053* | +0.014 | -0.098* | -0.015 |
| bge-reranker-v2-m3 | -0.001 | +0.089* | -0.068* | +0.009 | -0.034* | -0.039* |
| bge-reranker-v2-m3-italian | -0.003 | +0.078* | -0.068* | +0.003 | -0.030 | -0.035* |
| jina-reranker-v3 | +0.000 | +0.051* | -0.057* | +0.029* | -0.054* | -0.027 |
| mxbai-rerank-large-v2 | +0.048* | +0.128* | -0.060* | +0.016 | -0.057* | +0.020 |
| horizon-multilingual-base | +0.006 | +0.065* | -0.021* | +0.001 | -0.003 | +0.030 |
| setaccio-v1 | -0.000 | +0.005 | -0.004 | +0.003 | +0.022* | -0.005 |
| qwen3-reranker-0.6b | +0.049* | +0.140* | -0.034* | +0.017* | -0.025 | +0.083* |
| modernbert-it-lighton | +0.021* | +0.108* | -0.006 | +0.029* | +0.004 | +0.028 |
| kalm-reranker-nano-r2 | +0.022* | +0.174* | -0.035* | +0.077* | +0.046* | -0.014 |
| horizon-multilingual-small | +0.012* | +0.107* | +0.003 | +0.033* | +0.011 | +0.037* |
| mxbai-rerank-base-v2 | +0.074* | +0.236* | +0.006 | +0.041* | +0.005 | +0.038* |
| bge-reranker-large | +0.111* | +0.172* | +0.016 | +0.049* | -0.021 | +0.174* |
| bert-multilingual-msmarco | +0.050* | +0.230* | +0.008 | +0.118* | +0.077* | +0.028 |
| gte-multilingual-reranker | +0.028* | +0.115* | -0.025* | +0.116* | +0.061* | +0.085* |
| jina-reranker-v2-multilingual | +0.043* | +0.132* | -0.043* | +0.265* | +0.025 | +0.049* |
| osiria-minilm-l12-italian | +0.036* | +0.249* | +0.010 | +0.041* | +0.172* | +0.168* |
| mmarco-mMiniLMv2-L12 | +0.033* | +0.248* | +0.008 | +0.042* | +0.170* | +0.171* |
| vincolle-bert-italian | +0.185* | +0.237* | +0.084* | +0.046* | +0.150* | +0.190* |
