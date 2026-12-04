# Setaccio: confronto con i reranker esistenti

nDCG@10 dopo il riordino dei primi 50 candidati (BM25 + bge-m3, RRF), stessi candidati per tutti; input troncati a 512 token. Esterni = media dei 4 benchmark pubblici; giuridici = NanoMuPLeR-it e JuriFindIT. Test A/B sono i nostri (in dominio per il nostro modello e per il teacher Nemotron-8B). Pesi in bf16 per tutti. Velocità alla pari (scripts/reranker/speed.py): GPU = coppie al secondo in bf16, stesso campione di 5.000 coppie e stesso batch (32), RTX 3090; CPU = secondi per riordinare i 50 candidati di una domanda, float32, 8 thread, mediana su 10 domande (solo modelli fino a ~650M). jina-reranker-v3 è listwise (tutti i candidati in un solo input): la sua velocità non è confrontabile coppia per coppia.

| Modello | Gruppo | Anno | Parametri (M) | GPU coppie/s | CPU s/domanda | test-A | test-B | NanoBEIR-it | NanoMuPLeR-it | JuriFindIT | MLDR-it | Esterni | Giuridici |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| primo stadio (BM25 + bge-m3) | | | | | | 0.933 | 0.692 | 0.565 | 0.893 | 0.564 | 0.619 | 0.660 | 0.728 |
| nemotron-3.5-rerank-1b | multilingue | 2026 | 1555 | 70 |  | 0.980 | 0.914 | 0.651 | 0.983 | 0.712 | 0.584 | 0.733 | 0.847 |
| llama-nemotron-rerank-1b-v2 | multilingue | 2025 | 1236 | 62 |  | 0.970 | 0.870 | 0.637 | 0.977 | 0.710 | 0.570 | 0.723 | 0.843 |
| zerank-1-small | multilingue | 2025 | 1721 | 18 |  | 0.978 | 0.871 | 0.621 | 0.954 | 0.725 | 0.569 | 0.717 | 0.839 |
| bge-reranker-v2-m3 | multilingue | 2024 | 568 | 208 | 17.4 | 0.980 | 0.826 | 0.636 | 0.958 | 0.661 | 0.593 | 0.712 | 0.810 |
| bge-reranker-v2-m3-italian | italiano | 2026 | 568 | 204 | 17.3 | 0.981 | 0.837 | 0.636 | 0.965 | 0.656 | 0.590 | 0.712 | 0.810 |
| jina-reranker-v3 | multilingue | 2025 | 597 | 14 | 87.0 | 0.978 | 0.864 | 0.625 | 0.939 | 0.680 | 0.581 | 0.706 | 0.809 |
| mxbai-rerank-large-v2 | multilingue | 2025 | 1544 | 46 |  | 0.930 | 0.787 | 0.628 | 0.952 | 0.683 | 0.534 | 0.699 | 0.817 |
| **setaccio-v2** | nostro v2 | 2026 | 135 | 304 | 7.6 | 0.979 | 0.914 | 0.567 | 0.968 | 0.624 | 0.551 | 0.678 | 0.796 |
| horizon-multilingual-base | multilingue | 2026 | 308 | 294 | 7.9 | 0.973 | 0.850 | 0.588 | 0.966 | 0.630 | 0.524 | 0.677 | 0.798 |
| setaccio-v1 | nostro | 2026 | 135 | 312 | 7.6 | 0.979 | 0.910 | 0.572 | 0.966 | 0.605 | 0.560 | 0.676 | 0.785 |
| qwen3-reranker-0.6b | multilingue | 2025 | 596 | 83 | 35.8 | 0.930 | 0.775 | 0.601 | 0.950 | 0.651 | 0.472 | 0.669 | 0.801 |
| modernbert-it-lighton | controllo | 2026 | 135 | 312 | 7.5 | 0.960 | 0.806 | 0.574 | 0.937 | 0.622 | 0.529 | 0.665 | 0.779 |
| kalm-reranker-nano-r2 | multilingue | 2025 | 786 | 160 |  | 0.957 | 0.741 | 0.603 | 0.891 | 0.580 | 0.568 | 0.661 | 0.736 |
| horizon-multilingual-small | multilingue | 2026 | 141 | 521 | 3.5 | 0.966 | 0.806 | 0.565 | 0.935 | 0.616 | 0.517 | 0.658 | 0.775 |
| mxbai-rerank-base-v2 | multilingue | 2025 | 494 | 131 | 23.5 | 0.904 | 0.679 | 0.561 | 0.927 | 0.622 | 0.516 | 0.657 | 0.774 |
| bge-reranker-large | multilingue | 2023 | 560 | 204 | 17.3 | 0.867 | 0.744 | 0.552 | 0.919 | 0.647 | 0.380 | 0.625 | 0.783 |
| bert-multilingual-msmarco | multilingue | 2020 | 167 | 564 | 5.3 | 0.928 | 0.685 | 0.561 | 0.850 | 0.550 | 0.529 | 0.622 | 0.700 |
| gte-multilingual-reranker | multilingue | 2024 | 306 | 405 | 7.3 | 0.951 | 0.800 | 0.593 | 0.852 | 0.565 | 0.469 | 0.620 | 0.709 |
| jina-reranker-v2-multilingual | multilingue | 2024 | 278 | 462 | 6.4 | 0.935 | 0.783 | 0.611 | 0.703 | 0.602 | 0.505 | 0.605 | 0.652 |
| mmarco-mMiniLMv2-L12 | multilingue | 2022 | 118 | 926 | 1.7 | 0.946 | 0.668 | 0.561 | 0.925 | 0.456 | 0.386 | 0.582 | 0.690 |
| osiria-minilm-l12-italian | italiano | 2023 | 33 | 996 | 1.8 | 0.943 | 0.668 | 0.559 | 0.927 | 0.457 | 0.386 | 0.582 | 0.692 |
| vincolle-bert-italian | italiano | 2026 | 135 | 304 | 7.5 | 0.791 | 0.678 | 0.485 | 0.925 | 0.482 | 0.363 | 0.564 | 0.703 |

## Bootstrap appaiato: setaccio-v2 contro ciascun modello

Differenza di nDCG@10 (nostro meno l'altro), IC 95%; * = IC che esclude lo zero.

| Contro | test-A | test-B | NanoBEIR-it | NanoMuPLeR-it | JuriFindIT | MLDR-it |
|---|---|---|---|---|---|---|
| nemotron-3.5-rerank-1b | -0.001 | +0.001 | -0.084* | -0.014* | -0.088* | -0.033* |
| llama-nemotron-rerank-1b-v2 | +0.009 | +0.044* | -0.070* | -0.008 | -0.085* | -0.019 |
| zerank-1-small | +0.001 | +0.044* | -0.054* | +0.015 | -0.100* | -0.018 |
| bge-reranker-v2-m3 | -0.001 | +0.089* | -0.069* | +0.010 | -0.036* | -0.042* |
| bge-reranker-v2-m3-italian | -0.003 | +0.077* | -0.069* | +0.004 | -0.032 | -0.038* |
| jina-reranker-v3 | +0.000 | +0.051* | -0.058* | +0.030* | -0.056* | -0.030 |
| mxbai-rerank-large-v2 | +0.048* | +0.127* | -0.061* | +0.016 | -0.059* | +0.017 |
| horizon-multilingual-base | +0.006 | +0.064* | -0.021* | +0.002 | -0.006 | +0.027 |
| setaccio-v1 | -0.000 | +0.004 | -0.005 | +0.003 | +0.019 | -0.009 |
| qwen3-reranker-0.6b | +0.049* | +0.139* | -0.035* | +0.018* | -0.027 | +0.080* |
| modernbert-it-lighton | +0.018* | +0.108* | -0.007 | +0.032* | +0.003 | +0.023 |
| kalm-reranker-nano-r2 | +0.022* | +0.173* | -0.037* | +0.078* | +0.044* | -0.017 |
| horizon-multilingual-small | +0.013* | +0.108* | +0.002 | +0.033* | +0.009 | +0.034* |
| mxbai-rerank-base-v2 | +0.074* | +0.236* | +0.005 | +0.042* | +0.003 | +0.035 |
| bge-reranker-large | +0.111* | +0.171* | +0.015 | +0.049* | -0.023 | +0.171* |
| bert-multilingual-msmarco | +0.050* | +0.229* | +0.006 | +0.118* | +0.074* | +0.022 |
| gte-multilingual-reranker | +0.028* | +0.114* | -0.027* | +0.116* | +0.059* | +0.082* |
| jina-reranker-v2-multilingual | +0.043* | +0.131* | -0.044* | +0.266* | +0.022 | +0.046* |
| mmarco-mMiniLMv2-L12 | +0.033* | +0.247* | +0.006 | +0.043* | +0.169* | +0.165* |
| osiria-minilm-l12-italian | +0.036* | +0.246* | +0.008 | +0.042* | +0.168* | +0.165* |
| vincolle-bert-italian | +0.187* | +0.236* | +0.082* | +0.044* | +0.142* | +0.189* |
