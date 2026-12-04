# Confronto embedding e reranker

Riferimento: Qwen 27B (D-pert-v1, D-ans-v1) su 300 query del pilota, 6300 coppie. Ore stimate su 100699 query di v0.

## Reranker

| Modello | nDCG@10 | Spearman | Positivo primo | AUC falsi neg. | Regola 95%: prec. / rich. | Falsi neg. tra i 10 tenuti | Pertinenza media tenuti | Coppie/s | VRAM GB | Ore v0 (51) | Ore v0 (15) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nemotron-3.5-rerank-8b-bf16 | 0.962 | 0.785 | 0.957 | 0.911 | 0.611 / 0.169 | 0.026 | 0.438 | 7.700 | 16.480 | 186.100 | 54.700 |
| kalm-reranker-v1-large-r2 | 0.949 | 0.728 | 0.927 | 0.911 | 0.436 / 0.369 | 0.021 | 0.392 | 11.800 | 14.770 | 120.500 | 35.400 |
| qwen3-reranker-4b | 0.937 | 0.672 | 0.913 | 0.936 | 0.242 / 0.677 | 0.011 | 0.319 | 10.200 | 8.770 | 139.400 | 41.000 |
| kalm-reranker-v1-small-r2 | 0.913 | 0.631 | 0.870 | 0.848 | 0.189 / 0.369 | 0.020 | 0.365 | 41.800 | 5.030 | 34.100 | 10.000 |
| bge-reranker-v2-m3 | 0.907 | 0.603 | 0.830 | 0.805 | 0.128 / 0.185 | 0.025 | 0.375 | 190.100 | 1.760 | 7.500 | 2.200 |
| qwen3-reranker-0.6b | 0.893 | 0.572 | 0.807 | 0.880 | 0.092 / 0.646 | 0.011 | 0.249 | 48.500 | 2.020 | 29.400 | 8.700 |
| kalm-reranker-v1-nano-r2 | 0.840 | 0.497 | 0.713 | 0.747 | 0.051 / 0.246 | 0.022 | 0.333 | 130.300 | 3.310 | 10.900 | 3.200 |

## Embedding

| Modello | Denso R@20 | Denso R@100 | Denso MRR@10 | Ibrido R@20 | Ibrido R@100 | Ibrido MRR@10 | Secondi carico + corpus* | Secondi query |
|---|---|---|---|---|---|---|---|---|
| bge-m3 | 0.8629 | 0.9369 | 0.6528 | 0.9032 | 0.9606 | 0.7155 | 9.0 | 5.1 |
| qwen3-embedding-4b | 0.9002 | 0.961 | 0.7043 | 0.9173 | 0.9723 | 0.7295 | 35.7 | 29.0 |
| qwen3-embedding-8b | 0.9132 | 0.964 | 0.7203 | 0.9286 | 0.978 | 0.7398 | 64.5 | 51.1 |

Query: 2997 (tutte quelle generate nel pilota). \* Se i vettori del corpus erano già in cache (`data/index/`), solo il caricamento del modello.
