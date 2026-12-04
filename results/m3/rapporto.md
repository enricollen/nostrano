# Rapporto M3: generazione completa della v0

Generato da `scripts/m3/report.py` con i file del run `data/v0`; il rapporto documenta le scelte di generazione e revisione.

## Dati prodotti

| Dataset | Generati | Tenuti | Quota | Wikipedia | Normattiva |
|---|---|---|---|---|---|
| A, retrieval | 67.218 | 59.828 | 89,0% | 33.830 | 25.998 |
| B, ragionamento | 33.481 | 12.403 | 37,0% | 6.515 | 5.888 |
| C, conversazioni | 15.383 | 7.571 | 49,2% | 3.088 | 4.483 |

Tipi A: ricerca_per_parole_chiave 30.608, domanda_specifica 28.754, domanda_generica 466

Tipi B: implicazione 4.820, applicazione_a_un_caso 4.225, calcolo 2.625, confronto 733

D: 9.996 query con 10 candidati giudicati (sezione «Decisioni D»).

## Corpus e generazione

- Passaggi: 33.617 (Wikipedia 18.002, Normattiva 15.615); scartati dal modello come non adatti: 8.
- Domande: prompt `A-v5` (2 A + 1 B per passaggio); conversazioni: prompt `C-v2` su 15.383 coppie di passaggi consecutivi.
- Generatore e giudice: Qwen3.8-27B (UD-Q4_K_XL, llama.cpp, thinking spento); fedeltà con il prompt F-v1.

## Filtri

**A** (67.218 generati; un record può fallire più filtri)

| Filtro | Scartati | Quota |
|---|---|---|
| fedelta | 6.122 | 9,1% |
| ritrovabilita | 1.521 | 2,3% |
| lingua | 319 | 0,5% |
| copia | 95 | 0,1% |
| duplicati | 68 | 0,1% |
| lunghezza | 1 | 0,0% |

**B** (33.481 generati; un record può fallire più filtri)

| Filtro | Scartati | Quota |
|---|---|---|
| ritrovabilita_difficile | 10.800 | 32,3% |
| risposta_non_copiata | 8.757 | 26,2% |
| fedelta | 8.074 | 24,1% |
| duplicati | 11 | 0,0% |
| lunghezza | 9 | 0,0% |
| lingua | 4 | 0,0% |
| copia | 1 | 0,0% |

**C** (15.383 generati; un record può fallire più filtri)

| Filtro | Scartati | Quota |
|---|---|---|
| domanda_dipendente | 6.017 | 39,1% |
| riscrittura_recupera | 2.279 | 14,8% |
| lingua | 13 | 0,1% |

## Negativi e teacher

- Teacher: `nvidia/Nemotron-3.5-Rerank-8B-BF16` su positivo + primi 15 candidati di bge-reranker-v2-m3 (che ordina positivo + 50 dalla ricerca ibrida Qwen3-Embedding-8B + BM25).
- Positivo primo per il teacher: 94,9% delle 72.231 query tenute.
- Falsi negativi scartati dal margine (logit ≥ positivo − 0,50): 0,78 per query in media.
- Distacco mediano fra il positivo e il negativo più difficile: 0,95 logit.
- Record con 10 negativi: 70.091 (97,0%); con meno di 5: 139; con 0: 44.
- Query con meno di 5 negativi dopo il margine (`pochi_negativi`): 1.265 (A 290, B 975). Rietichettatura con Qwen: 4.352 positivi extra, 12.342 candidati tornati negativi; ancora con meno di 5 negativi: 139. Escluse dal test.

## Conversazioni (C)

Turni dipendenti (2 e 3): 15.142. Rango del passaggio giusto cercando la sola domanda: 4–10 2.491 (16,5%), 11–100 5.604 (37,0%), oltre 100 7.047 (46,5%). Parole di contenuto aggiunte dalla riscrittura: mediana 7.

## Decisioni D

- Query giudicate: 9.996, candidati 99.068.
- Pertinenza più probabile, positivi: 0: 0,1%, 1: 0,5%, 2: 13,4%, 3: 86,0%.
- Pertinenza più probabile, negativi: 0: 83,0%, 1: 9,1%, 2: 5,8%, 3: 2,0%.
- P(contiene la risposta) ≥ 0,5: positivi 92,5%, negativi 1,8%.
- «Nessuno risponde» (a parte il positivo) ≥ 0,5: 84,3% delle query.

## Split

| Split | A | B | C | D | Documenti |
|---|---|---|---|---|---|
| train | 56.176 | 11.632 | 7.112 | 9.349 | 16.947 |
| dev | 1.795 | 375 | 231 | 336 | 529 |
| test | 1.844 | 370 | 228 | 312 | 583 |

Conteggi prima della revisione del test; il test pubblicato è nella sezione «Revisione del test».

Esclusi dal test perché `pochi_negativi` (probabilmente ambigue): A 13, B 26, D 3.

## Revisione del test

Tutto il test A, B, C è stato rivisto da un LLM, **Claude Sonnet 5.5** (`claude-sonnet-5.5`, ragionamento alto, prompt `R-v1`), indipendente dal generatore (Qwen) e dal teacher (Nemotron). Sonnet ha poi corretto i record bocciati (prompt `R-fix-v1`: modifiche minime, solo fatti del passaggio, stesso positivo) e le correzioni sono state rivalutate con `R-v1`; i record ancora sbagliati o irreparabili sono stati tolti.

| Dataset | Test | Corretti | Accettabili | Sbagliati | Quota sbagliati (IC 95%) | Corretti da Sonnet | Tolti | Test pubblicato |
|---|---|---|---|---|---|---|---|---|
| A | 1.844 | 1.628 | 177 | 39 | 2,1% (1,6%–2,9%) | 39 | 0 | 1.844 |
| B | 370 | 125 | 200 | 45 | 12,2% (9,2%–15,9%) | 39 | 6 | 364 |
| C | 228 | 70 | 97 | 61 | 26,8% (21,4%–32,9%) | 61 | 0 | 228 |

Un primo controllo umano alla cieca (55 voci, metà bocciate da Sonnet) aveva giudicato corrette quasi tutte, anche le bocciate; ricontrollando sui testi 4 di quelle obiezioni, 3 erano vere. Per questo non è usato come misura.

**Verifica umana delle obiezioni**: un revisore umano ha letto 30 bocciature di Sonnet (10 per dataset) con la loro obiezione e ha giudicato se è fondata: A fondata 10; B fondata 7, in parte 2, infondata 1; C fondata 10.

**D** (311 query nel test pubblicato; tolte con la loro query B: 1; 16 rigiudicate da Qwen sul testo corretto): le etichette **non sono riviste** (scelta degli autori), quindi l'accuratezza e la calibrazione dei giudizi di Qwen non sono misurate. Solo un controllo indiretto: sul positivo, Qwen dà pertinenza 3 nel 87,5% delle query del test e P(contiene la risposta) ≥ 0,5 nel 95,5%.
