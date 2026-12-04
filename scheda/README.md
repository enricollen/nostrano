---
language:
- it
license:
- cc-by-sa-4.0
- cc-by-4.0
pretty_name: "Nostrano v0: dataset nativi italiani per il retrieval"
size_categories:
- 10K<n<100K
task_categories:
- text-retrieval
- text-ranking
- question-answering
task_ids:
- document-retrieval
- conversational-search
tags:
- italian
- information-retrieval
- hard-negatives
- knowledge-distillation
- synthetic
- rag
- query-rewriting
- legal
- wikipedia
configs:
- config_name: wiki_A
  data_files: [{split: train, path: wiki/train/A.jsonl}, {split: validation, path: wiki/dev/A.jsonl}, {split: test, path: wiki/test/A.jsonl}]
- config_name: normattiva_A
  data_files: [{split: train, path: normattiva/train/A.jsonl}, {split: validation, path: normattiva/dev/A.jsonl}, {split: test, path: normattiva/test/A.jsonl}]
# ... lo stesso per B, C, D e per il corpus (wiki_corpus, normattiva_corpus)
---

# Nostrano v0

> **Versione v0 (27/11/2026).** Manca solo la citazione. Il test è stato rivisto per intero da un LLM (Claude Sonnet 5.5), con una verifica umana a campione delle sue obiezioni; train e dev non sono rivisti e hanno un tasso di errore stimato più alto per B e C (vedi «Qualità misurata»).

Quattro dataset per l'information retrieval in italiano, costruiti da **testi nati in italiano** (Wikipedia e normativa statale da Normattiva) con un generatore locale (Qwen 3.8 27B) e filtrati in più passaggi:

| Dataset | Contenuto | Record | A cosa serve |
| --- | --- | --- | --- |
| **A. Retrieval** | Domande semplici con il passaggio positivo, 10 negativi difficili e i punteggi di un teacher | 59.828 query | Addestrare e distillare retriever e reranker |
| **B. Ragionamento** | Domande che si collegano al passaggio con un passo logico (implicazione, caso concreto, confronto, calcolo), con spiegazione e risposta | 12.403 query | Retriever robusti oltre la sovrapposizione di parole |
| **C. Conversazioni** | Dialoghi di 3 turni con domande dipendenti dal contesto, la loro riscrittura completa e indicatori di dipendenza per turno | 7.571 conversazioni | Riscrittura delle query nei sistemi conversazionali e RAG |
| **D. Decisioni** | Per query e 10 candidati: pertinenza 0–3, "contiene la risposta", "nessuno risponde" (etichette morbide) | 9.997 query | Moduli di decisione dei sistemi RAG (rispondere o no, con quali passaggi) |

Per quanto ne sappiamo, non esistono equivalenti italiani nativi di B, C e D. Esistono dataset sintetici italiani simili ad A, per esempio `hotchpotch/wikipedia-multilingual-synthetic-ir-query`, `nickprock/it-wiki-retrieval-synthetic-hn` e `lightonai/embeddings-fine-tuning-filtered-it`. La differenza di A è nel dominio normativo, nei filtri e nei punteggi del teacher.

## Corpus

| Sottoinsieme | Fonte | Passaggi | Documenti | Parole per passaggio (mediana) | Licenza |
| --- | --- | --- | --- | --- | --- |
| `wiki` | Wikipedia italiana, dump `20231101.it` (`wikimedia/wikipedia`) | 18.002 | 11.318 | 283 | CC BY-SA 4.0 |
| `normattiva` | Normattiva open data (API di `dati.normattiva.it`): codici, testi unici, leggi costituzionali, decreti legislativi, decreti-legge e leggi di conversione, leggi di bilancio, recepimenti di direttive UE, regolamenti | 15.615 | 6.916 | 226 | CC BY 4.0 |

- Passaggi di 120–350 parole che rispettano paragrafi, articoli e commi, con al massimo 3 passaggi per documento.
- Pulizia: normalizzazione Unicode, rimozione di markup, tabelle illeggibili, liste puntinate e, per la normativa, delle formule di chiusura (sigillo, firme, registrazioni).
- Altri passi: rilevamento della lingua, deduplicazione esatta e quasi esatta (MinHash).
- Per la normativa si usa il testo vigente, scaricato nel 2026.

Ogni passaggio ha `passage_id`, `doc_id`, titolo, fonte, dominio, licenza e URL. Per Normattiva c'è anche l'URN, la data di vigenza e la frase di attribuzione.

## Formato dei record

Tutti i record si collegano al corpus tramite `passage_id`: i testi dei negativi non sono copiati nei record. I negativi possono venire dall'altro sottoinsieme (per esempio un passaggio Normattiva come negativo di una domanda su Wikipedia): per usarli servono entrambi i corpus.

**A** (B ha in più `reasoning_type`, `rationale` e `answer`):
```json
{"query_id": "A:wiki:464746:p0:0", "query": "...", "query_type": "domanda_specifica", "persona": "turista",
 "positive": "wiki:464746:p0", "negatives": ["...", "..."],
 "teacher": {"model": "nvidia/Nemotron-3.5-Rerank-8B-BF16", "scores": [1.23, -0.85, "..."]},
 "gen": {"model": "qwen3.8-27b", "prompt": "A-v5"}, "license": "CC-BY-SA-4.0"}
```
- `query_type`: `domanda_specifica`, `ricerca_per_parole_chiave` o `domanda_generica`.
- `pochi_negativi` (solo v0) e `positives_extra`: vedi «Negativi e teacher», punto 6. I logit dei positivi extra stanno in `teacher.scores_positives_extra`.
- `teacher.scores` contiene il punteggio del positivo seguito da quelli dei negativi, nello stesso ordine. Sono **logit grezzi** del teacher, non probabilità, pensati per una loss di distillazione con softmax (come in PyLate). La sigmoide di questi logit è compressa, circa tra 0,02 e 0,27, e darebbe una distribuzione quasi piatta.

**C**: ogni turno ha `user`, `rewrite`, `answer`, `gold_passage` e `segnali`:
- `rango_domanda`: posizione del passaggio giusto cercando la sola domanda, `null` se oltre il 100°;
- `rango_riscrittura`: la stessa posizione cercando la riscrittura;
- `parole_aggiunte`: le parole di contenuto che la riscrittura aggiunge alla domanda.

Con questi campi si può scegliere il proprio sottoinsieme di turni "davvero dipendenti", come si fa con QReCC e CANARD.

**Solo nel test**:
- `revisione`: il giudizio dell'LLM revisore (`revisore`, `prompt`, `voto`, `motivi`, `nota`) e, se il record è stato corretto, `corretto`, `correzione` e `voto_dopo_correzione`; `verifica_umana_obiezione` se un umano ha controllato l'obiezione.
- `originale`: per i record corretti, i campi prima della correzione.
- Nei record A e B corretti, negativi e punteggi del teacher sono quelli calcolati sulla query originale (`revisione.negativi_della_query_originale`); nelle conversazioni corrette i `segnali` sono quelli dei turni originali (`revisione.segnali_originali`).

**D** (nel test c'è anche `query`, il testo giudicato):
```json
{"query_id": "A:...", "candidates": ["p1", "..."],
 "decisions": {"pertinenza": {"p1": {"3": 0.8, "2": 0.2}}, "contiene_risposta": {"p1": 0.93}, "nessuno_risponde": 0.02},
 "label_source": {"pertinenza": "qwen_logprob", "contiene_risposta": "qwen_logprob", "nessuno_risponde": "costruzione"}}
```

## Come è stato costruito

### Generazione
- **Modello:** Qwen 3.8 27B (Apache-2.0), quantizzato `UD-Q4_K_XL`, servito da llama.cpp. Il ragionamento ("thinking") è disattivato e l'output è vincolato a uno schema JSON e validato con Pydantic.
- **Domande, prompt `A-v5`:** per ogni passaggio 2 domande A di tipo diverso e 1 domanda B con spiegazione e risposta. Il modello può anche segnare il passaggio come non adatto, e il passaggio viene scartato. La temperatura è 0,7.
- **Conversazioni, prompt `C-v2`:** per ogni coppia di passaggi consecutivi dello stesso documento, 3 turni. Il modello scrive prima la riscrittura completa e poi ne ricava la domanda contestuale togliendo il contesto. La temperatura è 0,5.
- **Personaggi:** a ogni chiamata viene estratto un profilo tra 14 (cittadino, impiegato comunale, avvocato, commercialista, studenti, giornalista, piccolo imprenditore, pensionato, insegnante, ricercatore, funzionario appalti, turista, appassionato) per variare stile e lessico.

### Negativi e teacher
1. **Ricerca ibrida:**
   - BM25 italiano (bm25s, con stemmer e stopword italiani) e **Qwen3-Embedding-8B**, fusi con RRF (k = 60);
   - per ogni query si prendono i primi 100 candidati.
2. **Primo stadio:** **bge-reranker-v2-m3** valuta il positivo e i primi 50 candidati, e serve solo per ordinarli.
3. **Secondo stadio (teacher):** **Nemotron-3.5-Rerank-8B** valuta il positivo e i primi 15 candidati del primo stadio.
4. **Falsi negativi:** si scarta ogni candidato con logit del teacher ≥ logit del positivo − 0,5.
5. **Negativi tenuti:** i 10 più difficili tra quelli rimasti, con i loro punteggi.
6. **Query con pochi negativi:** se dopo il punto 4 restano meno di 5 negativi (circa il 2% delle query, soprattutto B), la query è segnata `pochi_negativi`. Qwen 27B giudica i candidati scartati: quelli che contengono la risposta diventano `positives_extra`, gli altri tornano tra i negativi (come in RLHN, arXiv 2505.16967). Queste query non sono mai nel test.

Come si sono scelti i modelli e la soglia:
- **Confronto:** su 300 query giudicate da Qwen 27B sono stati provati 7 reranker e 3 embedding (`results/compare/`).

  | Teacher | Concordanza con Qwen (nDCG@10) | Riconoscimento dei falsi negativi (AUC) |
  | --- | --- | --- |
  | Nemotron | 0,962 | 0,911 |
  | bge-reranker-v2-m3 | 0,907 | 0,805 |

- **Soglia −0,5:** sugli stessi dati toglie circa 2 falsi negativi su 3 e scarta in media un candidato per query.
- **Falsi negativi rimasti:** tra i negativi tenuti sono stimati intorno all'1–2,6%, secondo i giudizi di Qwen.

### Filtri
Un record entra solo se supera tutti i filtri. Nel rapporto del run ci sono i tassi di scarto di ciascuno.

| Filtro | Regola | Dataset |
| --- | --- | --- |
| Schema | JSON valido e completo | tutti |
| Lingua | query in italiano (lingua; scarto solo se la confidenza per l'italiano è < 0,05) | A, B, C |
| Lunghezza | 4–40 parole | A, B |
| Copia | meno del 70% dei trigrammi di parole copiati dal passaggio | A, B |
| Fedeltà | Qwen giudica che la domanda (e la risposta, per B) contiene solo fatti del passaggio: P(sì) ≥ 0,5 | A, B |
| Ritrovabilità | positivo tra i primi 20 della ricerca ibrida | A |
| Ritrovabilità difficile | positivo tra i primi 100 e sovrapposizione lessicale < 0,5 | B |
| Risposta non copiata | la risposta di B non è una frase copiata dal passaggio | B |
| Duplicati | nessuna query quasi identica a un'altra (MinHash) | A, B |
| Riscrittura | ogni riscrittura trova il suo passaggio tra i primi 10; la domanda di un turno dipendente, da sola, non lo trova tra i primi 3 | C |

Quote tenute: A 89,0% (59.828 su 67.218), B 37,0% (12.403 su 33.481), C 49,2% (7.571 su 15.383). Il filtro più severo per B è la ritrovabilità difficile: con bassa sovrapposizione lessicale il positivo è spesso fuori dai primi 100.

### Decisioni (D)
- **Query:** 10.000 query A e B tenute, metà per fonte (9.997 negli split). Le query a parole chiave sono escluse, perché "contiene la risposta" richiede una domanda.
- **Candidati:** il positivo e i primi 9 negativi.
- **Giudizi:** Qwen 27B legge query e candidato, e si leggono le probabilità dei token di risposta senza generare testo.
  - Pertinenza: prompt `D-pert-v2`, distribuzione sui gradi 0–3.
  - "Contiene la risposta": prompt `D-ans-v2`, probabilità di "sì".
  - I prompt v2 hanno lo stesso testo dei v1, diviso in due messaggi per riusare la cache di llama.cpp; su 160 giudizi di prova le decisioni sono identiche.
- **"Nessuno risponde":** è costruito, non giudicato: il prodotto di (1 − P(contiene)) sui candidati diversi dal positivo, assumendo l'indipendenza.

### Split
- Gli split sono **per documento**: tutti i passaggi di un documento stanno nello stesso split, comune ai quattro dataset.
- Le query `pochi_negativi` (e i loro record D) sono escluse dal test, perché probabilmente hanno più passaggi giusti.
- Proporzioni: test e dev circa il 3% ciascuno, il resto è train.
- Minimi del test: 500 query A, 300 B, 200 conversazioni C, 300 query D.
- Il test di A, B e C è rivisto per intero e ripulito (sezione seguente); quello di D no.

| Split | A | B | C | D | Documenti |
| --- | --- | --- | --- | --- | --- |
| train | 56.176 | 11.632 | 7.112 | 9.349 | 16.947 |
| dev | 1.795 | 375 | 231 | 336 | 529 |
| test | 1.844 | 364 | 228 | 311 | 583 |

## Qualità misurata

- **Revisione del pilota** (1.000 passaggi, 110 record giudicati alla cieca):
  - A 40/40 corrette;
  - B 37 corrette e 3 accettabili su 40;
  - C 30/30.
- **Revisione degli scarti:** 55 record. È servita a togliere un filtro (la coerenza del teacher) che scartava domande corrette.
- **Revisione del test** (A, B, C per intero):
  - **Revisore:** un LLM, Claude Sonnet 5.5 (ragionamento alto, prompt `R-v1`), di una famiglia diversa da generatore (Qwen) e teacher (Nemotron). Per ogni record legge query, passaggio positivo e (per B) i negativi, e dà un voto: corretto, accettabile o sbagliato, con i motivi.
  - **Verifica umana:** un revisore umano ha controllato 30 bocciature di Sonnet (10 per dataset), leggendo l'obiezione: A 10 fondate su 10; B 7 fondate, 2 in parte, 1 infondata; C 10 fondate su 10. Le bocciature di Sonnet risultano affidabili; quanti errori Sonnet *non* veda non è misurato.
  - Un primo controllo umano alla cieca (55 voci, metà bocciate da Sonnet) aveva giudicato corrette quasi tutte, anche le bocciate; ricontrollando sui testi 4 di quelle obiezioni, 3 erano vere. Per questo non è usato come misura.
  - **Risultato e pulizia:**

    | Dataset | Test | Sbagliati per Sonnet (IC 95%) | Corretti da Sonnet | Tolti | Test pubblicato |
    | --- | --- | --- | --- | --- | --- |
    | A | 1.844 | 39: 2,1% (1,6–2,9%) | 39 | 0 | 1.844 |
    | B | 370 | 45: 12,2% (9,2–15,9%) | 39 | 6 | 364 |
    | C | 228 | 61: 26,8% (21,4–32,9%) | 61 | 0 | 228 |

    Le correzioni (prompt `R-fix-v1`: modifiche minime, solo fatti del passaggio, stesso positivo) sono state rivalutate da Sonnet con `R-v1`; i record ancora sbagliati o irreparabili sono stati tolti.
  - Errori più frequenti: in B la risposta o il passo logico non tornano con il passaggio; in C la riscrittura non corrisponde alla domanda nel contesto, o il turno non dipende davvero dai precedenti.
- **Train e dev non sono rivisti.** Il test è un campione casuale per documento, quindi i suoi tassi valgono come stima per train e dev: circa **2% di record sbagliati in A, 12% in B, 27% in C**. Per C conviene usare i `segnali` per scegliere i turni più solidi.
- **D non è rivisto**, nemmeno nel test: l'accuratezza e la calibrazione dei giudizi di Qwen non sono misurate. Controllo indiretto sul test: sul positivo Qwen dà pertinenza 3 nell'87,5% delle query e P(contiene la risposta) ≥ 0,5 nel 95,5%.

## Limiti e avvertenze

- **Testo sintetico, un solo generatore.** Le query sono più pulite e regolari di quelle reali, che sono corte, con refusi e sigle. I personaggi aumentano la varietà, ma non sostituiscono le query vere.
- **Rischio di vantaggio per i modelli Qwen.** Generatore, giudice di fedeltà, giudice di D ed embedding della ricerca sono modelli Qwen. Valutare modelli della famiglia Qwen su questi test può sopravvalutarli. Il teacher (Nemotron, base Mistral) è di un'altra famiglia.
- **Domini.** Ci sono solo enciclopedia e normativa statale: niente appalti, amministrazione locale, commercio o notizie. La normativa è il testo vigente a una data e non ha valore ufficiale.
- **Corpus piccolo per un benchmark.** Con 33.617 passaggi il retrieval è più facile che su corpora reali: la ricerca ibrida trova il positivo tra i primi 20 nel 93% dei casi sulle query del pilota. I test servono soprattutto a confrontare modelli addestrati su questi dati; per misure assolute conviene un corpus di distrattori più grande o un benchmark esterno.
- **Rumore nel train di B e C** (circa 12% e 27% di record sbagliati, stimati sul test): sopra la soglia del 10% che ci eravamo dati. Il test invece è ripulito. È prassi comune per i dati sintetici di addestramento (filtri automatici, nessuna revisione umana del train), ma va tenuto presente.
- **Test rivisto da un LLM.** La revisione del test è di Claude Sonnet 5.5, con una verifica umana solo delle sue obiezioni (30). Errori che Sonnet non vede possono restare. Il test di D è giudicato solo da Qwen.
- **Etichette morbide.** I giudizi di D e i punteggi del teacher sono probabilità e logit di modelli, non verità. Tra i negativi possono restare alcuni falsi negativi, stimati intorno all'1–2,6%.
- **Filtri basati sulla ricerca.** "Ritrovabilità" e "riscrittura" dipendono dal retriever usato (Qwen3-Embedding-8B + BM25). Con un retriever diverso le quote tenute cambiano.

## Licenze e attribuzioni

Il dataset è diviso in due sottoinsiemi per licenza. Ogni record porta la licenza della fonte del suo positivo, o della sua coppia di passaggi per C.

**`wiki`: CC BY-SA 4.0**
- **Fonte:** testi di Wikipedia in italiano, © contributori di Wikipedia, dal dump `20231101.it` (CC BY-SA 3.0; gli adattamenti sono pubblicati con CC BY-SA 4.0, come consente la sezione 4(b) della 3.0).
- **Attribuzione:** ogni passaggio ha titolo e URL della voce.
- **Modifiche:** testo diviso in passaggi e ripulito; domande, risposte, conversazioni e riscritture generate da Qwen 3.8 27B a partire dai passaggi.
- **Share-alike:** per prudenza anche il testo generato dai passaggi Wikipedia è distribuito con CC BY-SA 4.0.

**`normattiva`: CC BY 4.0**
- **Fonte:** Normattiva (www.normattiva.it), Istituto Poligrafico e Zecca dello Stato, open data di `dati.normattiva.it`, rilasciati con CC BY 4.0 dal 1° gennaio 2026. **Testo non ufficiale**: fa fede solo la Gazzetta Ufficiale.
- **Attribuzione:** ogni passaggio ha URL ELI, URN e la frase di attribuzione.
- **Modifiche:** testo vigente diviso in passaggi per articolo e comma, normalizzato, tolte formule di chiusura e liste puntinate; domande, risposte e conversazioni generate da Qwen 3.8 27B.

**Altre componenti**
- **Output dei modelli:**
  - Qwen 3.8 27B (Apache-2.0): nessun vincolo sull'output.
  - I punteggi di Nemotron-3.5-Rerank-8B (OpenMDW-1.1) sono output del modello, liberi da restrizioni e obblighi secondo la licenza.
  - bge-reranker-v2-m3 e Qwen3-Embedding-8B (Apache-2.0) sono serviti solo a scegliere i candidati.
- **Combinare i sottoinsiemi:** il materiale CC BY può confluire in un insieme CC BY-SA, non il contrario. Chi unisce i due sottoinsiemi deve distribuire il risultato con CC BY-SA 4.0.
- **Modelli addestrati su questi dati:** se i pesi di un modello addestrato su testi CC BY-SA siano un "adattamento" soggetto allo share-alike è una questione giuridica aperta. La prassi diffusa non li considera tali, ma chi pubblica modelli dovrebbe valutarlo.

## Riproducibilità

- Il codice della pipeline è nel repository [`enricollen/nostrano`](https://github.com/enricollen/nostrano): prompt versionati in `configs/prompts/`, soglie in `src/nostrano/filters/rules.py`.
- Tutti i modelli sono fissati a una revisione precisa e ogni record dichiara modello e versione del prompt.
- La pipeline è riprendibile: le code di lavoro sono su file.
- Le scelte di embedding e reranker si basano sul confronto in `results/compare/rapporto.md`, `metriche.json` e `velocita_nemotron-3.5-rerank-8b-bf16.json`.

## Citazione

*Da completare alla pubblicazione* (autore, anno, URL del repository).
