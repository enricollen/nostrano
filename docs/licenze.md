# Licenze e attribuzioni

Verifiche sulle fonti di Nostrano e sui modelli usati per generazione, distillazione e pubblicazione. Le licenze del dataset si applicano ai rispettivi sottoinsiemi.

## 1. Licenza di Qwen 3.8 27B e uso dell'output — positivo

- `Qwen/Qwen3.8-27B@37561816e66b`: licenza **Apache-2.0** (file `LICENSE` e metadati del repository). Il GGUF usato, `unsloth/Qwen3.8-27B-GGUF@4af51b3542f7`, è anch'esso Apache-2.0.
- Apache-2.0 non pone limiti sull'uso dell'output, né per addestrare altri modelli né per ridistribuirlo. Non c'è una clausola tipo "non usare per addestrare modelli concorrenti".
- Conseguenza: nessun vincolo aggiuntivo sui dataset; ogni record porta la licenza della sua fonte.

## 3. Normattiva — positivo: CC BY 4.0 (riverificato il 22/11/2026)

- Il portale open data `dati.normattiva.it` (Istituto Poligrafico e Zecca dello Stato) dichiara, nel testo della pagina di presentazione (generata via JavaScript: letto nel codice `main.*.js` del portale il 22/11/2026):
  - fase sperimentale con licenza "Creative Commons CC BY 4.0 NC";
  - "dal 1° luglio 2025 e fino al 31 dicembre 2025 sarà possibile scaricare e utilizzare i medesimi dati con licenza Creative Commons CC BY 4.0 e medesima paternità";
  - "a decorrere dal 1° gennaio 2026 sarà possibile scaricare e utilizzare con licenza Creative Commons CC BY 4.0 e medesima paternità i dati inerenti a tutti gli atti normativi pubblicati sul portale Normattiva in versione: originaria, vigente ad una qualsiasi data, multi-vigente".
- I nostri testi vengono dall'API open data (`configs/sources.yaml`), scaricati nel 2026: rientrano nella CC BY 4.0. Uso commerciale e ridistribuzione consentiti.
- L'avviso legale di www.normattiva.it (riproduzione consentita "purchè venga menzionata la fonte, il carattere non autentico e gratuito") riguarda il sito, non l'open data; resta valido come regola di citazione. I testi degli atti ufficiali sono comunque esclusi dal diritto d'autore (art. 5, L. 633/1941).
- Obblighi CC BY 4.0: citare la fonte, il link alla licenza e **indicare le modifiche**. Nei passaggi c'è già `meta.attribution` ("Fonte: Normattiva (www.normattiva.it), Istituto Poligrafico e Zecca dello Stato. Testo non ufficiale.") e l'URL ELI dell'atto. Nella scheda del dataset vanno dichiarate le modifiche: testo vigente diviso in passaggi per articolo e comma, normalizzato, tolte le formule di chiusura e le liste puntinate.
- Conseguenza: `normattiva` resta un sottoinsieme CC BY 4.0, separato da `wiki`.

## 3b. Wikipedia (CC BY-SA) — positivo, con share-alike (22/11/2026)

- Fonte: `wikimedia/wikipedia`, dump `20231101.it`. La scheda dell'Hub dichiara CC BY-SA 3.0 e GFDL; dal giugno 2023 Wikipedia pubblica il testo con CC BY-SA 4.0. La CC BY-SA 3.0 consente di distribuire gli adattamenti con una versione successiva della stessa licenza (sezione 4(b)): i nostri passaggi e i dati derivati si possono pubblicare con **CC BY-SA 4.0**, come già dichiarato nei record. La GFDL non serve (doppia licenza: basta una).
- Che cosa è "materiale adattato" e quindi share-alike:
  - i passaggi (testo di Wikipedia diviso e ripulito);
  - per prudenza, anche il testo generato da Qwen a partire da passaggi Wikipedia (domande, risposte, spiegazioni di B, conversazioni e riscritture di C), che spesso riprende frasi e fatti del passaggio;
  - non lo sono gli identificativi, i ranghi e i punteggi numerici (fatti, non espressione).
- Obblighi: attribuzione (titolo e URL della voce, "contributori di Wikipedia", link alla cronologia o alla voce), link alla licenza, indicazione delle modifiche (divisione in passaggi, pulizia), stessa licenza per gli adattamenti.
- Compatibilità: il materiale CC BY 4.0 (Normattiva) può confluire in un insieme CC BY-SA 4.0, non il contrario. Restano due sottoinsiemi (`wiki` CC BY-SA 4.0, `normattiva` CC BY 4.0); un'eventuale versione unica va pubblicata tutta in CC BY-SA 4.0.
- Record che mescolano fonti: A, B e D citano i negativi solo per identificativo (il testo sta nel corpus del sottoinsieme giusto), quindi ogni record prende la licenza della fonte del positivo, come già fatto. C usa sempre due passaggi dello stesso documento.
- Modelli addestrati sul dataset: se i pesi siano un "adattamento" di testi CC BY-SA è una questione giuridica aperta; la prassi (modelli addestrati su Wikipedia e pubblicati con Apache-2.0 o MIT) li considera non soggetti allo share-alike. Da segnalare nella scheda del dataset, non è un vincolo deciso.

## 3c. Nemotron-3.5-Rerank-8B, licenza OpenMDW-1.1 — positivo (22/11/2026)

- Testo letto: https://openmdw.ai/license/1-1/ (aggiornato il 27/05/2026) e la scheda del modello su Hugging Face.
- Concessione ampia e gratuita sui "Model Materials" (modello, documentazione, software), anche commerciale ("ready for commercial or non-commercial use" nella scheda).
- **Output liberi**: "This agreement does not impose any restrictions or obligations with respect to any use, modification, or sharing of any outputs generated by using the Model Materials." I punteggi del teacher nel dataset sono output: nessun vincolo, nessun obbligo di attribuzione (lo citiamo comunque in `teacher.model`, per trasparenza).
- Obblighi di avviso solo se si ridistribuisce il modello stesso (non lo facciamo). Nessuna policy d'uso, nessun divieto di addestrare modelli concorrenti. Clausola di revoca in caso di cause per brevetti o copyright contro il modello: irrilevante per noi.
- Il modello base (Ministral-3-8B-Instruct) è Apache-2.0. La scheda non aggiunge termini NVIDIA.
- Conseguenza: i punteggi di Nemotron si possono pubblicare con qualunque licenza del dataset.

## 10. Licenza di Setaccio (reranker) — positivo: Apache-2.0 (4/12/2026)

- Modello base `DeepMount00/Italian-ModernBERT-base@36bd00d96b69`: **Apache-2.0** (metadati del repository). Il modello derivato può essere distribuito con Apache-2.0, conservando l'avviso di licenza e indicando le modifiche (affinamento come reranker).
- Etichette di addestramento: logit di Nemotron-3.5-Rerank-8B (OpenMDW-1.1): gli output non hanno vincoli né obblighi (§3c). Il teacher non viene ridistribuito.
- Domande generate da Qwen 3.8 27B (Apache-2.0): nessun vincolo sull'uso dell'output (§1).
- Testi dei passaggi: Wikipedia (CC BY-SA 4.0) e Normattiva (CC BY 4.0). I pesi non contengono il dataset; se siano un "adattamento" di testi CC BY-SA resta una questione aperta, ma la prassi li considera non soggetti allo share-alike (§3b). Nella scheda del modello vanno indicati i dati di addestramento con le loro licenze e l'attribuzione di Normattiva.
- Conseguenza: Setaccio si pubblica con **Apache-2.0**, con la scheda che dichiara base, teacher, dati e licenze.
