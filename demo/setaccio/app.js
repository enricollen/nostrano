import {examples} from './examples.js';

const $ = id => document.getElementById(id);
const form = $('rerank-form');
const query = $('query');
const corpus = $('corpus');
const preset = $('preset');
const run = $('run');
const status = $('status');
const progress = $('progress');
const results = $('results');
const explanation = $('explanation');
const analysis = $('analysis');
const toc = {query: 'Domanda', passage: 'Passaggio', special: 'Token speciale'};
let worker;
let busy = false;

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

const passages = () => corpus.value.split(/\r?\n/).map(line => line.trim()).filter(Boolean);
const signed = value => `${value >= 0 ? '+' : ''}${value.toFixed(3)}`;

function message(text, error = false) {
  status.textContent = text;
  status.classList.toggle('error', error);
}

function clearRanking(text) {
  results.replaceChildren();
  analysis.replaceChildren();
  explanation.hidden = true;
  explanation.open = false;
  message(text);
}

function updateCount() {
  $('passage-count').textContent = `· ${passages().length}`;
}

function applyPreset() {
  const [question, docs] = examples[preset.value];
  query.value = question;
  corpus.value = docs.join('\n');
  updateCount();
  clearRanking('Esempio pronto. Riordina per vedere i risultati.');
}

function setRunning(value) {
  busy = value;
  run.disabled = value;
  query.readOnly = value;
  corpus.readOnly = value;
  preset.disabled = value;
  progress.hidden = !value;
  if (value) progress.removeAttribute('value');
}

function showExplanation(item) {
  const cut = item.original - item.used;
  const heading = el('h3', `Passaggio #${item.index + 1}`);
  const count = el('p', `${item.used} / ${item.original} token · ${cut ? `${cut} rimossi` : 'Nessun troncamento'}`, 'result-meta');
  const legend = el('div', undefined, 'chips legend');
  for (const [segment, label] of Object.entries(toc)) legend.append(el('span', label, `token ${segment}`));
  const chips = el('div', undefined, 'chips');
  for (const {segment, token} of item.tokens) {
    const chip = el('span', token, `token ${segment}`);
    chip.title = toc[segment];
    chips.append(chip);
  }
  const rest = item.used - item.tokens.length;
  analysis.replaceChildren(heading, count, legend, chips);
  if (rest > 0) analysis.append(el('p', `Altri ${rest} token non mostrati.`, 'note'));
  analysis.append(el('p', `Logit ${signed(item.logit)} → sigmoide ${item.score.toFixed(3)}`, 'formula'),
    el('p', 'La sigmoide non cambia il ranking e non è una probabilità calibrata. I token mostrano l’input, non il loro contributo. I punteggi INT8 possono differire da quelli del modello originale.', 'note'));
  explanation.open = true;
  explanation.hidden = false;
}

function renderRanking(items) {
  results.replaceChildren();
  items.forEach((item, index) => {
    const row = el('li', undefined, index ? 'result' : 'result lead');
    const number = el('span', String(index + 1).padStart(2, '0'), 'ordinal');
    number.setAttribute('aria-hidden', 'true');
    const content = el('div');
    content.append(el('p', `Ingresso #${item.index + 1} · Logit ${signed(item.logit)}`, 'result-meta'), el('p', item.passage));
    const aside = el('div', undefined, 'result-aside');
    const details = el('button', 'Dettagli', 'quiet');
    details.type = 'button';
    details.setAttribute('aria-label', `Dettagli del passaggio ${item.index + 1}`);
    details.addEventListener('click', () => showExplanation(item));
    aside.append(el('span', item.score.toFixed(3), 'score'), details);
    row.append(number, content, aside);
    results.append(row);
  });
  showExplanation(items[0]);
  explanation.open = false;
  message(`${items.length} passaggi riordinati · punteggio più alto prima.`);
}

function fail(text) {
  setRunning(false);
  message(text, true);
}

function getWorker() {
  if (worker) return worker;
  worker = new Worker(new URL('./worker.js', import.meta.url), {type: 'module'});
  worker.onerror = error => {
    console.error(error);
    worker.terminate();
    worker = undefined;
    fail('Impossibile avviare il modello. Riprova con un browser recente e verifica la connessione.');
  };
  worker.onmessage = ({data}) => {
    switch (data.type) {
      case 'download':
        progress.max = 100;
        progress.value = data.progress;
        message(`Download del modello: ${Math.round(data.progress)}%`);
        break;
      case 'ranking':
        progress.max = data.total;
        progress.value = data.completed;
        message(`Punteggi calcolati: ${data.completed} / ${data.total}`);
        break;
      case 'results':
        renderRanking(data.results);
        setRunning(false);
        break;
      case 'error':
        console.error(data.detail);
        fail('Calcolo non riuscito. Riprova con meno passaggi o ricarica la pagina.');
        break;
    }
  };
  return worker;
}

for (const name of Object.keys(examples)) preset.add(new Option(name, name));
applyPreset();
run.disabled = false;
preset.addEventListener('change', applyPreset);
for (const field of [query, corpus]) {
  field.addEventListener('input', () => {
    updateCount();
    clearRanking('Ingresso modificato. Riordina per aggiornare i risultati.');
  });
}

form.addEventListener('submit', event => {
  event.preventDefault();
  if (busy) return;
  const text = query.value.trim();
  const docs = passages();
  if (!text || text.length > 600) return fail('Scrivi una domanda tra 1 e 600 caratteri.');
  if (!docs.length || docs.length > 20 || docs.some(doc => doc.length > 6000)) {
    return fail('Inserisci da 1 a 20 passaggi, con al massimo 6.000 caratteri per riga.');
  }
  clearRanking('Avvio del modello…');
  setRunning(true);
  try {
    getWorker().postMessage({query: text, passages: docs});
  } catch (error) {
    console.error(error);
    fail('Impossibile avviare il modello in questo browser.');
  }
});
