import {
  AutoModelForSequenceClassification, AutoTokenizer, Tensor, env,
} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js';

const MAX_TOKENS = 512;
const MODEL = 'setaccio';
env.localModelPath = './models/';
env.allowLocalModels = true;
env.allowRemoteModels = false;
env.backends.onnx.wasm.numThreads = 1;
let resources;
let busy = false;

function loadModel() {
  resources ??= (async () => {
    const tokenizer = await AutoTokenizer.from_pretrained(MODEL);
    const model = await AutoModelForSequenceClassification.from_pretrained(MODEL, {
      device: 'wasm',
      dtype: 'q8',
      progress_callback: ({status, file, progress}) => {
        if (status === 'progress' && file?.endsWith('.onnx') && Number.isFinite(progress)) {
          self.postMessage({type: 'download', progress});
        }
      },
    });
    return {tokenizer, model};
  })().catch(error => { resources = undefined; throw error; });
  return resources;
}

function encodePair(tokenizer, query, passage) {
  const q = tokenizer.encode(query, {add_special_tokens: false});
  const d = tokenizer.encode(passage, {add_special_tokens: false});
  const original = q.length + d.length + 3;
  // The pinned tokenizer template is [CLS] query [SEP] passage [SEP].
  // Truncate the longest side first, keeping all three special tokens.
  while (q.length + d.length > MAX_TOKENS - 3) {
    (q.length > d.length ? q : d).pop();
  }
  const single = tokenizer.encode(query);
  const ids = [single[0], ...q, tokenizer.sep_token_id, ...d, tokenizer.sep_token_id];
  const segments = ['special', ...q.map(() => 'query'), 'special', ...d.map(() => 'passage'), 'special'];
  const qTokens = tokenizer.tokenize(query).slice(0, q.length);
  const dTokens = tokenizer.tokenize(passage).slice(0, d.length);
  const tokens = ['[CLS]', ...qTokens, '[SEP]', ...dTokens, '[SEP]'];
  return {ids, tokens: tokens.slice(0, 64).map((token, i) => ({token, segment: segments[i]})), original};
}

self.onmessage = async ({data: {query, passages}}) => {
  if (busy) return;
  busy = true;
  try {
    const {tokenizer, model} = await loadModel();
    const results = [];
    for (const [index, passage] of passages.entries()) {
      const {ids, tokens, original} = encodePair(tokenizer, query, passage);
      const dims = [1, ids.length];
      const input_ids = new Tensor('int64', BigInt64Array.from(ids, id => BigInt(id)), dims);
      const attention_mask = new Tensor('int64', new BigInt64Array(ids.length).fill(1n), dims);
      const {logits} = await model({input_ids, attention_mask});
      const logit = Number(logits.data[0]);
      if (!Number.isFinite(logit)) throw new Error('Il modello ha restituito un punteggio non valido.');
      results.push({index, passage, logit, score: 1 / (1 + Math.exp(-logit)), tokens, used: ids.length, original});
      self.postMessage({type: 'ranking', completed: results.length, total: passages.length});
    }
    results.sort((a, b) => b.logit - a.logit || a.index - b.index);
    self.postMessage({type: 'results', results});
  } catch (error) {
    self.postMessage({type: 'error', detail: error.message || String(error)});
  } finally {
    busy = false;
  }
};
