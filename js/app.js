// app.js — the page: loading data, running the training loop, and drawing.
// The network itself lives in nn.js; nothing here changes how it learns.

import { Network, mulberry32 } from './nn.js';
import { datasetsFromFiles, downsample, SIDE, PIXELS } from './mnist.js';

const $ = (id) => document.getElementById(id);

const CAP_HIDDEN = 16;   // hidden nodes drawn per layer; the rest still train
const EVAL_EVERY = 100;  // batches between validation checks
const EVAL_SAMPLES = 1000;
const MAX_POINTS = 600;  // chart history length before it is thinned

const S = {
  raw: null,        // { train, val, hasTest } at 28x28
  data: null,       // the same, shrunk to the chosen input size
  cfg: null,        // { hidden, res, seed }
  live: { lr: 0.1, batch: 32 },
  net: null,
  running: false,
  mode: 'weight',   // 'weight' or 'delta' (last update)
  selected: null,   // { layer, index }
  probe: null,      // pixel picked in the detail heatmap
  sampleRaw: null,  // Uint8Array(784) currently shown to the network
  sampleLabel: null,
  sampleInput: null,
  sampleAt: -1,
  layout: null,
};

// ---------------------------------------------------------------- theme

const T = {};
function hexRGB(hex) {
  const v = parseInt(hex.replace('#', ''), 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}
function readTheme() {
  const cs = getComputedStyle(document.documentElement);
  for (const k of ['surface', 'surface2', 'text', 'text2', 'border', 'pos', 'neg', 'mid', 's1', 's2', 'accent']) {
    T[k] = cs.getPropertyValue('--' + k).trim();
  }
  T.posRGB = hexRGB(T.pos);
  T.negRGB = hexRGB(T.neg);
  T.midRGB = hexRGB(T.mid);
  T.textRGB = hexRGB(T.text);
  T.surfaceRGB = hexRGB(T.surface);
}
const rgba = (rgb, a) => `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${a})`;

// -------------------------------------------------------------- helpers

/** Size a canvas for the device pixel ratio and return its context. */
function fit(canvas, w, h) {
  const dpr = window.devicePixelRatio || 1;
  const pw = Math.round(w * dpr), ph = Math.round(h * dpr);
  if (canvas.width !== pw || canvas.height !== ph) {
    canvas.width = pw;
    canvas.height = ph;
    canvas.style.height = h + 'px';
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return ctx;
}
function maxAbs(arr) {
  let m = 0;
  for (let k = 0; k < arr.length; k++) {
    const v = arr[k] < 0 ? -arr[k] : arr[k];
    if (v > m) m = v;
  }
  return m;
}
const MINUS = '\u2212';
const fmtW = (v) => (v < 0 ? MINUS : '') + Math.abs(v).toFixed(2);
const fmtW3 = (v) => (v < 0 ? MINUS : '') + Math.abs(v).toFixed(3);
const fmtD = (v) => (v < 0 ? MINUS : v > 0 ? '+' : '') + Math.abs(v).toFixed(4);
const fmtPct = (v) => (v * 100).toFixed(1) + '%';
const fmtVal = (v) => (S.mode === 'delta' ? fmtD(v) : fmtW(v));

function layerName(l) {
  const L = S.net.L;
  if (l === 0) return 'Input';
  if (l === L) return 'Output';
  return L === 2 ? 'Hidden' : `Hidden ${l}`;
}
function nodeName(l, k) {
  if (l === S.net.L) return `digit ${k}`;
  if (l === 0) {
    const res = S.cfg.res;
    return `pixel r${Math.floor(k / res) + 1} c${(k % res) + 1}`;
  }
  return `${layerName(l)} node ${k + 1}`;
}

// ------------------------------------------------------------- settings

function readSettings() {
  const raw = $('hidden').value.trim();
  let hidden = [];
  if (raw) {
    hidden = raw.split(/[\s,]+/).filter(Boolean).map(Number);
    if (hidden.some((h) => !Number.isInteger(h) || h < 1 || h > 512)) {
      throw new Error('Hidden layers: use whole numbers from 1 to 512, separated by commas.');
    }
    if (hidden.length > 3) throw new Error('Use at most 3 hidden layers.');
  }
  const seed = Number($('seed').value);
  if (!Number.isInteger(seed) || seed < 0) throw new Error('Random seed: use a whole number, 0 or larger.');
  return { hidden, res: Number($('res').value), seed };
}
function readLive() {
  const lr = Number($('lr').value);
  if (lr > 0 && lr <= 5) S.live.lr = lr;
  const batch = Number($('batch').value);
  if (Number.isInteger(batch) && batch >= 1 && batch <= 512) S.live.batch = batch;
}

// ----------------------------------------------------------------- data

function setStatus(text, isError = false) {
  const el = $('dataStatus');
  el.textContent = text;
  el.classList.toggle('error', isError);
}

function applyData(train, test) {
  let val = test;
  const hasTest = !!test;
  if (!test) {
    // No test set: hold out the tail of the training data for validation.
    const hold = Math.min(Math.floor(train.n * 0.1), 5000);
    if (hold > 0) {
      const cut = train.n - hold;
      val = { images: train.images.subarray(cut * PIXELS), labels: train.labels.subarray(cut), n: hold };
      train = { images: train.images.subarray(0, cut * PIXELS), labels: train.labels.subarray(0, cut), n: cut };
    }
  }
  S.raw = { train, val, hasTest };
  S.sampleRaw = null;
  S.sampleAt = -1;
  const what = hasTest ? 'test images' : 'held out for validation';
  setStatus(`${train.n.toLocaleString()} training images loaded` + (val ? `, ${val.n.toLocaleString()} ${what}.` : '.'));
  $('stValLabel').textContent = hasTest ? 'Test accuracy' : 'Validation accuracy';
  $('valLegend').textContent = hasTest ? 'test' : 'validation';
  rebuild();
}

async function onFiles(event) {
  const files = [...event.target.files];
  if (!files.length) return;
  setStatus(`Reading ${files.length} file${files.length > 1 ? 's' : ''}…`);
  try {
    const parts = await Promise.all(
      files.map(async (f) => ({ name: f.name, bytes: new Uint8Array(await f.arrayBuffer()) })),
    );
    const { train, test } = await datasetsFromFiles(parts);
    applyData(train, test);
  } catch (err) {
    setStatus(`Could not read the files: ${err.message}`, true);
  }
  event.target.value = '';
}

/** The bundled sample is a PNG sheet of 28x28 digits plus a JSON list of labels. */
async function loadSample() {
  setStatus('Loading sample digits…');
  try {
    const [labels, img] = await Promise.all([
      fetch('data/sample-labels.json').then((r) => {
        if (!r.ok) throw new Error(`sample labels: HTTP ${r.status}`);
        return r.json();
      }),
      new Promise((resolve, reject) => {
        const im = new Image();
        im.onload = () => resolve(im);
        im.onerror = () => reject(new Error('sample image did not load'));
        im.src = 'data/sample-digits.png';
      }),
    ]);
    const c = document.createElement('canvas');
    c.width = img.width;
    c.height = img.height;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(img, 0, 0);
    const px = ctx.getImageData(0, 0, c.width, c.height).data;
    const n = labels.length;
    const cols = img.width / SIDE;
    const images = new Uint8Array(n * PIXELS);
    for (let k = 0; k < n; k++) {
      const ox = (k % cols) * SIDE, oy = Math.floor(k / cols) * SIDE;
      for (let r = 0; r < SIDE; r++) {
        for (let col = 0; col < SIDE; col++) {
          images[k * PIXELS + r * SIDE + col] = px[((oy + r) * c.width + ox + col) * 4];
        }
      }
    }
    applyData({ images, labels: Uint8Array.from(labels), n }, null);
  } catch (err) {
    setStatus(`Could not load the sample: ${err.message}`, true);
  }
}

function shrink(set, factor) {
  return set && { images: downsample(set.images, set.n, factor), labels: set.labels, n: set.n };
}
function toInput(raw784) {
  const small = downsample(raw784, 1, SIDE / S.cfg.res);
  const x = new Float32Array(small.length);
  for (let i = 0; i < small.length; i++) x[i] = small[i] / 255;
  return x;
}

// ------------------------------------------------------ network & state

function rebuild() {
  let cfg;
  try {
    cfg = readSettings();
    $('netError').hidden = true;
  } catch (err) {
    $('netError').textContent = err.message;
    $('netError').hidden = false;
    return;
  }
  setRunning(false);
  readLive();
  S.cfg = cfg;
  const nIn = cfg.res * cfg.res;
  const factor = SIDE / cfg.res;
  S.data = S.raw ? { train: shrink(S.raw.train, factor), val: shrink(S.raw.val, factor) } : null;
  S.net = new Network([nIn, ...cfg.hidden, 10], cfg.seed);
  S.rng = mulberry32(cfg.seed + 1000);
  S.epoch = 0;
  S.cursor = 0;
  S.batches = 0;
  S.emaLoss = null;
  S.emaAcc = null;
  S.valAcc = null;
  S.stride = 1;
  S.hist = { x: [], loss: [], ema: [], acc: [] };
  S.valHist = { x: [], acc: [] };
  S.X = null;
  S.order = null;
  if (S.data) {
    S.order = new Uint32Array(S.data.train.n);
    for (let k = 0; k < S.order.length; k++) S.order[k] = k;
    shuffle();
    if (S.data.val) {
      S.valAcc = evaluate();
      S.valHist.x.push(0);
      S.valHist.acc.push(S.valAcc);
    }
  }
  if (S.selected && (S.selected.layer > S.net.L || S.selected.index >= S.net.sizes[S.selected.layer])) S.selected = null;
  S.probe = null;
  if (!S.sampleRaw && S.raw && S.raw.val) nextSample();
  S.sampleInput = S.sampleRaw ? toInput(S.sampleRaw) : new Float32Array(nIn);

  const sizes = S.net.sizes;
  $('netSummary').textContent = `${sizes.join(' → ')} nodes · ${S.net.paramCount().toLocaleString()} parameters`;
  const shownAll = cfg.hidden.every((h) => h <= CAP_HIDDEN);
  $('graphHint').textContent =
    'Each square in the first layer shows that node\u2019s incoming weights, one per input pixel. Tap any node for its numbers.' +
    (shownAll ? '' : ` Layers with more than ${CAP_HIDDEN} nodes show the first ${CAP_HIDDEN}; all of them train.`);
  $('toggle').disabled = !S.data;
  $('stepBtn').disabled = !S.data;
  $('nextSample').disabled = !(S.raw && S.raw.val);
  buildDetail();
  renderAll();
}

function shuffle() {
  const o = S.order;
  for (let k = o.length - 1; k > 0; k--) {
    const j = Math.floor(S.rng() * (k + 1));
    const t = o[k]; o[k] = o[j]; o[j] = t;
  }
}

/** One mini-batch of SGD. */
function trainOne() {
  const train = S.data.train;
  const nIn = S.net.sizes[0];
  const B = Math.min(S.live.batch, train.n);
  if (S.cursor + B > train.n) {
    shuffle();
    S.cursor = 0;
    S.epoch++;
  }
  if (!S.X || S.X.length !== B * nIn) {
    S.X = new Float32Array(B * nIn);
    S.y = new Uint8Array(B);
  }
  for (let n = 0; n < B; n++) {
    const at = S.order[S.cursor + n];
    const src = at * nIn, dst = n * nIn;
    for (let i = 0; i < nIn; i++) S.X[dst + i] = train.images[src + i] / 255; // scale pixels to 0-1
    S.y[n] = train.labels[at];
  }
  S.cursor += B;
  const { loss, correct } = S.net.trainBatch(S.X, S.y, B, S.live.lr);
  S.batches++;
  const acc = correct / B;
  // Smooth the noisy per-batch numbers with a moving average.
  S.emaLoss = S.emaLoss === null ? loss : 0.95 * S.emaLoss + 0.05 * loss;
  S.emaAcc = S.emaAcc === null ? acc : 0.95 * S.emaAcc + 0.05 * acc;
  if (S.batches % S.stride === 0) {
    const h = S.hist;
    h.x.push(S.batches); h.loss.push(loss); h.ema.push(S.emaLoss); h.acc.push(S.emaAcc);
    if (h.x.length > MAX_POINTS) {
      for (const key of ['x', 'loss', 'ema', 'acc']) h[key] = h[key].filter((_, k) => k % 2 === 1);
      S.stride *= 2;
    }
  }
  if (S.data.val && S.batches % EVAL_EVERY === 0) {
    S.valAcc = evaluate();
    S.valHist.x.push(S.batches);
    S.valHist.acc.push(S.valAcc);
    if (S.valHist.x.length > MAX_POINTS) {
      for (const key of ['x', 'acc']) S.valHist[key] = S.valHist[key].filter((_, k) => k % 2 === 1);
    }
  }
}

/** Accuracy on (up to 1,000 of) the held-out digits. */
function evaluate() {
  const val = S.data.val;
  const nIn = S.net.sizes[0];
  const total = Math.min(val.n, EVAL_SAMPLES);
  const B = Math.min(100, total);
  const X = new Float32Array(B * nIn);
  let correct = 0, seen = 0;
  for (let start = 0; start + B <= total; start += B) {
    for (let k = 0; k < B * nIn; k++) X[k] = val.images[start * nIn + k] / 255;
    const probs = S.net.forward(X, B)[S.net.L];
    for (let n = 0; n < B; n++) {
      let best = 0;
      for (let j = 1; j < 10; j++) if (probs[n * 10 + j] > probs[n * 10 + best]) best = j;
      if (best === val.labels[start + n]) correct++;
    }
    seen += B;
  }
  return seen ? correct / seen : null;
}

// -------------------------------------------------------- training loop

let lastStepTs = 0;
let lastSlowTs = 0;

function setRunning(on) {
  S.running = on && !!S.data;
  $('toggle').textContent = S.running ? 'Pause' : 'Start';
  if (S.running) {
    lastStepTs = 0;
    requestAnimationFrame(frame);
  }
}

function frame(ts) {
  if (!S.running) return;
  const speed = $('speed').value;
  let stepped = false;
  if (speed === 'max') {
    const t0 = performance.now();
    do trainOne(); while (performance.now() - t0 < 12);
    stepped = true;
  } else if (ts - lastStepTs >= 1000 / Number(speed)) {
    trainOne();
    lastStepTs = ts;
    stepped = true;
  }
  if (stepped) {
    renderGraph();
    renderStats();
    if (ts - lastSlowTs > 200) {
      lastSlowTs = ts;
      renderCharts();
      updateDetail();
    }
  }
  requestAnimationFrame(frame);
}

// ---------------------------------------------------------------- graph

const heat = document.createElement('canvas');
const heatCtx = heat.getContext('2d');
let heatImg = null;

/** Paint res x res values as a blue/red heatmap into the shared scratch canvas. */
function paintHeat(values, offset, res, max) {
  if (heat.width !== res) { heat.width = heat.height = res; heatImg = null; }
  if (!heatImg) heatImg = heatCtx.createImageData(res, res);
  const d = heatImg.data;
  const mid = T.midRGB;
  for (let i = 0; i < res * res; i++) {
    const v = values[offset + i];
    const t = Math.min(1, Math.abs(v) / max);
    const to = v >= 0 ? T.posRGB : T.negRGB;
    d[i * 4] = mid[0] + (to[0] - mid[0]) * t;
    d[i * 4 + 1] = mid[1] + (to[1] - mid[1]) * t;
    d[i * 4 + 2] = mid[2] + (to[2] - mid[2]) * t;
    d[i * 4 + 3] = 255;
  }
  heatCtx.putImageData(heatImg, 0, 0);
  return heat;
}
/** Paint a 0-1 grayscale input image (white digit on black). */
function paintGray(values, res) {
  if (heat.width !== res) { heat.width = heat.height = res; heatImg = null; }
  if (!heatImg) heatImg = heatCtx.createImageData(res, res);
  const d = heatImg.data;
  for (let i = 0; i < res * res; i++) {
    const g = Math.round(values[i] * 255);
    d[i * 4] = d[i * 4 + 1] = d[i * 4 + 2] = g;
    d[i * 4 + 3] = 255;
  }
  heatCtx.putImageData(heatImg, 0, 0);
  return heat;
}

function layoutGraph(W) {
  const sizes = S.net.sizes, L = S.net.L;
  const roomy = W >= 640; // larger nodes when there is space
  const grid = Math.max(56, Math.min(roomy ? 168 : 120, W * 0.2));
  const padL = 6, padR = 58, top = 30, rowH = roomy ? 42 : 34;
  const r = roomy ? 15 : 11;
  let maxCount = 0;
  const counts = [0];
  for (let l = 1; l <= L; l++) {
    counts[l] = l === L ? sizes[l] : Math.min(sizes[l], CAP_HIDDEN);
    maxCount = Math.max(maxCount, counts[l]);
  }
  const bodyH = Math.max(maxCount * rowH, grid + 24);
  const H = top + bodyH + 20;
  const cy = top + bodyH / 2;
  const gridRight = padL + grid;
  const xLast = W - padR;
  const layers = [{ x: padL + grid / 2, y: cy, size: grid, nodes: [] }];
  const nodes = [];
  for (let l = 1; l <= L; l++) {
    const x = gridRight + (xLast - gridRight) * (l / L);
    const layer = { x, nodes: [], hiddenMore: sizes[l] - counts[l] };
    for (let k = 0; k < counts[l]; k++) {
      const node = { layer: l, index: k, x, y: cy + (k - (counts[l] - 1) / 2) * rowH, r, tile: l === 1 };
      layer.nodes.push(node);
      nodes.push(node);
    }
    layers.push(layer);
  }
  return { W, H, top, cy, layers, nodes, bodyBottom: top + bodyH };
}

function renderGraph() {
  const canvas = $('net');
  const W = canvas.clientWidth;
  if (!W || !S.net) return;
  const lay = layoutGraph(W);
  S.layout = lay;
  const ctx = fit(canvas, W, lay.H);
  const net = S.net, sizes = net.sizes, L = net.L, res = S.cfg.res;
  const acts = net.forward(S.sampleInput, 1);
  const Wv = S.mode === 'delta' ? net.dW : net.W;
  const bv = S.mode === 'delta' ? net.db : net.b;
  const sel = S.selected;
  const isSel = (n) => sel && sel.layer === n.layer && sel.index === n.index;

  // Column headings.
  ctx.font = '600 11px system-ui, sans-serif';
  ctx.fillStyle = T.text2;
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'center';
  ctx.fillText('Input', lay.layers[0].x, 12);
  for (let l = 1; l <= L; l++) {
    // Short headings when the columns are close together.
    const tight = L > 1 && lay.layers[L].x - lay.layers[L - 1].x < 110;
    const label = l === L ? 'Output' : tight ? `H${l} (${sizes[l]})` : `${layerName(l)} (${sizes[l]})`;
    ctx.fillText(label, lay.layers[l].x, 12);
  }

  // Input grid -> first layer: one line per node. The weights themselves
  // are in the node's square, since 784 lines per node would be a blur.
  const g = lay.layers[0];
  ctx.lineWidth = 1;
  for (const n of lay.layers[1].nodes) {
    ctx.strokeStyle = isSel(n) ? T.accent : T.border;
    ctx.globalAlpha = sel && !isSel(n) ? 0.35 : 0.9;
    ctx.beginPath();
    ctx.moveTo(g.x + g.size / 2, g.y);
    ctx.lineTo(n.x - n.r, n.y);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;

  // Edges between the remaining layers, colored by sign and strength.
  const labels = [];
  for (let l = 1; l < L; l++) {
    const A = lay.layers[l].nodes, Bn = lay.layers[l + 1].nodes;
    const nIn = sizes[l];
    const M = Wv[l];
    const max = maxAbs(M) || 1;
    const labelAll = A.length * Bn.length <= 24;
    for (const pass of [0, 1]) { // pass 1 draws the selected node's edges on top
      for (const b of Bn) {
        for (let ai = 0; ai < A.length; ai++) {
          const a = A[ai];
          const touching = isSel(a) || isSel(b);
          if ((pass === 1) !== !!touching) continue;
          const v = M[b.index * nIn + a.index];
          const t = Math.abs(v) / max;
          ctx.strokeStyle = v >= 0 ? T.pos : T.neg;
          ctx.globalAlpha = (0.08 + 0.9 * t) * (sel && !touching ? 0.12 : 1);
          ctx.lineWidth = 0.6 + 2.4 * t;
          const x1 = a.x + a.r, x2 = b.x - b.r;
          ctx.beginPath();
          ctx.moveTo(x1, a.y);
          ctx.lineTo(x2, b.y);
          ctx.stroke();
          if (touching || (labelAll && !sel)) {
            // Put the number where this node's edges have fanned apart.
            const f = touching ? (isSel(a) ? 0.66 : 0.3) : 0.5 + 0.3 * (A.length > 1 ? ai / (A.length - 1) - 0.5 : 0);
            labels.push({ x: x1 + (x2 - x1) * f, y: a.y + (b.y - a.y) * f, text: fmtVal(v) });
          }
        }
      }
    }
  }
  ctx.globalAlpha = 1;

  // Input image.
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(paintGray(S.sampleInput, res), g.x - g.size / 2, g.y - g.size / 2, g.size, g.size);
  ctx.strokeStyle = T.border;
  ctx.lineWidth = 1;
  ctx.strokeRect(g.x - g.size / 2 + 0.5, g.y - g.size / 2 + 0.5, g.size - 1, g.size - 1);
  ctx.fillStyle = T.text2;
  ctx.font = '10px system-ui, sans-serif';
  ctx.fillText(`${res}×${res} pixels`, g.x, g.y + g.size / 2 + 12);

  // Nodes.
  const probs = acts[L];
  let predicted = 0;
  for (let j = 1; j < sizes[L]; j++) if (probs[j] > probs[predicted]) predicted = j;
  const tileMax = maxAbs(Wv[0]) || 1;
  for (let l = 1; l <= L; l++) {
    const layer = lay.layers[l];
    const layerActs = acts[l];
    const actMax = l === L ? 1 : Math.max(maxAbs(layerActs), 1e-9);
    for (const n of layer.nodes) {
      const a = layerActs[n.index] / actMax; // 0-1: how strongly the node fires
      if (n.tile) {
        ctx.drawImage(paintHeat(Wv[0], n.index * sizes[0], res, tileMax), n.x - n.r, n.y - n.r, n.r * 2, n.r * 2);
        ctx.strokeStyle = rgba(T.textRGB, 0.25 + 0.75 * a);
        ctx.lineWidth = 1 + 1.5 * a;
        ctx.strokeRect(n.x - n.r, n.y - n.r, n.r * 2, n.r * 2);
      } else {
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        ctx.fillStyle = T.surface;
        ctx.fill();
        ctx.fillStyle = rgba(T.textRGB, 0.06 + 0.8 * a);
        ctx.fill();
        ctx.strokeStyle = T.text2;
        ctx.lineWidth = 1;
        ctx.stroke();
      }
      if (isSel(n)) {
        ctx.strokeStyle = T.accent;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        if (n.tile) ctx.rect(n.x - n.r - 3, n.y - n.r - 3, n.r * 2 + 6, n.r * 2 + 6);
        else ctx.arc(n.x, n.y, n.r + 3, 0, Math.PI * 2);
        ctx.stroke();
      }
      // Bias, under the node.
      ctx.font = '9px ui-monospace, Menlo, Consolas, monospace';
      ctx.textAlign = 'center';
      ctx.fillStyle = T.text2;
      ctx.fillText(fmtVal(bv[l - 1][n.index]), n.x, n.y + n.r + 7);
      // Output nodes: the digit and its probability.
      if (l === L) {
        const hit = n.index === predicted;
        ctx.textAlign = 'left';
        ctx.font = `${hit ? 700 : 500} 12px system-ui, sans-serif`;
        ctx.fillStyle = hit ? T.text : T.text2;
        ctx.fillText(String(n.index), n.x + n.r + 6, n.y);
        ctx.font = `${hit ? 700 : 400} 10px system-ui, sans-serif`;
        ctx.fillText(`${Math.round(probs[n.index] * 100)}%`, n.x + n.r + 18, n.y);
      }
    }
    if (layer.hiddenMore > 0) {
      ctx.font = '10px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillStyle = T.text2;
      ctx.fillText(`+${layer.hiddenMore} more`, layer.x, lay.bodyBottom + 10);
    }
  }

  // Edge numbers, on small plates so they stay readable over the lines.
  ctx.font = '10px ui-monospace, Menlo, Consolas, monospace';
  ctx.textAlign = 'center';
  for (const lab of labels) {
    const w = ctx.measureText(lab.text).width + 6;
    ctx.fillStyle = rgba(T.surfaceRGB, 0.9);
    ctx.fillRect(lab.x - w / 2, lab.y - 7, w, 14);
    ctx.fillStyle = T.text;
    ctx.fillText(lab.text, lab.x, lab.y + 0.5);
  }
}

function onGraphClick(event) {
  if (!S.layout) return;
  const rect = $('net').getBoundingClientRect();
  const x = event.clientX - rect.left, y = event.clientY - rect.top;
  let best = null, bestD = 20 * 20;
  for (const n of S.layout.nodes) {
    const d = (n.x - x) ** 2 + (n.y - y) ** 2;
    if (d < bestD) { bestD = d; best = n; }
  }
  const same = best && S.selected && S.selected.layer === best.layer && S.selected.index === best.index;
  S.selected = best && !same ? { layer: best.layer, index: best.index } : null;
  S.probe = null;
  buildDetail();
  renderGraph();
}

// --------------------------------------------------------- node details

function buildDetail() {
  const box = $('detail');
  const sel = S.selected;
  if (!sel || !S.net) { box.hidden = true; box.innerHTML = ''; return; }
  const L = S.net.L, res = S.cfg.res;
  const incoming = sel.layer === 1
    ? `<div><h4>Incoming weights, one per input pixel</h4>
         <canvas class="heat" id="dHeat" width="${res}" height="${res}" aria-label="Incoming weights as a heatmap"></canvas>
         <p class="hint" id="dProbe">Tap a pixel to read its weight.</p></div>`
    : `<div><h4>Incoming weights</h4><div class="scroll"><table>
         <thead><tr><th>From</th><th>Weight</th><th>Last update</th></tr></thead><tbody id="dIn"></tbody></table></div></div>`;
  const outgoing = sel.layer < L
    ? `<div><h4>Outgoing weights</h4><div class="scroll"><table>
         <thead><tr><th>To</th><th>Weight</th><th>Last update</th></tr></thead><tbody id="dOut"></tbody></table></div></div>`
    : '';
  box.innerHTML = `
    <button type="button" class="btn ghost close" id="closeDetail">Close</button>
    <h3>${nodeName(sel.layer, sel.index)}</h3>
    <div class="kv">
      <span>Bias <b id="dBias"></b></span>
      <span>Last update <b id="dDb"></b></span>
      <span>${sel.layer === L ? 'Probability' : 'Activation'} <b id="dAct"></b></span>
    </div>
    <div class="cols">${incoming}${outgoing}</div>`;
  box.hidden = false;
  $('closeDetail').addEventListener('click', () => { S.selected = null; buildDetail(); renderGraph(); });
  const heatEl = $('dHeat');
  if (heatEl) {
    const pick = (e) => {
      const r = heatEl.getBoundingClientRect();
      const col = Math.min(res - 1, Math.max(0, Math.floor(((e.clientX - r.left) / r.width) * res)));
      const row = Math.min(res - 1, Math.max(0, Math.floor(((e.clientY - r.top) / r.height) * res)));
      S.probe = row * res + col;
      updateDetail();
    };
    heatEl.addEventListener('pointerdown', pick);
    heatEl.addEventListener('pointermove', (e) => { if (e.pointerType === 'mouse' || e.buttons) pick(e); });
  }
  updateDetail();
}

function updateDetail() {
  const sel = S.selected;
  if (!sel || $('detail').hidden) return;
  const net = S.net, sizes = net.sizes, L = net.L, res = S.cfg.res;
  const l = sel.layer, k = sel.index;
  const acts = net.forward(S.sampleInput, 1);
  $('dBias').textContent = fmtW3(net.b[l - 1][k]);
  $('dDb').textContent = fmtD(net.db[l - 1][k]);
  $('dAct').textContent = l === L ? fmtPct(acts[l][k]) : acts[l][k].toFixed(3);
  const nIn = sizes[l - 1];
  const heatEl = $('dHeat');
  if (heatEl) {
    const M = S.mode === 'delta' ? net.dW[0] : net.W[0];
    const ctx = heatEl.getContext('2d');
    ctx.drawImage(paintHeat(M, k * nIn, res, maxAbs(M) || 1), 0, 0);
    if (S.probe !== null) {
      const row = Math.floor(S.probe / res), col = S.probe % res;
      $('dProbe').textContent =
        `Row ${row + 1}, column ${col + 1}: weight ${fmtW3(net.W[0][k * nIn + S.probe])}, ` +
        `last update ${fmtD(net.dW[0][k * nIn + S.probe])}, input ${S.sampleInput[S.probe].toFixed(2)}`;
    }
  }
  const inBody = $('dIn');
  if (inBody) {
    let html = '';
    for (let i = 0; i < nIn; i++) {
      html += `<tr><td>${nodeName(l - 1, i)}</td><td>${fmtW3(net.W[l - 1][k * nIn + i])}</td><td>${fmtD(net.dW[l - 1][k * nIn + i])}</td></tr>`;
    }
    inBody.innerHTML = html;
  }
  const outBody = $('dOut');
  if (outBody) {
    let html = '';
    const n = sizes[l];
    for (let j = 0; j < sizes[l + 1]; j++) {
      html += `<tr><td>${nodeName(l + 1, j)}</td><td>${fmtW3(net.W[l][j * n + k])}</td><td>${fmtD(net.dW[l][j * n + k])}</td></tr>`;
    }
    outBody.innerHTML = html;
  }
}

// --------------------------------------------------------------- charts

function niceCeil(v) {
  const steps = [0.1, 0.25, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 10];
  for (const s of steps) if (v <= s) return s;
  return Math.ceil(v);
}

/**
 * A small line chart. series: [{ name, color, xs, ys, width, alpha }].
 * One y-axis; hovering or touching shows the values at that batch.
 */
function drawChart(canvas, series, opt) {
  const W = canvas.clientWidth, H = canvas.clientHeight;
  if (!W) return;
  const ctx = fit(canvas, W, H);
  const m = { l: 36, r: 10, t: 8, b: 22 };
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  let xMax = 1;
  for (const s of series) if (s.xs.length) xMax = Math.max(xMax, s.xs[s.xs.length - 1]);
  const X = (x) => m.l + (x / xMax) * pw;
  const Y = (y) => m.t + ph - (Math.min(y, opt.yMax) / opt.yMax) * ph;

  ctx.font = '10px system-ui, sans-serif';
  ctx.textBaseline = 'middle';
  for (let k = 0; k <= 4; k++) {
    const v = (opt.yMax * k) / 4;
    ctx.strokeStyle = T.border;
    ctx.globalAlpha = k === 0 ? 1 : 0.55;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(m.l, Math.round(Y(v)) + 0.5);
    ctx.lineTo(W - m.r, Math.round(Y(v)) + 0.5);
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.fillStyle = T.text2;
    ctx.textAlign = 'right';
    ctx.fillText(opt.yFmt(v), m.l - 6, Y(v));
  }
  ctx.fillStyle = T.text2;
  ctx.textAlign = 'left';
  ctx.fillText('0', m.l, H - 9);
  ctx.textAlign = 'right';
  ctx.fillText(`${xMax.toLocaleString()} batches`, W - m.r, H - 9);

  const hasData = series.some((s) => s.xs.length > 0);
  if (!hasData) {
    ctx.textAlign = 'center';
    ctx.fillText('Starts when training begins', m.l + pw / 2, m.t + ph / 2);
    return;
  }
  for (const s of series) {
    if (!s.xs.length) continue;
    ctx.strokeStyle = s.color;
    ctx.globalAlpha = s.alpha ?? 1;
    ctx.lineWidth = s.width ?? 2;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    for (let k = 0; k < s.xs.length; k++) {
      if (k === 0) ctx.moveTo(X(s.xs[k]), Y(s.ys[k]));
      else ctx.lineTo(X(s.xs[k]), Y(s.ys[k]));
    }
    ctx.stroke();
    if (s.xs.length === 1) {
      ctx.fillStyle = s.color;
      ctx.beginPath();
      ctx.arc(X(s.xs[0]), Y(s.ys[0]), 3, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }

  // Hover layer: crosshair plus the values nearest to the pointer.
  if (canvas._hx != null) {
    const xData = Math.max(0, Math.min(xMax, ((canvas._hx - m.l) / pw) * xMax));
    const rows = [];
    let snapX = null;
    for (const s of series) {
      if (!s.name || !s.xs.length) continue;
      let best = 0;
      for (let k = 1; k < s.xs.length; k++) if (Math.abs(s.xs[k] - xData) < Math.abs(s.xs[best] - xData)) best = k;
      if (snapX === null) snapX = s.xs[best];
      rows.push({ s, x: s.xs[best], y: s.ys[best] });
    }
    if (rows.length) {
      const cx = X(snapX);
      ctx.strokeStyle = T.text2;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(Math.round(cx) + 0.5, m.t);
      ctx.lineTo(Math.round(cx) + 0.5, m.t + ph);
      ctx.stroke();
      for (const r of rows) {
        ctx.fillStyle = r.s.color;
        ctx.strokeStyle = T.surface;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(X(r.x), Y(r.y), 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
      const lines = [`batch ${snapX.toLocaleString()}`, ...rows.map((r) => `${r.s.name} ${opt.yFmt(r.y)}`)];
      ctx.font = '11px system-ui, sans-serif';
      const bw = Math.max(...lines.map((t) => ctx.measureText(t).width)) + 26;
      const bh = lines.length * 15 + 8;
      const bx = cx + 10 + bw > W - m.r ? cx - 10 - bw : cx + 10;
      const by = m.t + 2;
      ctx.fillStyle = T.surface;
      ctx.strokeStyle = T.border;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(bx, by, bw, bh, 6);
      ctx.fill();
      ctx.stroke();
      ctx.textAlign = 'left';
      lines.forEach((t, k) => {
        const ty = by + 11 + k * 15;
        if (k > 0) {
          ctx.fillStyle = rows[k - 1].s.color;
          ctx.fillRect(bx + 8, ty - 1.5, 10, 3);
        }
        ctx.fillStyle = k === 0 ? T.text2 : T.text;
        ctx.fillText(t, bx + (k === 0 ? 8 : 22), ty);
      });
    }
  }
}

function renderCharts() {
  const h = S.hist;
  const lossMax = niceCeil(Math.max(0.1, ...h.loss, ...h.ema));
  drawChart($('lossChart'), [
    { color: T.s1, xs: h.x, ys: h.loss, width: 1, alpha: 0.3 },
    { name: 'loss (smoothed)', color: T.s1, xs: h.x, ys: h.ema, width: 2 },
  ], { yMax: lossMax, yFmt: (v) => v.toFixed(2) });
  drawChart($('accChart'), [
    { name: 'training', color: T.s1, xs: h.x, ys: h.acc, width: 2 },
    { name: $('valLegend').textContent, color: T.s2, xs: S.valHist.x, ys: S.valHist.acc, width: 2 },
  ], { yMax: 1, yFmt: (v) => `${Math.round(v * 100)}%` });
}

function wireChartHover(canvas) {
  const set = (e) => {
    canvas._hx = e.clientX - canvas.getBoundingClientRect().left;
    renderCharts();
  };
  canvas.addEventListener('pointermove', set);
  canvas.addEventListener('pointerdown', set);
  canvas.addEventListener('pointerleave', () => { canvas._hx = null; renderCharts(); });
}

// ---------------------------------------------------- stats & prediction

function renderStats() {
  const n = S.data ? S.data.train.n : 0;
  $('stEpoch').textContent = n ? (S.epoch + S.cursor / n).toFixed(2) : '0';
  $('stBatch').textContent = S.batches.toLocaleString();
  $('stLoss').textContent = S.emaLoss === null ? '–' : S.emaLoss.toFixed(3);
  $('stTrain').textContent = S.emaAcc === null ? '–' : fmtPct(S.emaAcc);
  $('stVal').textContent = S.valAcc === null ? '–' : fmtPct(S.valAcc);
  renderPrediction();
}

function buildBars() {
  let html = '';
  for (let d = 0; d < 10; d++) {
    html += `<div class="bar" id="bar${d}"><span>${d}</span><span class="track"><span class="fill"></span></span><span class="pct">0%</span></div>`;
  }
  $('bars').innerHTML = html;
}

function renderPrediction() {
  if (!S.net) return;
  const res = S.cfg.res;
  const seen = $('seen');
  if (seen.width !== res) seen.width = seen.height = res;
  seen.getContext('2d').drawImage(paintGray(S.sampleInput, res), 0, 0);
  const probs = S.net.forward(S.sampleInput, 1)[S.net.L];
  let best = 0;
  for (let j = 1; j < 10; j++) if (probs[j] > probs[best]) best = j;
  for (let d = 0; d < 10; d++) {
    const row = $('bar' + d);
    row.classList.toggle('best', d === best && !!S.sampleRaw);
    row.querySelector('.fill').style.width = `${(probs[d] * 100).toFixed(1)}%`;
    row.querySelector('.pct').textContent = `${Math.round(probs[d] * 100)}%`;
  }
  let text;
  if (!S.sampleRaw) text = 'Draw a digit or load data to see a prediction.';
  else {
    text = (S.sampleLabel === null ? '' : `Label ${S.sampleLabel}. `) + `Prediction: ${best} (${Math.round(probs[best] * 100)}%).`;
    if (S.batches === 0) text += ' The network is untrained, so this is a guess.';
  }
  $('predText').textContent = text;
}

function nextSample() {
  const val = S.raw && S.raw.val;
  if (!val) return;
  S.sampleAt = (S.sampleAt + 1) % val.n;
  S.sampleRaw = val.images.subarray(S.sampleAt * PIXELS, (S.sampleAt + 1) * PIXELS);
  S.sampleLabel = val.labels[S.sampleAt];
  if (S.cfg) S.sampleInput = toInput(S.sampleRaw);
}

// ---------------------------------------------------------- drawing pad

function wirePad() {
  const pad = $('pad');
  const ctx = pad.getContext('2d', { willReadFrequently: true });
  const clear = () => { ctx.fillStyle = '#000'; ctx.fillRect(0, 0, pad.width, pad.height); };
  clear();
  ctx.strokeStyle = '#fff';
  ctx.fillStyle = '#fff';
  ctx.lineWidth = 22;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  let drawing = false, last = null;
  const point = (e) => {
    const r = pad.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * pad.width, ((e.clientY - r.top) / r.height) * pad.height];
  };
  pad.addEventListener('pointerdown', (e) => {
    drawing = true;
    pad.setPointerCapture(e.pointerId);
    last = point(e);
    ctx.fillStyle = '#fff';
    ctx.beginPath();
    ctx.arc(last[0], last[1], 11, 0, Math.PI * 2);
    ctx.fill();
  });
  pad.addEventListener('pointermove', (e) => {
    if (!drawing) return;
    const p = point(e);
    ctx.beginPath();
    ctx.moveTo(last[0], last[1]);
    ctx.lineTo(p[0], p[1]);
    ctx.stroke();
    last = p;
  });
  const finish = () => {
    if (!drawing) return;
    drawing = false;
    const raw = padToDigit(pad, ctx);
    if (raw) {
      S.sampleRaw = raw;
      S.sampleLabel = null;
      S.sampleInput = toInput(raw);
      renderGraph();
      renderPrediction();
      updateDetail();
    }
  };
  pad.addEventListener('pointerup', finish);
  pad.addEventListener('pointercancel', finish);
  $('clearPad').addEventListener('click', clear);
}

/**
 * Turn the drawing into a 28x28 image the way MNIST digits were prepared:
 * scale the digit to fit a 20x20 box, then center it by its center of mass.
 */
function padToDigit(pad, ctx) {
  const { width: w, height: h } = pad;
  const px = ctx.getImageData(0, 0, w, h).data;
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (px[(y * w + x) * 4] > 40) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
  }
  if (x1 < 0) return null;
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
  const scale = 20 / Math.max(bw, bh);
  const small = document.createElement('canvas');
  small.width = small.height = SIDE;
  const sctx = small.getContext('2d', { willReadFrequently: true });
  sctx.imageSmoothingQuality = 'high';
  const draw = (dx, dy) => {
    sctx.fillStyle = '#000';
    sctx.fillRect(0, 0, SIDE, SIDE);
    sctx.drawImage(pad, x0, y0, bw, bh, 14 - (bw * scale) / 2 + dx, 14 - (bh * scale) / 2 + dy, bw * scale, bh * scale);
    return sctx.getImageData(0, 0, SIDE, SIDE).data;
  };
  let d = draw(0, 0);
  let sum = 0, cx = 0, cy = 0;
  for (let y = 0; y < SIDE; y++) {
    for (let x = 0; x < SIDE; x++) {
      const v = d[(y * SIDE + x) * 4];
      sum += v; cx += v * x; cy += v * y;
    }
  }
  if (sum > 0) d = draw(13.5 - cx / sum, 13.5 - cy / sum);
  const raw = new Uint8Array(PIXELS);
  for (let i = 0; i < PIXELS; i++) raw[i] = d[i * 4];
  return raw;
}

// ----------------------------------------------------------------- boot

function renderAll() {
  renderGraph();
  renderStats();
  renderCharts();
  updateDetail();
}

function setMode(mode) {
  S.mode = mode;
  $('modeWeight').setAttribute('aria-pressed', String(mode === 'weight'));
  $('modeDelta').setAttribute('aria-pressed', String(mode === 'delta'));
  renderGraph();
  updateDetail();
}

const SAVED_FIELDS = ['hidden', 'res', 'lr', 'batch', 'seed', 'speed'];

function start(saved) {
  // Restore settings if the hosting page reloaded us (optional; see README).
  for (const id of SAVED_FIELDS) if (saved && saved[id] != null) $(id).value = saved[id];
  readTheme();
  buildBars();
  wirePad();
  wireChartHover($('lossChart'));
  wireChartHover($('accChart'));

  $('files').addEventListener('change', onFiles);
  $('loadSample').addEventListener('click', loadSample);
  for (const id of ['hidden', 'res', 'seed']) $(id).addEventListener('change', rebuild);
  for (const id of ['lr', 'batch']) $(id).addEventListener('input', readLive);
  $('toggle').addEventListener('click', () => setRunning(!S.running));
  $('stepBtn').addEventListener('click', () => {
    setRunning(false);
    trainOne();
    renderAll();
  });
  $('resetBtn').addEventListener('click', rebuild);
  $('modeWeight').addEventListener('click', () => setMode('weight'));
  $('modeDelta').addEventListener('click', () => setMode('delta'));
  $('net').addEventListener('click', onGraphClick);
  $('nextSample').addEventListener('click', () => {
    nextSample();
    renderGraph();
    renderPrediction();
    updateDetail();
  });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { readTheme(); renderAll(); });
  new ResizeObserver(() => { renderGraph(); renderCharts(); }).observe($('panel-graph'));
  window.addEventListener('resize', renderCharts);

  rebuild();
}

// `claude.hot` only exists when the page is hosted as a Claude artifact,
// where it carries settings across a reload. Everywhere else this is a no-op.
const hot = window.claude && window.claude.hot;
if (hot && hot.snapshot) {
  hot.snapshot(() => Object.fromEntries(SAVED_FIELDS.map((id) => [id, $(id).value])));
}
if (hot && hot.ready) hot.ready((saved) => start(saved || {}));
else start({});
