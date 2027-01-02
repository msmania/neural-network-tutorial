// Run with: node --test
import test from 'node:test';
import assert from 'node:assert/strict';
import { gzipSync } from 'node:zlib';
import { Network, mulberry32 } from '../js/nn.js';
import { parseIDX, parseCSV, gunzipIfNeeded, datasetsFromFiles, downsample } from '../js/mnist.js';

test('softmax output sums to 1', () => {
  const net = new Network([6, 5, 4], 3);
  const x = Float32Array.from([0.1, 0.9, 0, 0.5, 0.3, 1]);
  const probs = net.forward(x, 1)[net.L];
  const sum = probs.reduce((s, p) => s + p, 0);
  assert.ok(Math.abs(sum - 1) < 1e-5);
});

test('backprop matches the numerical gradient', () => {
  // Nudge each parameter by ±eps and compare (L(+) - L(-)) / 2eps
  // with what backprop computed.
  const net = new Network([5, 4, 3, 3], 7, { float64: true });
  const rand = mulberry32(11);
  const B = 4;
  const X = Float64Array.from({ length: B * 5 }, () => rand());
  const y = [0, 2, 1, 2];
  net.gradients(X, y, B);
  const eps = 1e-5;
  for (let l = 0; l < net.L; l++) {
    for (const [params, grads] of [[net.W[l], net.gW[l]], [net.b[l], net.gb[l]]]) {
      const analytic = Array.from(grads);
      for (let k = 0; k < params.length; k++) {
        const keep = params[k];
        params[k] = keep + eps;
        const up = net.loss(X, y, B);
        params[k] = keep - eps;
        const down = net.loss(X, y, B);
        params[k] = keep;
        const numeric = (up - down) / (2 * eps);
        assert.ok(Math.abs(numeric - analytic[k]) < 1e-6, `layer ${l} param ${k}: ${numeric} vs ${analytic[k]}`);
      }
    }
  }
});

test('training lowers the loss on a toy problem', () => {
  // Class = which half of the input is brighter.
  const net = new Network([4, 8, 2], 5);
  const rand = mulberry32(2);
  const B = 16;
  const X = new Float32Array(B * 4);
  const y = new Uint8Array(B);
  let first = 0, last = 0;
  for (let step = 0; step < 300; step++) {
    for (let n = 0; n < B; n++) {
      for (let i = 0; i < 4; i++) X[n * 4 + i] = rand();
      y[n] = X[n * 4] + X[n * 4 + 1] > X[n * 4 + 2] + X[n * 4 + 3] ? 0 : 1;
    }
    const { loss } = net.trainBatch(X, y, B, 0.3);
    if (step === 0) first = loss;
    last = loss;
  }
  assert.ok(last < first * 0.5, `loss went from ${first} to ${last}`);
});

function idx(dims, data) {
  const bytes = new Uint8Array(4 + 4 * dims.length + data.length);
  bytes[2] = 0x08;
  bytes[3] = dims.length;
  const view = new DataView(bytes.buffer);
  dims.forEach((d, k) => view.setUint32(4 + 4 * k, d));
  bytes.set(data, 4 + 4 * dims.length);
  return bytes;
}

test('IDX files parse, gzipped or not, and pair up by length', async () => {
  const images = new Uint8Array(3 * 784).map((_, k) => k % 256);
  const labels = Uint8Array.from([3, 1, 4]);
  const imgFile = idx([3, 28, 28], images);
  const labFile = idx([3], labels);
  assert.equal(parseIDX(imgFile).kind, 'images');
  assert.equal(parseIDX(labFile).kind, 'labels');
  const gz = new Uint8Array(gzipSync(imgFile));
  assert.deepEqual(await gunzipIfNeeded(gz), imgFile);
  const { train, test: testSet } = await datasetsFromFiles([
    { name: 'train-labels-idx1-ubyte', bytes: labFile },
    { name: 'train-images-idx3-ubyte.gz', bytes: gz },
  ]);
  assert.equal(train.n, 3);
  assert.equal(testSet, null);
  assert.deepEqual(Array.from(train.labels), [3, 1, 4]);
  assert.equal(train.images[783], 783 % 256);
});

test('CSV with a header parses', () => {
  const header = ['label', ...Array.from({ length: 784 }, (_, k) => `pixel${k}`)].join(',');
  const row = (label, v) => [label, ...Array.from({ length: 784 }, (_, k) => (k === 5 ? v : 0))].join(',');
  const text = `${header}\n${row(7, 255)}\r\n${row(2, 128)}\n`;
  const set = parseCSV(new TextEncoder().encode(text));
  assert.equal(set.n, 2);
  assert.deepEqual(Array.from(set.labels), [7, 2]);
  assert.equal(set.images[5], 255);
  assert.equal(set.images[784 + 5], 128);
});

test('CSV with the wrong number of columns is rejected', () => {
  assert.throws(() => parseCSV(new TextEncoder().encode('1,2,3\n')), /785/);
});

test('downsample averages blocks', () => {
  const img = new Uint8Array(784).fill(0);
  img[0] = 200; img[1] = 100; img[28] = 60; img[29] = 40; // top-left 2x2 block
  const small = downsample(img, 1, 2);
  assert.equal(small.length, 196);
  assert.equal(small[0], 100);
  assert.equal(small[1], 0);
});
