// nn.js — a fully connected neural network, written from scratch.
//
// No libraries. Everything is plain loops over typed arrays so that each
// line maps onto the math:
//
//   forward:   z = W·a + b        a' = relu(z)      (hidden layers)
//                                 p  = softmax(z)   (output layer)
//   loss:      L = -log p[label]                    (cross-entropy)
//   backward:  δ_out = p - onehot(label)
//              δ_l   = (Wᵀ·δ_{l+1}) ⊙ relu'(z_l)
//              ∂L/∂W = δ · aᵀ      ∂L/∂b = δ
//   update:    W ← W - lr · ∂L/∂W  (mini-batch SGD)
//
// Layout: layer l connects sizes[l] inputs to sizes[l+1] outputs.
// W[l] is stored row-major: the weight from input i to output j is
// W[l][j * sizes[l] + i]. A batch of B samples is one flat array of
// B * size values, sample after sample.

/** Small seeded random number generator, so runs are reproducible. */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class Network {
  /**
   * @param {number[]} sizes  nodes per layer, e.g. [784, 16, 10]
   * @param {number} seed     seed for the initial weights
   * @param {{float64?: boolean}} opts  float64 is only used by the tests
   */
  constructor(sizes, seed = 1, opts = {}) {
    if (sizes.length < 2) throw new Error('need at least an input and an output layer');
    this.sizes = sizes.slice();
    this.L = sizes.length - 1; // number of weight layers
    this.F = opts.float64 ? Float64Array : Float32Array;
    this.buffers = new Map(); // batch size -> scratch arrays
    this.reset(seed);
  }

  /** (Re)initialize all parameters. */
  reset(seed = 1) {
    const rand = mulberry32(seed);
    // Standard normal via Box-Muller.
    const gauss = () => {
      const u = Math.max(rand(), 1e-12);
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
    };
    this.W = [];  // weights
    this.b = [];  // biases
    this.gW = []; // gradient of the loss w.r.t. W (from the last batch)
    this.gb = [];
    this.dW = []; // the update applied by the last step: -lr * gradient
    this.db = [];
    for (let l = 0; l < this.L; l++) {
      const nIn = this.sizes[l];
      const nOut = this.sizes[l + 1];
      const W = new this.F(nOut * nIn);
      // He initialization: keeps the signal's scale stable through ReLU layers.
      // All-zero weights would make every node in a layer learn the same thing.
      const scale = Math.sqrt(2 / nIn);
      for (let k = 0; k < W.length; k++) W[k] = gauss() * scale;
      this.W.push(W);
      this.b.push(new this.F(nOut)); // biases start at zero
      this.gW.push(new this.F(nOut * nIn));
      this.gb.push(new this.F(nOut));
      this.dW.push(new this.F(nOut * nIn));
      this.db.push(new this.F(nOut));
    }
  }

  /** Total number of trainable parameters. */
  paramCount() {
    let n = 0;
    for (let l = 0; l < this.L; l++) n += this.W[l].length + this.b[l].length;
    return n;
  }

  /** Scratch arrays for a given batch size (activations and deltas). */
  scratch(B) {
    let s = this.buffers.get(B);
    if (!s) {
      s = { a: [null], delta: [null] };
      for (let l = 1; l <= this.L; l++) {
        s.a.push(new this.F(B * this.sizes[l]));
        s.delta.push(new this.F(B * this.sizes[l]));
      }
      this.buffers.set(B, s);
    }
    return s;
  }

  /**
   * Forward pass.
   * @param X  flat array of B * sizes[0] inputs
   * @returns  the activations of every layer; the last one holds the
   *           probabilities, B * sizes[L] values.
   */
  forward(X, B = 1) {
    const s = this.scratch(B);
    s.a[0] = X;
    for (let l = 0; l < this.L; l++) {
      const nIn = this.sizes[l];
      const nOut = this.sizes[l + 1];
      const W = this.W[l];
      const b = this.b[l];
      const input = s.a[l];
      const out = s.a[l + 1];
      const isOutputLayer = l === this.L - 1;
      for (let n = 0; n < B; n++) {
        const xOff = n * nIn;
        const oOff = n * nOut;
        for (let j = 0; j < nOut; j++) {
          let z = b[j];
          const wOff = j * nIn;
          for (let i = 0; i < nIn; i++) z += W[wOff + i] * input[xOff + i];
          // Hidden layers use ReLU. The output layer keeps z for softmax below.
          out[oOff + j] = isOutputLayer ? z : z > 0 ? z : 0;
        }
        if (isOutputLayer) {
          // Softmax: turn scores into probabilities that sum to 1.
          // Subtracting the max first avoids overflow in exp().
          let max = -Infinity;
          for (let j = 0; j < nOut; j++) if (out[oOff + j] > max) max = out[oOff + j];
          let sum = 0;
          for (let j = 0; j < nOut; j++) {
            const e = Math.exp(out[oOff + j] - max);
            out[oOff + j] = e;
            sum += e;
          }
          for (let j = 0; j < nOut; j++) out[oOff + j] /= sum;
        }
      }
    }
    return s.a;
  }

  /**
   * Forward + backward pass. Fills gW / gb with the gradient of the
   * mean loss over the batch. Does not change the weights.
   * @returns {{loss: number, correct: number}} mean loss and number of hits
   */
  gradients(X, labels, B) {
    const s = this.scratch(B);
    const a = this.forward(X, B);
    const nClasses = this.sizes[this.L];
    const probs = a[this.L];

    // Output layer: for softmax + cross-entropy the delta is simply
    // (probabilities - one-hot target). Divide by B to average the batch.
    let loss = 0;
    let correct = 0;
    const dOut = s.delta[this.L];
    for (let n = 0; n < B; n++) {
      const off = n * nClasses;
      const y = labels[n];
      let best = 0;
      for (let j = 0; j < nClasses; j++) {
        dOut[off + j] = (probs[off + j] - (j === y ? 1 : 0)) / B;
        if (probs[off + j] > probs[off + best]) best = j;
      }
      if (best === y) correct++;
      loss -= Math.log(Math.max(probs[off + y], 1e-12));
    }
    loss /= B;

    // Walk backwards through the layers.
    for (let l = this.L - 1; l >= 0; l--) {
      const nIn = this.sizes[l];
      const nOut = this.sizes[l + 1];
      const W = this.W[l];
      const gW = this.gW[l].fill(0);
      const gb = this.gb[l].fill(0);
      const input = a[l];
      const delta = s.delta[l + 1];
      const prevDelta = l > 0 ? s.delta[l].fill(0) : null;
      for (let n = 0; n < B; n++) {
        const xOff = n * nIn;
        const dOff = n * nOut;
        for (let j = 0; j < nOut; j++) {
          const d = delta[dOff + j];
          if (d === 0) continue; // a ReLU node that was off passes no gradient
          const wOff = j * nIn;
          gb[j] += d;
          for (let i = 0; i < nIn; i++) {
            gW[wOff + i] += d * input[xOff + i];          // ∂L/∂W = δ · aᵀ
            if (prevDelta) prevDelta[xOff + i] += W[wOff + i] * d; // Wᵀ·δ
          }
        }
        if (prevDelta) {
          // Multiply by relu'(z): 1 where the node was active, else 0.
          for (let i = 0; i < nIn; i++) if (input[xOff + i] <= 0) prevDelta[xOff + i] = 0;
        }
      }
    }
    return { loss, correct };
  }

  /** One SGD step: W ← W - lr · gradient. Remembers the update in dW / db. */
  applyGradients(lr) {
    for (let l = 0; l < this.L; l++) {
      const W = this.W[l], gW = this.gW[l], dW = this.dW[l];
      for (let k = 0; k < W.length; k++) {
        dW[k] = -lr * gW[k];
        W[k] += dW[k];
      }
      const b = this.b[l], gb = this.gb[l], db = this.db[l];
      for (let j = 0; j < b.length; j++) {
        db[j] = -lr * gb[j];
        b[j] += db[j];
      }
    }
  }

  /** Train on one mini-batch. */
  trainBatch(X, labels, B, lr) {
    const result = this.gradients(X, labels, B);
    this.applyGradients(lr);
    return result;
  }

  /** Mean loss of a batch, without touching gradients (used by the tests). */
  loss(X, labels, B) {
    const probs = this.forward(X, B)[this.L];
    const nClasses = this.sizes[this.L];
    let loss = 0;
    for (let n = 0; n < B; n++) loss -= Math.log(Math.max(probs[n * nClasses + labels[n]], 1e-12));
    return loss / B;
  }
}
