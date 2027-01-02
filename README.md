# neural-network-tutorial

Neural networks written from scratch, each with a web page that shows what
the network is doing. No frameworks and no build step: plain JavaScript
modules, HTML and CSS.

| Path | Visualization |
|---|---|
| [`/mnist/`](mnist/) | A network that learns to read handwritten digits (MNIST), showing every weight and bias while it trains. |

Each visualization is self-contained in its own folder, and the root
`index.html` is a landing page that links to them.

## Run it

Browsers do not load JavaScript modules from `file://`, so serve the folder:

```sh
python3 -m http.server 8000
# then open http://localhost:8000/mnist/
```

It also works as-is on GitHub Pages (Settings → Pages → deploy from the
branch root), where the page is at `/neural-network-tutorial/mnist/`.

## Adding another visualization

1. Create a folder next to `mnist/`, for example `cnn/`, with its own
   `index.html`. Use relative paths inside it (`js/app.js`, not `/js/app.js`)
   so it works under any base URL.
2. Add a link to it in the root `index.html` and a row in the table above.

The rest of this README describes `/mnist/`.

## MNIST: using the page

1. **Training data.** Upload MNIST, or press *Use 2,000 sample digits* to try
   it straight away. Accepted uploads:
   - the original IDX files, gzipped or not. Select the image file and its
     label file together (`train-images-idx3-ubyte.gz` +
     `train-labels-idx1-ubyte.gz`), and the `t10k-…` pair too if you want a
     test set;
   - CSV with one image per row: the label, then 784 pixel values (0–255).
     A header row is fine. A file with `test` in its name becomes the test set.

   Files are read in the browser and are not sent anywhere. Without a test
   set, the last 10% of the training data is held out for validation.
2. **Network.** Choose the hidden layers (`16`, `32,16`, or empty for none),
   the input size, learning rate, batch size and random seed.
3. **Train.** *Start* runs mini-batch gradient descent. *Step 1 batch* applies
   a single update so you can see exactly what one batch changes.

### Reading the graph

- Blue is positive, red is negative. A stronger color and a thicker line mean
  a larger value.
- Each node in the first layer is drawn as a square: its incoming weights, one
  per input pixel. (784 lines per node would be unreadable.) Blue pixels push
  the node on, red pixels push it off.
- The small number under a node is its bias. Circles fill in as a node
  activates for the digit currently shown.
- Tap a node to see its numbers: bias, activation, every incoming and outgoing
  weight, and the last update to each.
- *Last update* switches the colors and numbers from the weights themselves to
  the change made by the most recent batch (`-learning rate × gradient`).
- Layers with more than 16 nodes draw the first 16. All nodes still train.

To see *every* number at once, make the network small: input size 7 × 7 with
hidden layers `4` has 250 parameters.

## What to expect

| Network | Parameters | Test accuracy on full MNIST |
|---|---|---|
| 784 → 16 → 10 | 12,730 | about 94–95% after a few epochs |
| 784 → 128 → 10 | 101,770 | about 97–98%, but slower in the browser |

The 2,000-digit sample overfits quickly (training accuracy reaches 100% while
validation stays near 90%), which is itself worth seeing.

## Code

Paths are inside `mnist/`.

| File | What it does |
|---|---|
| `js/nn.js` | The network: forward pass, backpropagation, SGD. Start here. |
| `js/mnist.js` | Reads IDX and CSV files, shrinks images. |
| `js/app.js` | The page: training loop, graph, charts, drawing pad. |
| `test/nn.test.mjs` | Tests, including a numerical gradient check of backprop. |
| `data/` | 2,000 MNIST training digits as one PNG sheet plus labels. |

Run the tests from the repository root with Node 20 or newer:

```sh
node --test
```

## Data

The sample in `mnist/data/` is the first 2,000 images of the MNIST training set
(Yann LeCun, Corinna Cortes, Christopher J.C. Burges), redistributed under the
Creative Commons Attribution-Share Alike 3.0 license.
