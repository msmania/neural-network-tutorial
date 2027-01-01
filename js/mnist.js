// mnist.js — reading MNIST training data in the browser.
//
// Supported uploads:
//   * The original IDX files, gzipped or not:
//       train-images-idx3-ubyte(.gz) + train-labels-idx1-ubyte(.gz)
//       t10k-images-idx3-ubyte(.gz)  + t10k-labels-idx1-ubyte(.gz)
//   * CSV files with one image per row: label, then 784 pixel values (0-255).
//     A header row is skipped. A file with "test" in its name is the test set.
//
// A dataset here is { images: Uint8Array(n * 784), labels: Uint8Array(n), n }.
// Pixels stay as bytes (0-255) to keep memory low; they are scaled to 0-1
// one mini-batch at a time.

export const SIDE = 28;
export const PIXELS = SIDE * SIDE;

/** Gunzip if the bytes start with the gzip magic number, else return as is. */
export async function gunzipIfNeeded(bytes) {
  if (bytes.length < 2 || bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes;
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/**
 * Parse an IDX file. Header: 2 zero bytes, a type byte (0x08 = unsigned
 * byte), the number of dimensions, then one big-endian uint32 per dimension.
 */
export function parseIDX(bytes) {
  if (bytes.length < 8 || bytes[0] !== 0 || bytes[1] !== 0) throw new Error('not an IDX file');
  if (bytes[2] !== 0x08) throw new Error('IDX file does not hold unsigned bytes');
  const nDims = bytes[3];
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const dims = [];
  for (let d = 0; d < nDims; d++) dims.push(view.getUint32(4 + 4 * d));
  const data = bytes.subarray(4 + 4 * nDims);
  const expected = dims.reduce((x, y) => x * y, 1);
  if (data.length < expected) throw new Error('IDX file is truncated');
  if (nDims === 1) return { kind: 'labels', n: dims[0], data: data.subarray(0, expected) };
  if (nDims === 3 && dims[1] === SIDE && dims[2] === SIDE) {
    return { kind: 'images', n: dims[0], data: data.subarray(0, expected) };
  }
  throw new Error(`unexpected IDX shape [${dims.join(', ')}], wanted 28x28 images or labels`);
}

/** True if the bytes look like an IDX file. */
export function looksLikeIDX(bytes) {
  return bytes.length >= 4 && bytes[0] === 0 && bytes[1] === 0 && bytes[2] === 0x08;
}

/** Parse CSV bytes: label, pixel0, ..., pixel783 per row. */
export function parseCSV(bytes) {
  const NL = 10, CR = 13, COMMA = 44;
  // Skip a header row: any first line that contains a letter.
  let start = 0;
  let firstEnd = bytes.indexOf(NL);
  if (firstEnd < 0) firstEnd = bytes.length;
  for (let k = 0; k < firstEnd; k++) {
    const c = bytes[k];
    if ((c >= 65 && c <= 90) || (c >= 97 && c <= 122)) { start = firstEnd + 1; break; }
  }
  let rows = 0;
  for (let k = start; k < bytes.length; k++) if (bytes[k] === NL) rows++;
  if (bytes.length > start && bytes[bytes.length - 1] !== NL) rows++;

  const images = new Uint8Array(rows * PIXELS);
  const labels = new Uint8Array(rows);
  let n = 0, col = 0, value = 0, hasDigits = false, inFraction = false;
  const endField = () => {
    if (col === 0) labels[n] = value;
    else if (col <= PIXELS) images[n * PIXELS + col - 1] = value > 255 ? 255 : value;
    col++;
    value = 0;
    hasDigits = false;
    inFraction = false;
  };
  const endRow = () => {
    if (col === 0 && !hasDigits) return; // blank line
    endField();
    if (col !== PIXELS + 1) {
      throw new Error(`CSV row ${n + 1} has ${col} columns, expected 785 (label + 784 pixels)`);
    }
    n++;
    col = 0;
  };
  for (let k = start; k < bytes.length; k++) {
    const c = bytes[k];
    if (c >= 48 && c <= 57) {
      if (!inFraction) value = value * 10 + (c - 48); // "128.0" reads as 128
      hasDigits = true;
    } else if (c === COMMA) endField();
    else if (c === NL) endRow();
    else if (c === 46) inFraction = true;
    // anything else (CR, spaces, quotes) is ignored
  }
  endRow();
  if (n === 0) throw new Error('CSV file has no data rows');
  for (let k = 0; k < n; k++) if (labels[k] > 9) throw new Error(`CSV row ${k + 1}: label ${labels[k]} is not a digit 0-9`);
  return { images: images.subarray(0, n * PIXELS), labels: labels.subarray(0, n), n };
}

/**
 * Turn uploaded files into a training set and an optional test set.
 * @param {{name: string, bytes: Uint8Array}[]} files
 */
export async function datasetsFromFiles(files) {
  const imageParts = [];
  const labelParts = [];
  const sets = [];
  for (const file of files) {
    const bytes = await gunzipIfNeeded(file.bytes);
    if (looksLikeIDX(bytes)) {
      const part = parseIDX(bytes);
      (part.kind === 'images' ? imageParts : labelParts).push({ ...part, name: file.name });
    } else {
      const set = parseCSV(bytes);
      sets.push({ ...set, isTest: /test|t10k/i.test(file.name), name: file.name });
    }
  }
  // Pair IDX image files with the label file of the same length.
  for (const img of imageParts) {
    const at = labelParts.findIndex((lab) => lab.n === img.n);
    if (at < 0) throw new Error(`${img.name} has ${img.n} images but no label file with ${img.n} labels was selected`);
    const lab = labelParts.splice(at, 1)[0];
    sets.push({
      images: img.data, labels: lab.data, n: img.n, name: img.name,
      isTest: /test|t10k/i.test(img.name),
    });
  }
  if (labelParts.length) throw new Error(`${labelParts[0].name} has labels but no matching image file was selected`);
  if (!sets.length) throw new Error('no MNIST data found in the selected files');

  // Training set: the largest set not marked as test. Test set: the other one.
  sets.sort((x, y) => (x.isTest - y.isTest) || (y.n - x.n));
  const train = sets[0];
  const test = sets.length > 1 ? sets[1] : null;
  const strip = (s) => s && { images: s.images, labels: s.labels, n: s.n };
  return { train: strip(train), test: strip(test) };
}

/**
 * Shrink 28x28 images by averaging factor x factor blocks (factor 2 -> 14x14,
 * factor 4 -> 7x7). A smaller input layer makes a network small enough to
 * read every weight.
 */
export function downsample(images, n, factor) {
  if (factor === 1) return images;
  const side = SIDE / factor;
  const out = new Uint8Array(n * side * side);
  const area = factor * factor;
  for (let k = 0; k < n; k++) {
    const src = k * PIXELS;
    const dst = k * side * side;
    for (let r = 0; r < side; r++) {
      for (let c = 0; c < side; c++) {
        let sum = 0;
        for (let dr = 0; dr < factor; dr++) {
          const row = src + (r * factor + dr) * SIDE + c * factor;
          for (let dc = 0; dc < factor; dc++) sum += images[row + dc];
        }
        out[dst + r * side + c] = Math.round(sum / area);
      }
    }
  }
  return out;
}
