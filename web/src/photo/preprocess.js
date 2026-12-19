// Photo preprocessing, the exact twin of ml/photo_features.py:
// squash the whole photo to 224x224 with an area (box) filter, image statistics,
// and the backbone input tensors. Works on raw RGBA pixels, so it runs the same
// in the browser (canvas ImageData) and in Node (parity tests).

export const SIZE = 224;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

/** For each output pixel: first input index and the weights of the inputs it averages. */
export function areaWeights(nIn, nOut) {
  const s = nIn / nOut;
  const rows = [];
  for (let i = 0; i < nOut; i++) {
    const a = i * s, b = (i + 1) * s;
    const j0 = Math.floor(a), j1 = Math.min(Math.ceil(b), nIn);
    const w = [];
    for (let j = j0; j < j1; j++) {
      const ov = Math.min(b, j + 1) - Math.max(a, j);
      w.push(ov > 0 ? ov / s : 0);
    }
    rows.push({ j0, w });
  }
  return rows;
}

/**
 * RGBA (or RGB with channels=3) pixels of a width x height image ->
 * Float64Array(size * size * 3), row-major HWC, values 0..255.
 */
export function squash(pixels, width, height, channels = 4, size = SIZE) {
  const wx = areaWeights(width, size), wy = areaWeights(height, size);
  // Horizontal pass: height x size x 3
  const tmp = new Float64Array(height * size * 3);
  for (let y = 0; y < height; y++) {
    const rowIn = y * width * channels, rowOut = y * size * 3;
    for (let j = 0; j < size; j++) {
      const { j0, w } = wx[j];
      let r = 0, g = 0, b = 0;
      for (let k = 0; k < w.length; k++) {
        const p = rowIn + (j0 + k) * channels, wk = w[k];
        r += pixels[p] * wk; g += pixels[p + 1] * wk; b += pixels[p + 2] * wk;
      }
      const o = rowOut + j * 3;
      tmp[o] = r; tmp[o + 1] = g; tmp[o + 2] = b;
    }
  }
  // Vertical pass: size x size x 3
  const out = new Float64Array(size * size * 3);
  for (let i = 0; i < size; i++) {
    const { j0, w } = wy[i];
    for (let k = 0; k < w.length; k++) {
      const src = (j0 + k) * size * 3, wk = w[k], dst = i * size * 3;
      for (let q = 0; q < size * 3; q++) out[dst + q] += tmp[src + q] * wk;
    }
  }
  return out;
}

const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const variance = (a, m = mean(a)) => a.reduce((s, v) => s + (v - m) ** 2, 0) / a.length;

/** Statistics on the squashed image; origWidth/origHeight are the decoded photo's size. */
export function imageStats(img, origWidth, origHeight, size = SIZE) {
  const n = size * size;
  const Y = new Float64Array(n), rg = new Float64Array(n), yb = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const R = img[3 * i], G = img[3 * i + 1], B = img[3 * i + 2];
    Y[i] = 0.299 * R + 0.587 * G + 0.114 * B;
    rg[i] = R - G;
    yb[i] = 0.5 * (R + G) - B;
  }
  const lap = new Float64Array((size - 2) * (size - 2));
  let t = 0;
  for (let y = 1; y < size - 1; y++) {
    for (let x = 1; x < size - 1; x++) {
      const c = y * size + x;
      lap[t++] = Y[c - size] + Y[c + size] + Y[c - 1] + Y[c + 1] - 4 * Y[c];
    }
  }
  const mY = mean(Y), mRg = mean(rg), mYb = mean(yb);
  const colorful = Math.sqrt(variance(rg, mRg) + variance(yb, mYb)) + 0.3 * Math.sqrt(mRg ** 2 + mYb ** 2);
  return {
    brightness: mY / 255,
    contrast: Math.sqrt(variance(Y, mY)) / 255,
    sharpness: Math.log1p(variance(lap)),
    colorfulness: colorful / 255,
    aspect: origWidth / origHeight,
    megapixels: (origWidth * origHeight) / 1e6,
  };
}

/** Backbone input (batch of 1) as Float32Array plus its shape. */
export function toInput(img, layout, flip = false, size = SIZE) {
  const out = new Float32Array(size * size * 3);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const sx = flip ? size - 1 - x : x;
      const src = (y * size + sx) * 3;
      for (let c = 0; c < 3; c++) {
        const v = img[src + c];
        if (layout === "nchw_imagenet") out[c * size * size + y * size + x] = (v / 255 - MEAN[c]) / STD[c];
        else if (layout === "nhwc_127") out[(y * size + x) * 3 + c] = (v - 127) / 128;
        else throw new Error("unknown layout " + layout);
      }
    }
  }
  const shape = layout === "nchw_imagenet" ? [1, 3, size, size] : [1, size, size, 3];
  return { data: out, shape };
}
