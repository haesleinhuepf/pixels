const clamp = (v, min, max) => Math.min(max, Math.max(min, v));

// Truncated, normalized Gaussian kernel (default radius 3σ).
export function gaussianKernel(sigma, radius = Math.ceil(3 * sigma)) {
  const weights = [];
  for (let k = -radius; k <= radius; k++) weights.push(Math.exp(-k * k / (2 * sigma * sigma)));
  const total = weights.reduce((a, b) => a + b, 0);
  return weights.map(w => w / total);
}

// One 1D pass of a separable filter along x (axis 0) or y (axis 1), clamped at the borders.
// operation: 'min', 'max', or 'weighted' with weights of length 2 * radius + 1.
function pass1D(data, width, height, axis, radius, operation, weights) {
  const out = new Uint8ClampedArray(data);
  const [length, lines, step, lineStep] = axis === 0 ? [width, height, 4, width * 4] : [height, width, width * 4, 4];
  for (let line = 0; line < lines; line++) {
    const base = line * lineStep;
    for (let c = 0; c < 3; c++) for (let i = 0; i < length; i++) {
      let acc = operation === 'min' ? 255 : 0;
      for (let k = -radius; k <= radius; k++) {
        const v = data[base + clamp(i + k, 0, length - 1) * step + c];
        if (operation === 'min') { if (v < acc) acc = v; }
        else if (operation === 'max') { if (v > acc) acc = v; }
        else acc += v * weights[k + radius];
      }
      out[base + i * step + c] = acc;
    }
  }
  return out;
}

const separable = (data, width, height, radius, operation, weights) =>
  pass1D(pass1D(data, width, height, 0, radius, operation, weights), width, height, 1, radius, operation, weights);

// Median over a (2r+1)² window, using a sliding histogram per row and channel.
function median(data, width, height, radius) {
  const out = new Uint8ClampedArray(data), half = ((2 * radius + 1) ** 2 + 1) / 2;
  const histogram = new Uint32Array(256);
  for (let c = 0; c < 3; c++) for (let y = 0; y < height; y++) {
    histogram.fill(0);
    const column = (x, delta) => {
      const px = clamp(x, 0, width - 1);
      for (let dy = -radius; dy <= radius; dy++) histogram[data[(clamp(y + dy, 0, height - 1) * width + px) * 4 + c]] += delta;
    };
    for (let dx = -radius; dx <= radius; dx++) column(dx, 1);
    for (let x = 0; x < width; x++) {
      let v = 0;
      for (let count = histogram[0]; count < half; count += histogram[++v]);
      out[(y * width + x) * 4 + c] = v;
      column(x - radius, -1); column(x + radius + 1, 1);
    }
  }
  return out;
}

// Neighbourhood filter with radius r (window (2r+1)²); for 'gaussian', amount is sigma.
function neighborhood(image, operation, amount) {
  const { width, height, data } = image;
  let out;
  if (amount <= 0) out = new Uint8ClampedArray(data);
  else if (operation === 'median') out = median(data, width, height, amount);
  else if (operation === 'min' || operation === 'max') out = separable(data, width, height, amount, operation);
  else if (operation === 'gaussian') {
    const weights = gaussianKernel(amount);
    out = separable(data, width, height, (weights.length - 1) / 2, 'weighted', weights);
  } else out = separable(data, width, height, amount, 'weighted', new Array(2 * amount + 1).fill(1 / (2 * amount + 1)));
  return new ImageData(out, width, height);
}

function sample(image, x, y, out, index) {
  const { width, height, data } = image;
  x = clamp(x, 0, width - 1); y = clamp(y, 0, height - 1);
  const x0 = Math.floor(x), y0 = Math.floor(y), x1 = Math.min(x0 + 1, width - 1), y1 = Math.min(y0 + 1, height - 1);
  const fx = x - x0, fy = y - y0;
  for (let c = 0; c < 4; c++) {
    const a = data[(y0 * width + x0) * 4 + c] * (1 - fx) + data[(y0 * width + x1) * 4 + c] * fx;
    const b = data[(y1 * width + x0) * 4 + c] * (1 - fx) + data[(y1 * width + x1) * 4 + c] * fx;
    out[index + c] = a * (1 - fy) + b * fy;
  }
}

export const POINTWISE = new Set(['brightness', 'contrast', 'gamma']);

// value: brightness/contrast in -100..100, gamma in percent (100 = neutral).
export function adjustImage(image, effect, value) {
  const lut = new Uint8ClampedArray(256);
  for (let v = 0; v < 256; v++) {
    if (effect === 'brightness') lut[v] = v + value * 1.28;
    else if (effect === 'contrast') lut[v] = (v - 128) * ((value + 100) / 100) ** 2 + 128;
    else lut[v] = 255 * (v / 255) ** (100 / Math.max(1, value));
  }
  const src = image.data, out = new Uint8ClampedArray(src.length);
  for (let i = 0; i < src.length; i += 4) {
    out[i] = lut[src[i]]; out[i + 1] = lut[src[i + 1]]; out[i + 2] = lut[src[i + 2]]; out[i + 3] = src[i + 3];
  }
  return new ImageData(out, image.width, image.height);
}

// amount: radius in pixels (sigma for gaussian) for neighbourhood filters and edge blur
// (Gaussian with σ = radius / 3); 0..1 strength for fisheye.
export function processImage(image, effect, amount) {
  const { width, height, data } = image;
  if (effect === 'fisheye') {
    const out = new ImageData(width, height);
    const cx = (width - 1) / 2, cy = (height - 1) / 2;
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const nx = (x - cx) / (width / 2), ny = (y - cy) / (height / 2);
      const r = Math.min(1, Math.hypot(nx, ny));
      const scale = 1 - amount * .7 * (1 - r) ** 2;
      sample(image, cx + (x - cx) * scale, cy + (y - cy) * scale, out.data, (y * width + x) * 4);
    }
    return out;
  }
  if (effect === 'tophat') {
    const opened = neighborhood(neighborhood(image, 'min', amount), 'max', amount);
    const out = new ImageData(width, height);
    for (let i = 0; i < data.length; i += 4) {
      for (let c = 0; c < 3; c++) out.data[i + c] = Math.max(0, data[i + c] - opened.data[i + c]);
      out.data[i + 3] = data[i + 3];
    }
    return out;
  }
  if (effect !== 'edgeblur') return neighborhood(image, effect, amount);
  if (amount <= 0) return new ImageData(new Uint8ClampedArray(data), width, height);
  const blurred = { data: separable(data, width, height, amount, 'weighted', gaussianKernel(amount / 3, amount)) };
  const out = new ImageData(width, height);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const i = (y * width + x) * 4;
    const radius = Math.hypot((x - width / 2) / (width / 2), (y - height / 2) / (height / 2));
    const mix = clamp((radius - .35) / .55, 0, 1);
    for (let c = 0; c < 3; c++) out.data[i + c] = data[i + c] * (1 - mix) + blurred.data[i + c] * mix;
    out.data[i + 3] = data[i + 3];
  }
  return out;
}

export function warpImage(image, start, end, radius) {
  const out = new ImageData(image.width, image.height);
  const dx = end.x - start.x, dy = end.y - start.y;
  for (let y = 0; y < image.height; y++) for (let x = 0; x < image.width; x++) {
    const distance = Math.hypot(x - end.x, y - end.y);
    const influence = Math.max(0, 1 - distance / radius) ** 2;
    sample(image, x - dx * influence, y - dy * influence, out.data, (y * image.width + x) * 4);
  }
  return out;
}
