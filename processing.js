const clamp = (v, min, max) => Math.min(max, Math.max(min, v));

function neighborhood(image, operation) {
  const { width, height, data } = image;
  const out = new ImageData(width, height);
  const weights = [1, 2, 1, 2, 4, 2, 1, 2, 1];
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const values = [[], [], []];
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const i = (clamp(y + dy, 0, height - 1) * width + clamp(x + dx, 0, width - 1)) * 4;
      for (let c = 0; c < 3; c++) values[c].push(data[i + c]);
    }
    const i = (y * width + x) * 4;
    for (let c = 0; c < 3; c++) {
      const v = values[c];
      if (operation === 'median') out.data[i + c] = v.sort((a, b) => a - b)[4];
      else if (operation === 'min') out.data[i + c] = Math.min(...v);
      else if (operation === 'max') out.data[i + c] = Math.max(...v);
      else out.data[i + c] = v.reduce((sum, n, j) => sum + n * (operation === 'gaussian' ? weights[j] : 1), 0) / (operation === 'gaussian' ? 16 : 9);
    }
    out.data[i + 3] = data[i + 3];
  }
  return out;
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

export function processImage(image, effect, strength) {
  const { width, height, data } = image;
  if (effect === 'fisheye') {
    const out = new ImageData(width, height);
    const cx = (width - 1) / 2, cy = (height - 1) / 2;
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const nx = (x - cx) / (width / 2), ny = (y - cy) / (height / 2);
      const r = Math.min(1, Math.hypot(nx, ny));
      const scale = 1 - strength * .7 * (1 - r) ** 2;
      sample(image, cx + (x - cx) * scale, cy + (y - cy) * scale, out.data, (y * width + x) * 4);
    }
    return out;
  }
  let filtered;
  if (effect === 'tophat') {
    const opened = neighborhood(neighborhood(image, 'min'), 'max');
    filtered = new ImageData(width, height);
    for (let i = 0; i < data.length; i += 4) {
      for (let c = 0; c < 3; c++) filtered.data[i + c] = Math.max(0, data[i + c] - opened.data[i + c]);
      filtered.data[i + 3] = data[i + 3];
    }
  } else filtered = neighborhood(image, effect === 'edgeblur' ? 'gaussian' : effect);
  const out = new ImageData(width, height);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const i = (y * width + x) * 4;
    const radius = Math.hypot((x - width / 2) / (width / 2), (y - height / 2) / (height / 2));
    const mix = strength * (effect === 'edgeblur' ? clamp((radius - .35) / .55, 0, 1) : 1);
    for (let c = 0; c < 3; c++) out.data[i + c] = data[i + c] * (1 - mix) + filtered.data[i + c] * mix;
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
