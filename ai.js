const MODELS = {
  lama: {
    url: 'https://huggingface.co/Carve/LaMa-ONNX/resolve/c3c0c9e468934d62e79c329e35d82dd09ff8c444/lama_fp32.onnx',
    bytes: 208044816,
    sha256: '1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6'
  },
  candy: {
    url: 'https://media.githubusercontent.com/media/onnx/models/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/style_transfer/fast_neural_style/model/candy-9.onnx',
    bytes: 6728029
  },
  mosaic: {
    url: 'https://media.githubusercontent.com/media/onnx/models/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/style_transfer/fast_neural_style/model/mosaic-9.onnx',
    bytes: 6728029
  },
  udnie: {
    url: 'https://media.githubusercontent.com/media/onnx/models/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/style_transfer/fast_neural_style/model/udnie-9.onnx',
    bytes: 6728029
  },
  rain: {
    url: 'https://media.githubusercontent.com/media/onnx/models/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/style_transfer/fast_neural_style/model/rain-princess-9.onnx',
    bytes: 6728029
  },
  pointilism: {
    url: 'https://media.githubusercontent.com/media/onnx/models/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/style_transfer/fast_neural_style/model/pointilism-9.onnx',
    bytes: 6728029
  }
};

const MODEL_CACHE = 'warp-models-v1';
const SAM_MODEL_ID = 'onnx-community/sam2.1-hiera-tiny-ONNX';
const ORT_SCRIPT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.webgpu.min.js';
const ORT_WASM = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
const TRANSFORMERS_DIST = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1/dist/';
const RUNTIME_CACHE = 'warp-runtime-v1';
let samModel, samProcessor, samImage, samEmbeddings, samTypes;
let samDevice; // 'webgpu' or 'wasm': where samModel runs
let ortPromise, activeSession, activeSessionId, activeProvider;

let cachePruned = false;
async function openModelCache() {
  if (!globalThis.caches) return null;
  try {
    const cache = await caches.open(MODEL_CACHE);
    if (!cachePruned) {
      cachePruned = true;
      const known = new Set(Object.values(MODELS).map(model => model.url));
      for (const request of await cache.keys()) if (!known.has(request.url)) await cache.delete(request);
    }
    return cache;
  } catch { return null; }
}

async function getModel(id, onProgress = () => {}) {
  const model = MODELS[id];
  if (!model) throw new Error('Unknown AI model.');
  const cache = await openModelCache();
  const cached = await cache?.match(model.url);
  if (cached) {
    const bytes = await cached.arrayBuffer();
    if (await validModel(id, bytes)) return bytes;
    await cache.delete(model.url);
  }
  const response = await fetch(model.url);
  if (!response.ok || !response.body) throw new Error(`Could not download ${id} model (${response.status}).`);
  const contentType = response.headers.get('content-type') || '';
  if (/text\/|html|json|xml/i.test(contentType)) throw new Error('The model download returned a web page instead of model data.');
  const total = Number(response.headers.get('content-length')) || model.bytes;
  const reader = response.body.getReader(), chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); received += value.length;
    onProgress(Math.min(1, received / total));
    if (received > model.bytes * 1.05) {
      await reader.cancel();
      throw new Error('The model download was larger than expected.');
    }
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length; }
  if (!await validModel(id, bytes.buffer)) throw new Error('The model file failed its size or integrity check.');
  if (cache) await cache.put(model.url, new Response(bytes.slice().buffer, { headers: { 'content-type': 'application/octet-stream' } }));
  return bytes.buffer;
}

async function validModel(id, buffer) {
  const model = MODELS[id];
  if (buffer.byteLength !== model.bytes) return false;
  if (!model.sha256) return true;
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', buffer));
  const actual = [...digest].map(value => value.toString(16).padStart(2, '0')).join('');
  return actual === model.sha256;
}

// Runtime files (JavaScript and WebAssembly) are kept in Cache Storage so they
// count towards the storage shown in the info dialog and can be deleted there.
// They are served to the runtimes as blob URLs.
async function cachedRuntimeUrl(url, type) {
  try {
    const cache = globalThis.caches ? await caches.open(RUNTIME_CACHE) : null;
    let response = await cache?.match(url);
    if (!response) {
      response = await fetch(url);
      if (!response.ok) throw new Error(`Could not download ${url} (${response.status}).`);
      if (cache) await cache.put(url, response.clone());
    }
    return URL.createObjectURL(new Blob([await response.arrayBuffer()], { type }));
  } catch (error) {
    console.warn('Runtime file not cached, loading it directly:', error);
    return url;
  }
}
const runtimeWasmPaths = async base => ({
  mjs: await cachedRuntimeUrl(`${base}ort-wasm-simd-threaded.jsep.mjs`, 'text/javascript'),
  wasm: await cachedRuntimeUrl(`${base}ort-wasm-simd-threaded.jsep.wasm`, 'application/wasm')
});

async function loadOrt() {
  if (globalThis.ort) return globalThis.ort;
  if (!ortPromise) {
    ortPromise = new Promise(async (resolve, reject) => {
      const [src, wasmPaths] = await Promise.all([cachedRuntimeUrl(ORT_SCRIPT, 'text/javascript'), runtimeWasmPaths(ORT_WASM)]);
      const script = document.createElement('script');
      script.src = src;
      script.onload = () => {
        if (!globalThis.ort) return reject(new Error('ONNX Runtime did not initialize.'));
        globalThis.ort.env.wasm.wasmPaths = wasmPaths;
        globalThis.ort.env.wasm.numThreads = 1;
        resolve(globalThis.ort);
      };
      script.onerror = () => reject(new Error('Could not load the browser AI runtime.'));
      document.head.append(script);
    }).catch(error => { ortPromise = null; throw error; });
  }
  return ortPromise;
}

// The ONNX runtime to run our own models with. Once SAM is loaded, this is the runtime bundled
// with Transformers.js that SAM runs on, so removal (LaMa) and counting share one runtime, its
// WebAssembly instance and WebGPU device. The standalone runtime is only loaded when a model
// is needed before SAM (style transfer).
async function runtime() {
  const samSession = samModel && Object.values(samModel.sessions ?? {})[0];
  if (samSession?.constructor?.create) {
    const Tensor = new samTypes.Tensor('float32', new Float32Array(1), [1]).ort_tensor.constructor;
    return { InferenceSession: samSession.constructor, Tensor };
  }
  const ort = await loadOrt();
  return { InferenceSession: ort.InferenceSession, Tensor: ort.Tensor };
}

let activeRuntime; // InferenceSession class the active session was created with
async function sessionFor(id, onProgress) {
  const ort = await runtime();
  if (activeSession && activeSessionId === id && activeRuntime === ort.InferenceSession) return { ort, session: activeSession };
  if (activeSession) await activeSession.release();
  activeSession = null; activeSessionId = null; activeRuntime = null;
  const bytes = await getModel(id, onProgress);
  try {
    activeSession = await ort.InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
    activeProvider = 'webgpu';
  } catch {
    activeSession = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
    activeProvider = 'wasm';
  }
  activeSessionId = id; activeRuntime = ort.InferenceSession;
  return { ort, session: activeSession };
}

async function runModel(id, feeds, onProgress) {
  const { ort, session } = await sessionFor(id, onProgress);
  try { return await session.run(feeds); }
  catch (error) {
    if (activeProvider !== 'webgpu') throw error;
    await session.release();
    activeSession = null;
    const bytes = await getModel(id, onProgress);
    activeSession = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
    activeProvider = 'wasm';
    return activeSession.run(feeds);
  }
}

// Image embeddings of the most recently prepared images, so returning to an image
// (re-opening a menu, undo/redo) does not run the SAM encoder again.
const EMBEDDING_CACHE_SIZE = 3;
const embeddingCache = []; // [{ key, image, embeddings }], most recent first

// Make the cached embeddings for `key` current. Returns false if there are none.
export function useSegmenter(key) {
  const index = samModel && key ? embeddingCache.findIndex(entry => entry.key === key) : -1;
  if (index < 0) { samImage = null; samEmbeddings = null; return false; }
  const [entry] = embeddingCache.splice(index, 1);
  embeddingCache.unshift(entry);
  samImage = entry.image; samEmbeddings = entry.embeddings;
  return true;
}

// Whether WebGPU can run the SAM encoder: some (mobile) implementations cannot create
// the 12 MB buffer for its 1×3×1024×1024 float32 input. Probed before any download, so
// such devices fetch only the quantized WebAssembly model.
const SAM_INPUT_BYTES = 3 * 1024 * 1024 * 4;
let samWebGpuPromise;
function samWebGpuUsable() {
  samWebGpuPromise ??= (async () => {
    let device;
    try {
      const adapter = await navigator.gpu?.requestAdapter();
      device = await adapter?.requestDevice();
      if (!device || device.limits.maxBufferSize < SAM_INPUT_BYTES) return false;
      device.pushErrorScope('validation');
      device.pushErrorScope('out-of-memory');
      const buffer = device.createBuffer({
        size: SAM_INPUT_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, mappedAtCreation: true });
      const errors = [await device.popErrorScope(), await device.popErrorScope()];
      buffer.destroy();
      return errors.every(error => !error);
    } catch { return false; }
    finally { device?.destroy(); }
  })();
  return samWebGpuPromise;
}

export async function prepareSegmenter(canvas, onProgress = () => {}, key = null) {
  if (useSegmenter(key) && samImage.width === canvas.width && samImage.height === canvas.height) {
    onProgress('SAM ready. Add a positive or negative point on the image.');
    return;
  }
  onProgress(samModel ? 'Analysing the image with SAM…' : 'Loading the browser AI runtime and SAM 2.1 tiny model (~80 MB)…');
  if (!samTypes) {
    const [moduleUrl, wasmPaths] = await Promise.all([
      cachedRuntimeUrl(`${TRANSFORMERS_DIST}transformers.min.js`, 'text/javascript'), runtimeWasmPaths(TRANSFORMERS_DIST)]);
    const loaded = await import(moduleUrl);
    if (loaded.env?.backends?.onnx?.wasm) loaded.env.backends.onnx.wasm.wasmPaths = wasmPaths;
    samTypes = loaded;
  }
  const transformers = samTypes;
  const loadWasmModel = async () => {
    samModel = await transformers.Sam2Model.from_pretrained(SAM_MODEL_ID, { dtype: 'q8', device: 'wasm' });
    samDevice = 'wasm';
  };
  if (!samModel) {
    if (await samWebGpuUsable()) {
      try {
        samModel = await transformers.Sam2Model.from_pretrained(SAM_MODEL_ID, { dtype: 'fp16', device: 'webgpu' });
        samDevice = 'webgpu';
      } catch {
        await loadWasmModel();
      }
    } else {
      await loadWasmModel();
    }
    samProcessor = await transformers.AutoProcessor.from_pretrained(SAM_MODEL_ID);
  }
  const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
  if (!blob) throw new Error('Could not prepare image for segmentation.');
  const url = URL.createObjectURL(blob);
  try { samImage = await transformers.RawImage.fromURL(url); }
  finally { URL.revokeObjectURL(url); }
  const processed = await samProcessor(samImage);
  try {
    samEmbeddings = await samModel.get_image_embeddings(processed);
  } catch (error) {
    // Some (mobile) WebGPU implementations load the model but cannot allocate the
    // encoder's 12 MB input buffer; run SAM on WebAssembly instead.
    if (samDevice !== 'webgpu') throw error;
    console.warn('SAM on WebGPU failed, falling back to WebAssembly:', error);
    onProgress('WebGPU could not run SAM on this device; loading the quantized WebAssembly version (~60 MB)…');
    try { await samModel.dispose?.(); } catch {}
    embeddingCache.length = 0;
    await loadWasmModel();
    samEmbeddings = await samModel.get_image_embeddings(processed);
  }
  samImage = { processed, width: canvas.width, height: canvas.height };
  if (key) {
    embeddingCache.unshift({ key, image: samImage, embeddings: samEmbeddings });
    embeddingCache.length = Math.min(embeddingCache.length, EMBEDDING_CACHE_SIZE);
  }
  onProgress('SAM ready. Add a positive or negative point on the image.');
}

function assertSegmenter(canvas) {
  if (!samModel || !samEmbeddings || !samImage || samImage.width !== canvas.width || samImage.height !== canvas.height) {
    throw new Error('Load the SAM model for this image first.');
  }
}

// Run the SAM decoder for point prompts (image coordinates). Returns the candidate
// masks at image resolution, stored channel-first: data[k * width * height + i].
async function predictMasks(canvas, points) {
  const { Tensor } = samTypes;
  const resized = samImage.processed.reshaped_input_sizes[0];
  const scaledPoints = points.map(point => [
    point.x * resized[1] / canvas.width,
    point.y * resized[0] / canvas.height
  ]).flat(Infinity);
  const labels = points.map(point => BigInt(point.label));
  const inputPoints = new Tensor('float32', scaledPoints, [1, 1, points.length, 2]);
  const inputLabels = new Tensor('int64', labels, [1, 1, points.length]);
  const { pred_masks, iou_scores } = await samModel({ ...samEmbeddings, input_points: inputPoints, input_labels: inputLabels });
  const masks = await samProcessor.post_process_masks(pred_masks, samImage.processed.original_sizes, samImage.processed.reshaped_input_sizes);
  const tensor = masks[0][0], [count, height, width] = tensor.dims.slice(-3);
  return { data: tensor.data, count, width, height, scores: Array.from(iou_scores.data, Number) };
}

function pickMask(masks, index) {
  const length = masks.width * masks.height, output = new Uint8Array(length), offset = index * length;
  let area = 0;
  for (let i = 0; i < length; i++) if (masks.data[offset + i]) { output[i] = 1; area++; }
  return { data: output, width: masks.width, height: masks.height, score: masks.scores[index], area };
}

export async function segmentImage(canvas, points) {
  assertSegmenter(canvas);
  if (!points.some(point => point.label === 1)) throw new Error('Add at least one positive point first.');
  const masks = await predictMasks(canvas, points);
  let best = 0;
  for (let i = 1; i < masks.scores.length; i++) if (masks.scores[i] > masks.scores[best]) best = i;
  return pickMask(masks, best);
}

// ---------- Counting similar objects ----------

const halfToFloat = h => {
  const exponent = (h >> 10) & 31, fraction = h & 1023, sign = h & 32768 ? -1 : 1;
  if (exponent === 0) return sign * 2 ** -14 * (fraction / 1024);
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  return sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
};

// The lowest-resolution SAM encoder feature map ([1, C, h, w], e.g. 256×64×64) as
// unit-length feature vectors per grid cell, stored cell-major: features[cell * C + c].
async function featureGrid() {
  const tensors = Object.values(samEmbeddings).filter(tensor => tensor?.dims?.length === 4);
  if (!tensors.length) throw new Error('SAM did not provide image features.');
  const tensor = tensors.reduce((a, b) => (b.dims[2] * b.dims[3] < a.dims[2] * a.dims[3] ? b : a));
  const [, channels, height, width] = tensor.dims;
  let raw;
  try { raw = tensor.data; } catch { raw = await tensor.ort_tensor.getData(); }
  const fp16 = tensor.type === 'float16' && raw instanceof Uint16Array, cells = width * height;
  const features = new Float32Array(cells * channels);
  for (let c = 0; c < channels; c++) for (let i = 0; i < cells; i++) {
    const value = raw[c * cells + i];
    features[i * channels + c] = fp16 ? halfToFloat(value) : value;
  }
  for (let i = 0; i < cells; i++) {
    let norm = 0;
    for (let c = 0; c < channels; c++) norm += features[i * channels + c] ** 2;
    norm = Math.sqrt(norm) || 1;
    for (let c = 0; c < channels; c++) features[i * channels + c] /= norm;
  }
  // Grid cell size in image pixels (the encoder input is the resized image, possibly padded).
  const resized = samImage.processed.reshaped_input_sizes[0];
  const inputDims = samImage.processed.pixel_values.dims;
  const cellX = inputDims[3] / width * samImage.width / resized[1];
  const cellY = inputDims[2] / height * samImage.height / resized[0];
  return { features, channels, width, height, cellX, cellY };
}

// Normalized mean feature of the grid cells a mask covers (centre sampled).
function maskFeature(grid, mask, imageWidth, imageHeight) {
  const { features, channels, width, height, cellX, cellY } = grid, sum = new Float32Array(channels);
  let used = 0;
  for (let gy = 0; gy < height; gy++) for (let gx = 0; gx < width; gx++) {
    const x = Math.floor((gx + .5) * cellX), y = Math.floor((gy + .5) * cellY);
    if (x >= imageWidth || y >= imageHeight || !mask[y * imageWidth + x]) continue;
    const offset = (gy * width + gx) * channels;
    for (let c = 0; c < channels; c++) sum[c] += features[offset + c];
    used++;
  }
  if (!used) return null;
  let norm = 0;
  for (let c = 0; c < channels; c++) norm += sum[c] ** 2;
  norm = Math.sqrt(norm) || 1;
  for (let c = 0; c < channels; c++) sum[c] /= norm;
  return sum;
}

const dot = (a, features, offset) => {
  let total = 0;
  for (let c = 0; c < a.length; c++) total += a[c] * features[offset + c];
  return total;
};

/**
 * Find objects that look like the example object `reference` (a mask from segmentImage).
 * The example's SAM feature vector is compared to every location of the image; each
 * sufficiently similar, not yet covered location is segmented with SAM and kept when its
 * size and appearance match the example. `similarity` (0–1) sets how strict the match is.
 * Returns a label image (0 = background, 1…count) and the objects' centres.
 */
export async function countSimilarObjects(canvas, reference, similarity = .8, onProgress = () => {}, cancelled = () => false, onResult = () => {}) {
  assertSegmenter(canvas);
  const { width: imageWidth, height: imageHeight } = canvas, length = imageWidth * imageHeight;
  if (!reference || reference.data.length !== length) throw new Error('Select an example object first.');
  const referenceArea = reference.data.reduce((sum, value) => sum + value, 0);
  if (!referenceArea) throw new Error('Select an example object first.');

  const grid = await featureGrid(), { features, channels, width, height, cellX, cellY } = grid;
  const prototype = maskFeature(grid, reference.data, imageWidth, imageHeight)
    || (() => { // object smaller than a grid cell: use the cell under its centre
      let sx = 0, sy = 0;
      for (let i = 0; i < length; i++) if (reference.data[i]) { sx += i % imageWidth; sy += Math.floor(i / imageWidth); }
      const gx = Math.min(width - 1, Math.floor(sx / referenceArea / cellX));
      const gy = Math.min(height - 1, Math.floor(sy / referenceArea / cellY));
      return features.slice((gy * width + gx) * channels, (gy * width + gx + 1) * channels);
    })();

  const cells = width * height, scores = new Float32Array(cells);
  for (let i = 0; i < cells; i++) scores[i] = dot(prototype, features, i * channels);
  // Scale the threshold by how similar the example's own cells are to its mean feature,
  // so the same setting behaves alike for uniform and for textured objects.
  let own = 0, ownCells = 0;
  for (let gy = 0; gy < height; gy++) for (let gx = 0; gx < width; gx++) {
    const x = Math.floor((gx + .5) * cellX), y = Math.floor((gy + .5) * cellY);
    if (x < imageWidth && y < imageHeight && reference.data[y * imageWidth + x]) { own += scores[gy * width + gx]; ownCells++; }
  }
  const threshold = similarity * (ownCells ? own / ownCells : 1);

  // Candidate locations: local maxima of the similarity map above the threshold.
  const candidates = [];
  for (let gy = 0; gy < height; gy++) for (let gx = 0; gx < width; gx++) {
    const score = scores[gy * width + gx];
    if (score < threshold) continue;
    let peak = true;
    for (let dy = -1; dy <= 1 && peak; dy++) for (let dx = -1; dx <= 1; dx++) {
      const x = gx + dx, y = gy + dy;
      if ((dx || dy) && x >= 0 && y >= 0 && x < width && y < height && scores[y * width + x] > score) { peak = false; break; }
    }
    if (peak) candidates.push({ x: Math.min(imageWidth - 1, (gx + .5) * cellX), y: Math.min(imageHeight - 1, (gy + .5) * cellY), score });
  }
  candidates.sort((a, b) => b.score - a.score);
  const MAX_CANDIDATES = 300;
  candidates.length = Math.min(candidates.length, MAX_CANDIDATES);

  const labels = new Uint16Array(length), objects = [];
  const accept = mask => {
    const label = objects.length + 1;
    let sx = 0, sy = 0, area = 0;
    for (let i = 0; i < length; i++) if (mask[i] && !labels[i]) {
      labels[i] = label; sx += i % imageWidth; sy += Math.floor(i / imageWidth); area++;
    }
    objects.push({ x: sx / area, y: sy / area, area });
  };
  accept(reference.data);
  const result = () => ({ labels, width: imageWidth, height: imageHeight, objects, count: objects.length });
  if (cancelled()) return null;
  await onResult(result());

  const logRatio = area => Math.abs(Math.log(area / referenceArea));
  for (let n = 0; n < candidates.length; n++) {
    if (cancelled()) return null;
    const candidate = candidates[n];
    if (labels[Math.floor(candidate.y) * imageWidth + Math.floor(candidate.x)]) continue;
    onProgress(`Looking for similar objects: ${n + 1} of ${candidates.length} locations, ${objects.length} found…`);
    const masks = await predictMasks(canvas, [{ ...candidate, label: 1 }]);
    if (cancelled()) return null;
    // Of SAM's mask proposals, prefer the one closest in size to the example.
    let best = null;
    for (let k = 0; k < masks.count; k++) {
      if (masks.scores[k] < .5) continue;
      const mask = pickMask(masks, k);
      if (!mask.area || logRatio(mask.area) > Math.log(3)) continue;
      if (!best || logRatio(mask.area) < logRatio(best.area)) best = mask;
    }
    if (!best) continue;
    let overlap = 0;
    for (let i = 0; i < length; i++) if (best.data[i] && labels[i]) overlap++;
    if (overlap > best.area * .3) continue;
    const feature = maskFeature(grid, best.data, imageWidth, imageHeight);
    if (feature && dot(prototype, feature, 0) < threshold) continue;
    accept(best.data);
    await onResult(result());
  }
  return cancelled() ? null : result();
}

export function resetSegmenter() {
  samImage = null; samEmbeddings = null; embeddingCache.length = 0;
}

const LAMA_SIZE = 512;

// Grow a binary mask by `radius` pixels (separable square max filter) so object edges are fully covered.
function dilateMask(mask, width, height, radius) {
  const rows = new Uint8Array(mask.length), out = new Uint8Array(mask.length);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0, run = -Infinity; x < width; x++) if (mask[row + x]) run = x;
      else if (x - run <= radius) rows[row + x] = 1;
    for (let x = width - 1, run = Infinity; x >= 0; x--) if (mask[row + x]) { run = x; rows[row + x] = 1; }
      else if (run - x <= radius) rows[row + x] = 1;
  }
  for (let x = 0; x < width; x++) {
    for (let y = 0, run = -Infinity; y < height; y++) if (rows[y * width + x]) run = y;
      else if (y - run <= radius) out[y * width + x] = 1;
    for (let y = height - 1, run = Infinity; y >= 0; y--) if (rows[y * width + x]) { run = y; out[y * width + x] = 1; }
      else if (run - y <= radius) out[y * width + x] = 1;
  }
  return out;
}

// Square-ish region around the mask with surrounding context, clamped to the image.
function inpaintRegion(mask, width, height) {
  let x0 = width, y0 = height, x1 = -1, y1 = -1;
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) if (mask[y * width + x]) {
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  const side = Math.max(LAMA_SIZE, Math.round(Math.max(x1 - x0 + 1, y1 - y0 + 1) * 2));
  const w = Math.min(width, side), h = Math.min(height, side);
  const clampStart = (center, size, limit) => Math.min(Math.max(0, Math.round(center - size / 2)), limit - size);
  return { x: clampStart((x0 + x1 + 1) / 2, w, width), y: clampStart((y0 + y1 + 1) / 2, h, height), w, h };
}

// Removes the masked object on a half-resolution copy (every 2nd pixel in x and y), then re-assembles the
// full-resolution picture: pixels to be removed come from the upscaled result, all others from the original.
export async function inpaintImage(imageData, mask, onProgress = () => {}) {
  const { width, height, data } = imageData, count = width * height;
  if (!mask || mask.length !== count || !mask.some(value => value)) throw new Error('Segment an object before removing it.');
  const lowWidth = Math.ceil(width / 2), lowHeight = Math.ceil(height / 2);
  const lowImage = new ImageData(lowWidth, lowHeight), lowMask = new Uint8Array(lowWidth * lowHeight);
  for (let y = 0; y < lowHeight; y++) for (let x = 0; x < lowWidth; x++) {
    const j = y * lowWidth + x, i = (2 * y * width + 2 * x) * 4;
    lowImage.data[j * 4] = data[i]; lowImage.data[j * 4 + 1] = data[i + 1];
    lowImage.data[j * 4 + 2] = data[i + 2]; lowImage.data[j * 4 + 3] = 255;
    // A low-res pixel is masked if any full-res pixel of its 2×2 block is, so thin object parts are not lost.
    for (let dy = 0; dy < 2 && !lowMask[j]; dy++) for (let dx = 0; dx < 2; dx++) {
      const fx = 2 * x + dx, fy = 2 * y + dy;
      if (fx < width && fy < height && mask[fy * width + fx]) { lowMask[j] = 1; break; }
    }
  }
  const { image: lowResult, hole: lowHole } = await inpaintFullResolution(lowImage, lowMask, onProgress);

  // Upscale the low-res result smoothly to full size.
  const lowCanvas = document.createElement('canvas');
  lowCanvas.width = lowWidth; lowCanvas.height = lowHeight;
  lowCanvas.getContext('2d').putImageData(lowResult, 0, 0);
  const upCanvas = document.createElement('canvas');
  upCanvas.width = lowWidth * 2; upCanvas.height = lowHeight * 2;
  const upContext = upCanvas.getContext('2d', { willReadFrequently: true });
  upContext.imageSmoothingQuality = 'high';
  upContext.drawImage(lowCanvas, 0, 0, upCanvas.width, upCanvas.height);
  const up = upContext.getImageData(0, 0, width, height).data;

  const pixels = new Uint8ClampedArray(data);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    if (!lowHole[(y >> 1) * lowWidth + (x >> 1)]) continue;
    const i = (y * width + x) * 4;
    pixels[i] = up[i]; pixels[i + 1] = up[i + 1]; pixels[i + 2] = up[i + 2];
  }
  return new ImageData(pixels, width, height);
}

// Inpaints at the given resolution; returns the result and the (dilated) hole that was replaced.
async function inpaintFullResolution(imageData, mask, onProgress) {
  const { width, height, data } = imageData, count = width * height;
  onProgress('Preparing the local inpainting runtime…');
  const download = progress => onProgress(`Downloading LaMa inpainting model: ${Math.round(progress * 100)}%`);
  const { ort, session } = await sessionFor('lama', download);

  // Work on a crop around the object so detail is preserved in large images, then resample it to the model's 512×512 input.
  const region0 = inpaintRegion(mask, width, height);
  const radius = Math.max(3, Math.round(Math.max(region0.w, region0.h) / LAMA_SIZE * 6));
  const hole = dilateMask(mask, width, height, radius);
  const region = inpaintRegion(hole, width, height);
  const source = document.createElement('canvas');
  source.width = width; source.height = height;
  source.getContext('2d').putImageData(imageData, 0, 0);
  const holeImage = new ImageData(width, height);
  for (let i = 0; i < count; i++) if (hole[i]) holeImage.data.fill(255, i * 4, i * 4 + 4);
  const holeCanvas = document.createElement('canvas');
  holeCanvas.width = width; holeCanvas.height = height;
  holeCanvas.getContext('2d').putImageData(holeImage, 0, 0);

  const model = document.createElement('canvas');
  model.width = model.height = LAMA_SIZE;
  const context = model.getContext('2d', { willReadFrequently: true });
  context.imageSmoothingQuality = 'high';
  context.drawImage(source, region.x, region.y, region.w, region.h, 0, 0, LAMA_SIZE, LAMA_SIZE);
  const crop = context.getImageData(0, 0, LAMA_SIZE, LAMA_SIZE).data;
  context.clearRect(0, 0, LAMA_SIZE, LAMA_SIZE);
  context.drawImage(holeCanvas, region.x, region.y, region.w, region.h, 0, 0, LAMA_SIZE, LAMA_SIZE);
  const cropHole = context.getImageData(0, 0, LAMA_SIZE, LAMA_SIZE).data;

  const size = LAMA_SIZE * LAMA_SIZE, image = new Float32Array(size * 3), modelMask = new Float32Array(size);
  for (let i = 0; i < size; i++) {
    image[i] = crop[i * 4] / 255; image[size + i] = crop[i * 4 + 1] / 255; image[2 * size + i] = crop[i * 4 + 2] / 255;
    modelMask[i] = cropHole[i * 4 + 3] > 0 ? 1 : 0;
  }
  onProgress('Inpainting selected area locally with LaMa…');
  const result = await runModel('lama', {
    image: new ort.Tensor('float32', image, [1, 3, LAMA_SIZE, LAMA_SIZE]),
    mask: new ort.Tensor('float32', modelMask, [1, 1, LAMA_SIZE, LAMA_SIZE])
  }, download);
  const output = result[session.outputNames[0]]?.data;
  if (!output || output.length !== size * 3) throw new Error('Inpainting model returned an unexpected result.');

  const filled = context.createImageData(LAMA_SIZE, LAMA_SIZE);
  for (let i = 0; i < size; i++) {
    filled.data[i * 4] = output[i]; filled.data[i * 4 + 1] = output[size + i];
    filled.data[i * 4 + 2] = output[2 * size + i]; filled.data[i * 4 + 3] = 255;
  }
  context.putImageData(filled, 0, 0);
  const back = document.createElement('canvas');
  back.width = region.w; back.height = region.h;
  const backContext = back.getContext('2d', { willReadFrequently: true });
  backContext.imageSmoothingQuality = 'high';
  backContext.drawImage(model, 0, 0, LAMA_SIZE, LAMA_SIZE, 0, 0, region.w, region.h);
  const patch = backContext.getImageData(0, 0, region.w, region.h).data;

  const pixels = new Uint8ClampedArray(data);
  for (let y = 0; y < region.h; y++) for (let x = 0; x < region.w; x++) {
    const i = (region.y + y) * width + region.x + x;
    if (!hole[i]) continue;
    const p = (y * region.w + x) * 4;
    pixels[i * 4] = patch[p]; pixels[i * 4 + 1] = patch[p + 1]; pixels[i * 4 + 2] = patch[p + 2];
  }
  return { image: new ImageData(pixels, width, height), hole };
}

export async function stylizeImage(canvas, style, onProgress = () => {}) {
  onProgress('Preparing the local style-transfer runtime…');
  const { width: originalWidth, height: originalHeight } = canvas;
  const width = 224, height = 224;
  const scale = Math.min(width / originalWidth, height / originalHeight);
  const contentWidth = Math.max(1, Math.round(originalWidth * scale));
  const contentHeight = Math.max(1, Math.round(originalHeight * scale));
  const offsetX = Math.floor((width - contentWidth) / 2), offsetY = Math.floor((height - contentHeight) / 2);
  const inputCanvas = document.createElement('canvas');
  inputCanvas.width = width; inputCanvas.height = height;
  const inputContext = inputCanvas.getContext('2d', { willReadFrequently: true });
  inputContext.drawImage(canvas, offsetX, offsetY, contentWidth, contentHeight);
  const pixels = inputContext.getImageData(0, 0, width, height).data;
  const count = width * height, planar = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    planar[i] = pixels[i * 4]; planar[count + i] = pixels[i * 4 + 1]; planar[2 * count + i] = pixels[i * 4 + 2];
  }
  const { ort, session } = await sessionFor(style, progress => onProgress(`Downloading style model: ${Math.round(progress * 100)}%`));
  onProgress('Applying neural style locally…');
  const result = await runModel(style, { [session.inputNames[0]]: new ort.Tensor('float32', planar, [1, 3, height, width]) },
    progress => onProgress(`Downloading style model: ${Math.round(progress * 100)}%`));
  const output = result[session.outputNames[0]]?.data;
  if (!output || output.length !== count * 3) throw new Error('Style model returned an unexpected result.');
  const styled = inputContext.createImageData(width, height);
  for (let i = 0; i < count; i++) {
    styled.data[i * 4] = output[i]; styled.data[i * 4 + 1] = output[count + i];
    styled.data[i * 4 + 2] = output[2 * count + i]; styled.data[i * 4 + 3] = 255;
  }
  inputContext.putImageData(styled, 0, 0);
  const resultCanvas = document.createElement('canvas');
  resultCanvas.width = originalWidth; resultCanvas.height = originalHeight;
  const resultContext = resultCanvas.getContext('2d', { willReadFrequently: true });
  resultContext.drawImage(inputCanvas, offsetX, offsetY, contentWidth, contentHeight, 0, 0, originalWidth, originalHeight);
  return resultContext.getImageData(0, 0, originalWidth, originalHeight);
}

export const modelSize = id => Math.ceil(MODELS[id].bytes / 1048576);

// Bytes held in this site's Cache Storage: our own model cache, the ONNX
// runtime files and the cache Transformers.js uses for the SAM model.
export async function modelCacheBytes() {
  if (!globalThis.caches) return 0;
  let total = 0;
  for (const name of await caches.keys()) {
    const cache = await caches.open(name);
    for (const request of await cache.keys()) {
      const response = await cache.match(request);
      const length = Number(response?.headers.get('content-length'));
      total += length || (response ? (await response.blob()).size : 0);
    }
  }
  return total;
}

export async function clearModelCache() {
  if (!globalThis.caches) return;
  for (const name of await caches.keys()) await caches.delete(name);
}
