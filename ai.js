const MODELS = {
  migan: {
    url: 'https://huggingface.co/andraniksargsyan/migan/resolve/406830d0fa60666da0071c342ad2fbc8f30c5c64/migan_pipeline_v2.onnx',
    bytes: 28079181,
    sha256: '6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8a48c40b'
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
const TRANSFORMERS_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.0';
const ORT_SCRIPT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.webgpu.min.js';
const ORT_WASM = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
let samModel, samProcessor, samImage, samEmbeddings, samTypes;
let ortPromise, activeSession, activeSessionId, activeProvider;

async function openModelCache() {
  if (!globalThis.caches) return null;
  try { return await caches.open(MODEL_CACHE); } catch { return null; }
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

async function loadOrt() {
  if (globalThis.ort) return globalThis.ort;
  if (!ortPromise) {
    ortPromise = new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = ORT_SCRIPT;
      script.onload = () => {
        if (!globalThis.ort) return reject(new Error('ONNX Runtime did not initialize.'));
        globalThis.ort.env.wasm.wasmPaths = ORT_WASM;
        globalThis.ort.env.wasm.numThreads = 1;
        resolve(globalThis.ort);
      };
      script.onerror = () => reject(new Error('Could not load the browser AI runtime.'));
      document.head.append(script);
    }).catch(error => { ortPromise = null; throw error; });
  }
  return ortPromise;
}

async function sessionFor(id, onProgress) {
  const ort = await loadOrt();
  if (activeSession && activeSessionId === id) return { ort, session: activeSession };
  if (activeSession) await activeSession.release();
  activeSession = null; activeSessionId = null;
  const bytes = await getModel(id, onProgress);
  try {
    activeSession = await ort.InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
    activeProvider = 'webgpu';
  } catch {
    activeSession = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
    activeProvider = 'wasm';
  }
  activeSessionId = id;
  return { ort, session: activeSession };
}

async function runModel(id, feeds, onProgress) {
  const { ort, session } = await sessionFor(id, onProgress);
  try { return await session.run(feeds); }
  catch (error) {
    if (activeProvider !== 'webgpu') throw error;
    await session.release();
    const bytes = await getModel(id, onProgress);
    activeSession = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
    activeProvider = 'wasm';
    return activeSession.run(feeds);
  }
}

export async function prepareSegmenter(canvas, onProgress = () => {}) {
  onProgress('Loading the browser AI runtime and SlimSAM model (~20 MB)…');
  const transformers = samTypes || await import(TRANSFORMERS_URL);
  samTypes = transformers;
  if (!samModel) {
    try {
      samModel = await transformers.SamModel.from_pretrained('Xenova/slimsam-77-uniform', { dtype: 'fp16', device: 'webgpu' });
    } catch {
      samModel = await transformers.SamModel.from_pretrained('Xenova/slimsam-77-uniform', { dtype: 'fp32', device: 'wasm' });
    }
    samProcessor = await transformers.AutoProcessor.from_pretrained('Xenova/slimsam-77-uniform');
  }
  const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
  if (!blob) throw new Error('Could not prepare image for segmentation.');
  const url = URL.createObjectURL(blob);
  try { samImage = await transformers.RawImage.fromURL(url); }
  finally { URL.revokeObjectURL(url); }
  const processed = await samProcessor(samImage);
  samEmbeddings = await samModel.get_image_embeddings(processed);
  samImage = { processed, width: canvas.width, height: canvas.height };
  onProgress('SAM ready. Add a positive or negative point on the image.');
}

export async function segmentImage(canvas, points) {
  if (!samModel || !samEmbeddings || !samImage || samImage.width !== canvas.width || samImage.height !== canvas.height) {
    throw new Error('Load the SAM model for this image first.');
  }
  if (!points.some(point => point.label === 1)) throw new Error('Add at least one positive point first.');
  const { Tensor, RawImage } = samTypes;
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
  const mask = RawImage.fromTensor(masks[0][0]);
  let best = 0;
  for (let i = 1; i < iou_scores.data.length; i++) if (iou_scores.data[i] > iou_scores.data[best]) best = i;
  const length = mask.width * mask.height, output = new Uint8Array(length);
  for (let i = 0; i < length; i++) output[i] = mask.data[i * iou_scores.data.length + best] ? 1 : 0;
  return { data: output, width: mask.width, height: mask.height, score: iou_scores.data[best] };
}

export function resetSegmenter() {
  samImage = null; samEmbeddings = null;
}

export async function inpaintImage(imageData, mask, onProgress = () => {}) {
  onProgress('Preparing the local inpainting runtime…');
  const { ort, session } = await sessionFor('migan', progress => onProgress(`Downloading MI-GAN inpainting model: ${Math.round(progress * 100)}%`));
  const { width, height, data } = imageData, count = width * height;
  if (!mask || mask.length !== count || !mask.some(value => value)) throw new Error('Segment an object before removing it.');
  const rgb = new Uint8Array(count * 3), modelMask = new Uint8Array(count);
  for (let i = 0; i < count; i++) {
    rgb[i] = data[i * 4]; rgb[count + i] = data[i * 4 + 1]; rgb[2 * count + i] = data[i * 4 + 2];
    modelMask[i] = mask[i] ? 0 : 255;
  }
  onProgress('Inpainting selected area locally…');
  const result = await runModel('migan', {
    image: new ort.Tensor('uint8', rgb, [1, 3, height, width]),
    mask: new ort.Tensor('uint8', modelMask, [1, 1, height, width])
  }, progress => onProgress(`Downloading MI-GAN inpainting model: ${Math.round(progress * 100)}%`));
  const output = result[session.outputNames[0]]?.data;
  if (!output || output.length !== count * 3) throw new Error('Inpainting model returned an unexpected result.');
  const pixels = new Uint8ClampedArray(data);
  for (let i = 0; i < count; i++) if (mask[i]) {
    pixels[i * 4] = output[i]; pixels[i * 4 + 1] = output[count + i]; pixels[i * 4 + 2] = output[2 * count + i];
  }
  return new ImageData(pixels, width, height);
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
