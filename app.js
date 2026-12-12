import { processImageGPU, warpImageGPU } from './gpu.js';
import { clearModelCache, countSimilarObjects, inpaintImage, modelCacheBytes, prepareSegmenter, resetSegmenter, segmentImage, stylizeImage, useSegmenter } from './ai.js';

const $ = id => document.getElementById(id);
const canvas = $('canvas'), ctx = canvas.getContext('2d', { willReadFrequently: true });
const maskCanvas = $('mask-overlay'), maskCtx = maskCanvas.getContext('2d');
const MAX_SIDE = 1600, MAX_HISTORY = 20;

const FILTERS = {
  brightness: { label: 'Brightness', min: -100, max: 100, value: 0 },
  contrast: { label: 'Contrast', min: -100, max: 100, value: 0 },
  gamma: { label: 'Gamma', min: 20, max: 300, value: 100, format: v => (v / 100).toFixed(2) },
  mean: { label: 'Radius', min: 0, max: 25, value: 2, format: v => `${v} px` },
  median: { label: 'Radius', min: 0, max: 5, value: 2, format: v => `${v} px` },
  gaussian: { label: 'Sigma', min: 0, max: 15, step: 0.5, value: 2, format: v => `${v.toFixed(1)} px` },
  min: { label: 'Radius', min: 0, max: 25, value: 2, format: v => `${v} px` },
  max: { label: 'Radius', min: 0, max: 25, value: 2, format: v => `${v} px` },
  tophat: { label: 'Radius', min: 1, max: 25, value: 5, format: v => `${v} px` },
  edgeblur: { label: 'Radius', min: 0, max: 25, value: 6, format: v => `${v} px` }
};
// Fisheye: slider in percent, passed on as 0..1.
const STRENGTH = { label: 'Strength', min: 0, max: 100, value: 50, scale: 0.01 };

let hasImage = false, history = [], historyIndex = -1, original = null;
let openMenu = null, stream = null, facingMode = 'environment', orientation = null, scene = null;
let selectedEffect = null, previewJob = null, previewDirty = false, previewToken = 0, previewShown = false;
let warpMode = false, dragStart = null, warpQueue = Promise.resolve();
let aiMode = null, aiPoints = [], selectedMask = null, segmentRequest = 0;
let samReady = false, samLoading = false, counting = false, countResult = null, countRequest = 0;
let countEditMode = null;
let countBase = null, countState = null; // image before counting, and the annotated history state
let removing = false;
// A result of Remove or Count that is shown but not yet in the undo history (until Apply):
// { kind: 'remove' | 'count', image, base } – base is the clean image a count was drawn on.
let pending = null, pendingRequest = 0;
let cropMode = false, cropImage = null, cropRect = null, cropDrag = null; // rotated/flipped preview and selection
const SAM_MENUS = new Set(['remove-menu', 'count-menu']);

let statusTimer;
function status(message) {
  const element = $('status');
  element.textContent = message;
  element.classList.remove('faded');
  clearTimeout(statusTimer);
  // Progress messages (ending in an ellipsis) stay until replaced; others fade out.
  if (!message.endsWith('…')) statusTimer = setTimeout(() => element.classList.add('faded'), 9000);
}

// ---------- Image state & history ----------

const snapshot = () => ctx.getImageData(0, 0, canvas.width, canvas.height);
const currentState = () => history[historyIndex];

function draw(image) {
  if (canvas.width !== image.width || canvas.height !== image.height) {
    canvas.width = image.width; canvas.height = image.height;
  }
  ctx.putImageData(image, 0, 0);
}

// The image SAM embeddings belong to: a count annotation shares those of the image under it.
function segmentKey() {
  if (pending) return pending.kind === 'remove' ? pending.image : pending.base;
  const state = currentState();
  return countState && state === countState ? countBase : state;
}

// Forget the pending result without redrawing; running removals check pendingRequest.
function dropPending() {
  const had = pending;
  pending = null; pendingRequest++;
  return had;
}

// Throw the pending result away and show the current history state again.
function discardPending() {
  const had = dropPending();
  if (!had) return false;
  if (had.kind === 'count' && counting) clearSelection();
  if (hasImage) draw(currentState());
  if (had.kind === 'remove') imageChanged();
  else { countResult = null; updateSamButtons(); }
  updateHistoryButtons();
  return true;
}

function imageChanged() {
  clearSelection();
  samReady = useSegmenter(segmentKey());
  updateSamButtons();
}

function updateHistoryButtons() {
  $('undo').disabled = historyIndex <= 0 && !pending;
  $('redo').disabled = historyIndex >= history.length - 1;
  $('reset').disabled = !hasImage || (currentState() === original && !pending);
  updateApplyButtons();
}

function updateApplyButtons() {
  $('remove-apply').disabled = pending?.kind !== 'remove' || removing;
  $('count-apply').disabled = pending?.kind !== 'count' || counting;
}

// keepSegmenter: the change only annotates the image (count outlines), so the SAM
// embeddings of the image underneath stay valid.
function pushState(image, keepSegmenter = false) {
  dropPending();
  history = history.slice(0, historyIndex + 1);
  history.push(image);
  if (history.length > MAX_HISTORY) history.shift();
  historyIndex = history.length - 1;
  draw(image);
  if (!keepSegmenter) imageChanged();
  updateHistoryButtons();
}

function goTo(index) {
  if (index < 0 || index >= history.length) return false;
  dropPending();
  closeFilter();
  historyIndex = index;
  draw(currentState());
  imageChanged();
  updateHistoryButtons();
  if (cropMode) startCrop();
  return true;
}

function setImage(source, width, height) {
  const scale = Math.min(1, MAX_SIDE / Math.max(width, height));
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
  hasImage = true;
  original = snapshot();
  history = [original]; historyIndex = 0;
  countBase = countState = null;
  dropPending();
  resetSegmenter();
  imageChanged();
  $('empty').hidden = true;
  canvas.style.display = 'block';
  document.querySelectorAll('[data-needs-image]').forEach(button => { button.disabled = false; });
  updateHistoryButtons();
}

function stateBlob() {
  const image = currentState(), out = document.createElement('canvas');
  out.width = image.width; out.height = image.height;
  out.getContext('2d').putImageData(image, 0, 0);
  return new Promise(resolve => out.toBlob(resolve, 'image/png'));
}

// Undo first throws away a result that was not applied yet.
$('undo').onclick = () => {
  if (discardPending()) status('Result discarded.');
  else if (goTo(historyIndex - 1)) status('Undone.');
};
$('redo').onclick = () => { if (goTo(historyIndex + 1)) status('Redone.'); };
$('reset').onclick = () => {
  if (!hasImage) return;
  if (currentState() === original) { if (discardPending()) status('Result discarded.'); return; }
  closeFilter();
  pushState(original);
  if (cropMode) startCrop();
  status('Reset to the original image. Use undo to go back.');
};
window.addEventListener('keydown', event => {
  if (!(event.ctrlKey || event.metaKey) || $('info').open) return;
  const key = event.key.toLowerCase();
  if (key === 'z' && !event.shiftKey) { event.preventDefault(); $('undo').click(); }
  else if (key === 'y' || (key === 'z' && event.shiftKey)) { event.preventDefault(); $('redo').click(); }
});

// ---------- Menus ----------

function leaveTools() {
  discardPending();
  closeFilter();
  warpMode = false; dragStart = null; canvas.style.cursor = '';
  setAiMode(null); clearSelection();
  endCrop();
  stopCamera();
}

function setMenu(id) {
  openMenu = id;
  document.querySelectorAll('.menu').forEach(menu => { menu.hidden = menu.id !== id; });
  document.querySelectorAll('.toolbar button').forEach(button => {
    button.classList.toggle('active', (!!id && button.dataset.menu === id) || (button.id === 'tool-warp' && warpMode));
  });
}

document.querySelectorAll('[data-needs-image]').forEach(button => { button.disabled = true; });
document.querySelectorAll('[data-menu]').forEach(button => button.addEventListener('click', () => {
  const id = button.dataset.menu, wasOpen = openMenu === id;
  leaveTools();
  setMenu(wasOpen ? null : id);
  if (!wasOpen && id === 'camera-menu') startCamera();
  if (!wasOpen && id === 'crop-menu' && hasImage) {
    startCrop();
    status('Drag on the image to choose the area to keep, then Apply.');
  }
  if (!wasOpen && SAM_MENUS.has(id) && samReady) {
    setAiMode(1);
    status(id === 'count-menu' ? 'Tap one example object to count.' : 'Tap the object you want to remove.');
  }
  if (!wasOpen && SAM_MENUS.has(id) && hasImage && !samReady) loadSam();
}));

$('tool-warp').onclick = () => {
  const wasActive = warpMode;
  leaveTools();
  if (!wasActive && hasImage) {
    warpMode = true; canvas.style.cursor = 'crosshair';
    status('Drag on the image to warp it. Tap Warp again to finish.');
  }
  setMenu(null);
};

$('download').onclick = async () => {
  if (!hasImage) return;
  const blob = await stateBlob();
  if (!blob) return status('Could not encode the image.');
  const url = URL.createObjectURL(blob), link = document.createElement('a');
  link.href = url; link.download = 'pixels-image.png'; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  status('PNG downloaded.');
};

$('tool-info').onclick = () => { $('info').showModal(); updateStorageInfo(); };

// GUI size: scales fonts, paddings and sliders via the --s CSS variable; remembered in localStorage.
function setGuiScale(percent, save = true) {
  $('gui-scale').value = percent;
  $('gui-scale-value').textContent = `${percent}%`;
  document.documentElement.style.setProperty('--s', percent / 100);
  if (save) try { localStorage.setItem('guiScale', percent / 100); } catch {}
}
setGuiScale(Math.round(100 * (parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--s')) || 1)), false);
// Apply on release so the slider doesn't jump away from the finger while dragging; show the value live.
$('gui-scale').oninput = e => { $('gui-scale-value').textContent = `${e.target.value}%`; };
$('gui-scale').onchange = e => setGuiScale(+e.target.value);
$('gui-scale-reset').onclick = () => setGuiScale(100);

const formatMB = bytes => `${(bytes / 1048576).toFixed(1)} MB`;
async function updateStorageInfo() {
  $('storage-models').textContent = $('storage-pictures').textContent = '…';
  try { $('storage-models').textContent = formatMB(await modelCacheBytes()); }
  catch { $('storage-models').textContent = 'unknown'; }
  try {
    const images = await galleryRequest('readonly', store => store.getAll());
    $('storage-pictures').textContent = formatMB(images.reduce((sum, image) => sum + (image.blob?.size || 0), 0));
  } catch { $('storage-pictures').textContent = 'unknown'; }
}
$('delete-models').onclick = async () => {
  if (!confirm('Delete all downloaded AI models? They will be downloaded again when needed.')) return;
  try { await clearModelCache(); status('Cached AI models deleted.'); }
  catch { status('Could not delete cached models.'); }
  updateStorageInfo();
};
$('delete-pictures').onclick = async () => {
  if (!confirm('Delete all pictures in your gallery? This cannot be undone.')) return;
  try {
    await galleryRequest('readwrite', store => store.clear());
    $('gallery-items').replaceChildren(); $('gallery-list').hidden = true;
    status('Gallery pictures deleted.');
  } catch { status('Could not delete gallery pictures.'); }
  updateStorageInfo();
};

// ---------- Opening images ----------

async function loadFile(file) {
  if (!file || !file.type.startsWith('image/')) return status('Please choose an image file.');
  try {
    const bitmap = await createImageBitmap(file);
    leaveTools(); setMenu(null);
    setImage(bitmap, bitmap.width, bitmap.height);
    bitmap.close();
    status('Image loaded. Choose a tool to start editing.');
  } catch { status('Could not open this image. Try another image file.'); }
}

$('upload').onclick = $('camera-upload').onclick = () => $('file').click();
$('file').onchange = event => { loadFile(event.target.files[0]); event.target.value = ''; };
$('empty-camera').onclick = () => $('tool-camera').click();
window.addEventListener('dragover', event => { event.preventDefault(); document.body.classList.add('dragging'); });
window.addEventListener('dragleave', event => { if (!event.relatedTarget) document.body.classList.remove('dragging'); });
window.addEventListener('drop', event => {
  event.preventDefault(); document.body.classList.remove('dragging');
  const file = event.dataTransfer?.files?.[0];
  if (file) loadFile(file);
});

// ---------- Camera ----------

async function openStream(deviceId) {
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
  const video = deviceId ? { deviceId: { exact: deviceId } } : { facingMode: { ideal: facingMode } };
  stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
  $('video').srcObject = stream;
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    setMenu(null);
    return status('Camera access requires HTTPS or localhost and a supported browser.');
  }
  try {
    await openStream();
    if (openMenu !== 'camera-menu') return stopCamera(); // closed while waiting for permission
    $('video').hidden = false; $('empty').hidden = true;
    canvas.style.display = 'none'; maskCanvas.style.display = 'none';
    status('Camera ready. Take a photo, switch camera or add a scene.');
  } catch { stopCamera(); setMenu(null); status('Camera unavailable or permission denied.'); }
}

function stopCamera() {
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null; scene = null;
  $('video').srcObject = null; $('video').hidden = true;
  $('scene-start').hidden = false; $('scene-finish').hidden = true;
  canvas.style.display = hasImage ? 'block' : 'none';
  maskCanvas.style.display = hasImage && selectedMask ? 'block' : 'none';
  $('empty').hidden = hasImage;
}

$('camera-switch').onclick = async () => {
  if (!stream) return;
  const current = stream.getVideoTracks()[0]?.getSettings() || {};
  try {
    if (current.facingMode) {
      // Phones: toggle between front and back camera.
      facingMode = current.facingMode === 'user' ? 'environment' : 'user';
      await openStream();
    } else {
      // Desktops: cycle through the available cameras.
      const cameras = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'videoinput' && d.deviceId);
      if (cameras.length < 2) return status('No other camera found.');
      const index = cameras.findIndex(camera => camera.deviceId === current.deviceId);
      await openStream(cameras[(index + 1) % cameras.length].deviceId);
    }
    status('Camera switched.');
  } catch {
    try { await openStream(); status('Could not switch camera.'); }
    catch { stopCamera(); setMenu(null); status('Camera unavailable.'); }
  }
};

window.addEventListener('deviceorientation', event => {
  if (event.alpha !== null && event.beta !== null) orientation = { alpha: event.alpha, beta: event.beta };
});

$('scene-start').onclick = async () => {
  try {
    if (typeof DeviceOrientationEvent !== 'undefined' && typeof DeviceOrientationEvent.requestPermission === 'function') {
      if (await DeviceOrientationEvent.requestPermission() !== 'granted') throw new Error('denied');
    }
    orientation = null;
    scene = [];
    $('scene-start').hidden = true; $('scene-finish').hidden = false;
    status('Scene started. Hold the phone upright, rotate slowly, and take overlapping photos.');
  } catch { status('Motion permission denied; scene capture is unavailable.'); }
};

$('capture').onclick = () => {
  const video = $('video');
  if (!stream || !video.videoWidth || !video.videoHeight) return status('Camera is still starting. Try again.');
  if (scene) {
    if (!orientation) return status('Waiting for orientation data. Enable motion sensors and try again.');
    if (scene.length >= 12) return status('Scene limit reached. Stitch these photos first.');
    const frame = document.createElement('canvas');
    const scale = Math.min(1, 800 / Math.max(video.videoWidth, video.videoHeight));
    frame.width = Math.round(video.videoWidth * scale); frame.height = Math.round(video.videoHeight * scale);
    frame.getContext('2d').drawImage(video, 0, 0, frame.width, frame.height);
    scene.push({ frame, ...orientation });
    status(`Captured ${scene.length} scene photo${scene.length === 1 ? '' : 's'}. Rotate and capture an overlapping photo.`);
  } else {
    setImage(video, video.videoWidth, video.videoHeight);
    stopCamera(); setMenu(null);
    status('Photo captured.');
  }
};

$('scene-finish').onclick = () => {
  if (!scene || scene.length < 2) return status('Capture at least two overlapping photos first.');
  const first = scene[0], w = first.frame.width, h = first.frame.height;
  const positions = scene.map(item => ({
    x: -(((item.alpha - first.alpha + 540) % 360) - 180) * w / 60,
    y: (item.beta - first.beta) * h / 45
  }));
  const minX = Math.min(...positions.map(p => p.x)), minY = Math.min(...positions.map(p => p.y));
  const maxX = Math.max(...positions.map(p => p.x + w)), maxY = Math.max(...positions.map(p => p.y + h));
  const scale = Math.min(1, MAX_SIDE / Math.max(maxX - minX, maxY - minY));
  const result = document.createElement('canvas');
  result.width = Math.max(1, Math.ceil((maxX - minX) * scale));
  result.height = Math.max(1, Math.ceil((maxY - minY) * scale));
  const out = result.getContext('2d');
  scene.forEach((item, i) => {
    out.drawImage(item.frame, (positions[i].x - minX) * scale, (positions[i].y - minY) * scale, w * scale, h * scale);
  });
  setImage(result, result.width, result.height);
  stopCamera(); setMenu(null);
  status('Scene stitched approximately from orientation. Alignment depends on your device and camera lens.');
};

// ---------- Filters (live preview) ----------

const sliderValue = () => Number($('amount').value);
function showAmount() {
  const config = FILTERS[selectedEffect] || STRENGTH;
  $('amount-value').textContent = config.format ? config.format(sliderValue()) : sliderValue();
}

function requestPreview() {
  previewDirty = true;
  if (!previewJob) previewJob = runPreview();
}

async function runPreview() {
  const token = previewToken;
  try {
    while (previewDirty && token === previewToken) {
      previewDirty = false;
      const effect = selectedEffect, value = sliderValue();
      const result = await processImageGPU(currentState(), effect, value * ((FILTERS[effect] || STRENGTH).scale ?? 1));
      if (token !== previewToken) break;
      ctx.putImageData(result, 0, 0);
      previewShown = true;
    }
  } catch { status('Image processing failed.'); }
  finally {
    previewJob = null;
    if (previewDirty && selectedEffect) requestPreview(); // a newer filter was chosen meanwhile
  }
}

function discardPreview() {
  previewToken++; previewDirty = false;
  if (previewShown && hasImage) draw(currentState());
  previewShown = false;
}

function closeFilter() {
  discardPreview();
  selectedEffect = null;
  $('controls').hidden = true;
  document.querySelectorAll('[data-effect]').forEach(button => button.classList.remove('selected'));
}

document.querySelectorAll('[data-effect]').forEach(button => button.onclick = () => {
  if (!hasImage) return;
  discardPreview();
  selectedEffect = button.dataset.effect;
  document.querySelectorAll('[data-effect]').forEach(b => b.classList.toggle('selected', b === button));
  const config = FILTERS[selectedEffect] || STRENGTH, amount = $('amount');
  amount.min = config.min; amount.max = config.max; amount.step = config.step ?? 1; amount.value = config.value;
  $('amount-label').textContent = config.label;
  showAmount();
  $('controls').hidden = false;
  requestPreview();
  status(`${button.textContent}: move the slider, then Apply.`);
});
$('amount').oninput = () => { showAmount(); if (selectedEffect) requestPreview(); };

$('apply').onclick = async () => {
  if (!selectedEffect) return;
  const token = previewToken;
  status('Applying…');
  while (previewJob) await previewJob;
  if (token !== previewToken) return;
  if (previewShown) { previewShown = false; pushState(snapshot()); }
  closeFilter(); setMenu(null);
  status('Filter applied.');
};

// ---------- Warp & canvas pointer input ----------

// Screen pixels per image pixel (the canvas is scaled with object-fit: contain).
function displayScale() {
  const rect = canvas.getBoundingClientRect();
  return Math.min(rect.width / canvas.width, rect.height / canvas.height) || 1;
}

function point(event) {
  // Account for the letterboxing of object-fit: contain.
  const rect = canvas.getBoundingClientRect(), scale = displayScale();
  const offsetX = (rect.width - canvas.width * scale) / 2, offsetY = (rect.height - canvas.height * scale) / 2;
  return { x: (event.clientX - rect.left - offsetX) / scale, y: (event.clientY - rect.top - offsetY) / scale };
}
const insideImage = p => p.x >= 0 && p.y >= 0 && p.x < canvas.width && p.y < canvas.height;

canvas.addEventListener('pointerdown', event => {
  if (cropMode) { cropPointerDown(event); return; }
  if (countEditMode) {
    if (!counting && countResult && pending?.kind === 'count') {
      const p = point(event);
      if (insideImage(p)) editCount(p);
    }
    return;
  }
  if (aiMode !== null) {
    if (counting || removing || !samReady) return;
    const p = point(event);
    if (!insideImage(p)) return;
    aiPoints.push({ ...p, label: aiMode });
    updateSegmentation();
    return;
  }
  if (!warpMode) return;
  dragStart = point(event); canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener('pointermove', event => { if (cropMode) cropPointerMove(event); });
canvas.addEventListener('pointerup', event => {
  if (cropMode) { cropPointerUp(); return; }
  if (!warpMode || !dragStart) return;
  const start = dragStart, end = point(event);
  dragStart = null;
  if (Math.hypot(end.x - start.x, end.y - start.y) <= 1) return;
  // Queue warps so quick successive drags build on each other.
  warpQueue = warpQueue.then(async () => {
    const result = await warpImageGPU(currentState(), start, end, Math.max(canvas.width, canvas.height) * .2);
    pushState(result);
  }).catch(() => status('Image warping failed.'));
});
canvas.addEventListener('pointercancel', () => { dragStart = null; if (cropMode) cropPointerUp(); });

// ---------- Crop, rotate & flip ----------

const fullRect = image => ({ x: 0, y: 0, w: image.width, h: image.height });

function startCrop() {
  if (!hasImage) return;
  cropMode = true; cropDrag = null;
  cropImage = currentState(); cropRect = fullRect(cropImage);
  canvas.style.cursor = 'crosshair';
  renderCrop();
}

function endCrop() {
  if (!cropMode) return;
  cropMode = false; cropDrag = null; canvas.style.cursor = '';
  if (cropImage !== currentState() && hasImage) draw(currentState());
  cropImage = cropRect = null;
  maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
  maskCanvas.style.display = 'none';
}

function renderCrop() {
  draw(cropImage);
  const { width, height } = cropImage, { x, y, w, h } = cropRect, unit = 1 / displayScale();
  maskCanvas.width = width; maskCanvas.height = height;
  maskCtx.fillStyle = '#0b0b14a6';
  maskCtx.fillRect(0, 0, width, height);
  maskCtx.clearRect(x, y, w, h);
  maskCtx.strokeStyle = '#fff'; maskCtx.lineWidth = 2 * unit;
  maskCtx.strokeRect(x, y, w, h);
  const size = 12 * unit;
  maskCtx.fillStyle = '#b394ff';
  [[x, y], [x + w, y], [x, y + h], [x + w, y + h]].forEach(([cx, cy]) => maskCtx.fillRect(cx - size / 2, cy - size / 2, size, size));
  maskCanvas.style.display = 'block';
}

const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const clampPoint = p => ({ x: clamp(p.x, 0, cropImage.width), y: clamp(p.y, 0, cropImage.height) });
const rectFrom = (a, b) => ({ x: Math.min(a.x, b.x), y: Math.min(a.y, b.y), w: Math.abs(b.x - a.x), h: Math.abs(b.y - a.y) });

// What a pointer at p would grab: a corner (to resize), an edge (to move) or nothing (draw anew, also inside).
function cropHit(p) {
  const { x, y, w, h } = cropRect, tolerance = 24 / displayScale(), edge = 12 / displayScale();
  const corners = [[x, y, x + w, y + h], [x + w, y, x, y + h], [x, y + h, x + w, y], [x + w, y + h, x, y]];
  for (const [cx, cy, ax, ay] of corners) {
    if (Math.abs(p.x - cx) <= tolerance && Math.abs(p.y - cy) <= tolerance) return { mode: 'resize', anchor: { x: ax, y: ay } };
  }
  const withinX = p.x >= x - edge && p.x <= x + w + edge, withinY = p.y >= y - edge && p.y <= y + h + edge;
  const onVertical = withinY && (Math.abs(p.x - x) <= edge || Math.abs(p.x - x - w) <= edge);
  const onHorizontal = withinX && (Math.abs(p.y - y) <= edge || Math.abs(p.y - y - h) <= edge);
  // The full-image selection cannot move, so its edges start a new selection instead.
  const full = w >= cropImage.width && h >= cropImage.height;
  if (!full && (onVertical || onHorizontal)) return { mode: 'move', dx: p.x - x, dy: p.y - y };
  return null;
}

function cropPointerDown(event) {
  const p = point(event);
  cropDrag = cropHit(p) || { mode: 'resize', anchor: clampPoint(p) };
  canvas.setPointerCapture(event.pointerId);
}

function cropPointerMove(event) {
  const p = point(event);
  if (!cropDrag) {
    const hit = cropHit(p);
    canvas.style.cursor = hit?.mode === 'move' ? 'move' : hit ? 'nwse-resize' : 'crosshair';
    return;
  }
  if (cropDrag.mode === 'move') {
    cropRect = { ...cropRect,
      x: clamp(p.x - cropDrag.dx, 0, cropImage.width - cropRect.w),
      y: clamp(p.y - cropDrag.dy, 0, cropImage.height - cropRect.h) };
  } else {
    cropRect = rectFrom(cropDrag.anchor, clampPoint(p));
  }
  renderCrop();
}

function cropPointerUp() {
  if (!cropDrag) return;
  cropDrag = null;
  if (cropRect.w < 2 || cropRect.h < 2) cropRect = fullRect(cropImage); // a tap resets the selection
  renderCrop();
}

// Build a transformed copy of an image; map(x, y) gives the destination pixel index.
function transformImage(image, width, height, map) {
  const out = new ImageData(width, height);
  const src = new Uint32Array(image.data.buffer), dst = new Uint32Array(out.data.buffer);
  for (let y = 0; y < image.height; y++) for (let x = 0; x < image.width; x++) dst[map(x, y)] = src[y * image.width + x];
  return out;
}

const CROP_TRANSFORMS = {
  'crop-cw': (image, r) => {
    const H = image.height;
    return [transformImage(image, H, image.width, (x, y) => x * H + (H - 1 - y)), { x: H - r.y - r.h, y: r.x, w: r.h, h: r.w }];
  },
  'crop-ccw': (image, r) => {
    const W = image.width, H = image.height;
    return [transformImage(image, H, W, (x, y) => (W - 1 - x) * H + y), { x: r.y, y: W - r.x - r.w, w: r.h, h: r.w }];
  },
  'crop-flip-h': (image, r) => {
    const W = image.width;
    return [transformImage(image, W, image.height, (x, y) => y * W + (W - 1 - x)), { ...r, x: W - r.x - r.w }];
  },
  'crop-flip-v': (image, r) => {
    const W = image.width, H = image.height;
    return [transformImage(image, W, H, (x, y) => (H - 1 - y) * W + x), { ...r, y: H - r.y - r.h }];
  }
};
const CROP_MESSAGES = { 'crop-cw': 'Rotated clockwise.', 'crop-ccw': 'Rotated counter-clockwise.', 'crop-flip-h': 'Flipped horizontally.', 'crop-flip-v': 'Flipped vertically.' };

Object.entries(CROP_TRANSFORMS).forEach(([id, transform]) => $(id).onclick = () => {
  if (!cropMode) return;
  [cropImage, cropRect] = transform(cropImage, cropRect);
  renderCrop();
  status(`${CROP_MESSAGES[id]} Tap Apply to keep it.`);
});

$('crop-apply').onclick = () => {
  if (!cropMode) return;
  const x = Math.round(cropRect.x), y = Math.round(cropRect.y);
  const w = Math.max(1, Math.round(cropRect.x + cropRect.w) - x), h = Math.max(1, Math.round(cropRect.y + cropRect.h) - y);
  const unchanged = cropImage === currentState() && w === cropImage.width && h === cropImage.height;
  if (!unchanged) {
    const source = document.createElement('canvas');
    source.width = cropImage.width; source.height = cropImage.height;
    const sourceCtx = source.getContext('2d', { willReadFrequently: true });
    sourceCtx.putImageData(cropImage, 0, 0);
    pushState(sourceCtx.getImageData(x, y, w, h));
  }
  leaveTools(); setMenu(null);
  status(unchanged ? 'Nothing to crop.' : 'Crop applied. Use undo to go back.');
};

// ---------- AI ----------

const samButtons = kind => document.querySelectorAll(`[data-sam="${kind}"]`);

function updateSamButtons() {
  samButtons('load').forEach(button => { button.hidden = samReady; button.disabled = samLoading; });
  ['positive', 'negative'].forEach(kind => samButtons(kind).forEach(button => {
    button.disabled = !samReady || counting || removing;
    button.classList.toggle('selected', samReady && !countEditMode && aiMode === (kind === 'positive' ? 1 : 0));
  }));
  samButtons('clear').forEach(button => { button.disabled = (!selectedMask && !countResult) || counting || removing; });
  $('inpaint').disabled = !selectedMask || counting || removing;
  $('count').disabled = !selectedMask || counting;
  $('count-total').textContent = `Objects: ${countResult ? countResult.objects.length : '—'}`;
  ['add', 'remove'].forEach(mode => {
    const button = $(`count-${mode}`);
    button.disabled = !countResult || pending?.kind !== 'count' || counting;
    button.classList.toggle('selected', countEditMode === mode);
    button.setAttribute('aria-pressed', String(countEditMode === mode));
  });
  updateApplyButtons();
}

function setAiMode(mode) { aiMode = mode; countEditMode = null; updateSamButtons(); }

function clearSelection() {
  if (counting && hasImage) draw(pending?.image || currentState());
  segmentRequest++; countRequest++; counting = false;
  selectedMask = null; aiPoints = []; countResult = null; countEditMode = null;
  maskCanvas.width = canvas.width; maskCanvas.height = canvas.height;
  maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
  maskCanvas.style.display = 'none';
  updateSamButtons();
}

function showMask(mask) {
  maskCanvas.width = mask.width; maskCanvas.height = mask.height;
  const image = maskCtx.createImageData(mask.width, mask.height);
  for (let i = 0; i < mask.data.length; i++) if (mask.data[i]) {
    image.data[i * 4] = 170; image.data[i * 4 + 1] = 130;
    image.data[i * 4 + 2] = 255; image.data[i * 4 + 3] = 115;
  }
  maskCtx.putImageData(image, 0, 0);
  maskCanvas.style.display = 'block';
  selectedMask = mask.data; countResult = null;
  updateSamButtons();
}

// Draw the outline of every counted object and its number onto a copy of `base`.
function renderCount(base, result) {
  const { labels, width, height, objects } = result;
  const overlay = document.createElement('canvas');
  overlay.width = width; overlay.height = height;
  const overlayCtx = overlay.getContext('2d');
  const image = overlayCtx.createImageData(width, height), radius = Math.max(1, Math.round(Math.max(width, height) / 600));
  const edge = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const i = y * width + x, label = labels[i];
    if (label && (x === 0 || y === 0 || x === width - 1 || y === height - 1 ||
      labels[i - 1] !== label || labels[i + 1] !== label || labels[i - width] !== label || labels[i + width] !== label)) edge[i] = 1;
  }
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const i = y * width + x;
    if (labels[i]) { image.data[i * 4] = 255; image.data[i * 4 + 1] = 214; image.data[i * 4 + 2] = 90; image.data[i * 4 + 3] = 40; }
    if (!edge[i]) continue;
    for (let dy = -radius; dy <= radius; dy++) for (let dx = -radius; dx <= radius; dx++) {
      const xx = x + dx, yy = y + dy;
      if (xx < 0 || yy < 0 || xx >= width || yy >= height) continue;
      const j = (yy * width + xx) * 4;
      image.data[j] = 255; image.data[j + 1] = 214; image.data[j + 2] = 90; image.data[j + 3] = 255;
    }
  }
  overlayCtx.putImageData(image, 0, 0);

  const out = document.createElement('canvas');
  out.width = width; out.height = height;
  const outCtx = out.getContext('2d', { willReadFrequently: true });
  outCtx.putImageData(base, 0, 0);
  outCtx.drawImage(overlay, 0, 0);
  // Bounding box of every object, so its number can be drawn at half the object's size.
  const minX = new Float64Array(objects.length + 1).fill(Infinity), minY = new Float64Array(objects.length + 1).fill(Infinity);
  const maxX = new Float64Array(objects.length + 1).fill(-Infinity), maxY = new Float64Array(objects.length + 1).fill(-Infinity);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const label = labels[y * width + x];
    if (!label) continue;
    if (x < minX[label]) minX[label] = x;
    if (x > maxX[label]) maxX[label] = x;
    if (y < minY[label]) minY[label] = y;
    if (y > maxY[label]) maxY[label] = y;
  }
  outCtx.textAlign = 'center'; outCtx.textBaseline = 'middle';
  outCtx.strokeStyle = '#0b0b14'; outCtx.fillStyle = '#fff';
  objects.forEach((object, index) => {
    const label = index + 1;
    const size = maxX[label] >= minX[label]
      ? Math.min(maxX[label] - minX[label] + 1, maxY[label] - minY[label] + 1)
      : Math.sqrt(object.area || 1);
    const fontSize = Math.max(15, Math.round(size / 2));
    outCtx.font = `bold ${fontSize}px system-ui, sans-serif`;
    outCtx.lineWidth = Math.max(1, fontSize / 5);
    outCtx.strokeText(String(index + 1), object.x, object.y);
    outCtx.fillText(String(index + 1), object.x, object.y);
  });
  return outCtx.getImageData(0, 0, width, height);
}

// Show the annotated image as a pending result; Apply adds it to the history. Re-counting
// replaces the pending count instead of stacking outlines on top of it.
function showCount(base, result) {
  const annotated = renderCount(base, result);
  pending = { kind: 'count', image: annotated, base };
  draw(annotated);
  maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
  maskCanvas.style.display = 'none';
  countResult = result;
  updateHistoryButtons(); updateSamButtons();
}

async function editCount(p) {
  const result = countResult, base = pending.base;
  const index = Math.floor(p.y) * result.width + Math.floor(p.x), label = result.labels[index];
  if (countEditMode === 'remove') {
    if (!label) return status('Tap a counted object to remove it.');
    result.objects.splice(label - 1, 1);
    for (let i = 0; i < result.labels.length; i++) {
      if (result.labels[i] === label) result.labels[i] = 0;
      else if (result.labels[i] > label) result.labels[i]--;
    }
    result.count = result.objects.length;
    showCount(base, result);
    return;
  }
  if (label) return status('That object is already counted. Tap a missing object.');
  const request = ++countRequest;
  counting = true; updateSamButtons();
  try {
    status('Adding object with SAM…');
    const mask = await segmentImage(canvas, [{ ...p, label: 1 }]);
    if (request !== countRequest) return;
    let area = 0, overlap = 0, sx = 0, sy = 0;
    for (let i = 0; i < mask.data.length; i++) if (mask.data[i]) {
      if (result.labels[i]) overlap++;
      else { area++; sx += i % result.width; sy += Math.floor(i / result.width); }
    }
    if (!mask.data[index] || !area || overlap >= area) {
      status('Could not isolate a new object. Try another point.');
      return;
    }
    const newLabel = result.objects.length + 1;
    for (let i = 0; i < mask.data.length; i++) if (mask.data[i] && !result.labels[i]) result.labels[i] = newLabel;
    result.objects.push({ x: sx / area, y: sy / area, area });
    result.count = result.objects.length;
    showCount(base, result);
    status('Object added. Tap another object or Apply.');
  } catch (error) {
    if (request === countRequest) status(error.message || 'Could not add object.');
  } finally {
    if (request === countRequest) { counting = false; updateSamButtons(); }
  }
}

async function updateSegmentation() {
  const request = ++segmentRequest;
  try {
    status('Running SAM segmentation locally…');
    const mask = await segmentImage(canvas, aiPoints);
    if (request !== segmentRequest) return;
    showMask(mask);
    status(openMenu === 'count-menu'
      ? `Example selected (score ${Number(mask.score).toFixed(2)}). Refine it with more points, or tap Count similar objects.`
      : `Object selected (score ${Number(mask.score).toFixed(2)}). Add more points to refine it.`);
  } catch (error) { if (request === segmentRequest) status(error.message || 'Segmentation failed.'); }
}

async function loadSam() {
  if (!hasImage || samLoading || samReady) return;
  clearSelection();
  samLoading = true; updateSamButtons();
  try {
    await prepareSegmenter(canvas, status, segmentKey());
    samReady = true;
    setAiMode(1);
    status(openMenu === 'count-menu'
      ? 'SAM ready. Tap one example of the objects you want to count.'
      : 'SAM ready. Tap the object to select it; use Exclude point to tap background.');
  } catch (error) { status(error.message || 'Could not load the SAM model.'); }
  finally { samLoading = false; updateSamButtons(); }
}
samButtons('load').forEach(button => button.onclick = loadSam);
samButtons('positive').forEach(button => button.onclick = () => { setAiMode(1); status('Tap the object to add a positive point.'); });
samButtons('negative').forEach(button => button.onclick = () => { setAiMode(0); status('Tap the background to add an exclusion point.'); });
samButtons('clear').forEach(button => button.onclick = () => {
  if (pending?.kind === 'count') discardPending();
  clearSelection();
  setAiMode(samReady ? 1 : null);
  status('Selection cleared. Tap an object to start again.');
});

// Removal results stay pending until Apply, so several objects can be removed in a row.
// After each removal the new image is analysed with the SAM model already in memory.
$('inpaint').onclick = async () => {
  if (!selectedMask || removing) return status('Select an object with SAM first.');
  const request = pendingRequest, base = pending?.kind === 'remove' ? pending.image : currentState();
  removing = true; updateSamButtons();
  try {
    const image = await inpaintImage(base, selectedMask, status);
    if (request !== pendingRequest) return; // discarded or left the tool meanwhile
    pending = { kind: 'remove', image };
    draw(image);
    clearSelection();
    samReady = false; samLoading = true;
    removing = false; updateSamButtons(); updateHistoryButtons();
    await prepareSegmenter(canvas, status, image);
    // The result may have been applied or discarded meanwhile: use the embeddings of what is shown now.
    samReady = useSegmenter(segmentKey());
    if (samReady && SAM_MENUS.has(openMenu)) setAiMode(1);
    if (pending?.kind === 'remove') status('Object removed. Tap another object to remove it too, or Apply to keep the result.');
    else if (samReady) status('SAM ready. Tap the object you want to remove.');
  } catch (error) { status(error.message || 'Inpainting failed.'); }
  finally {
    removing = false; samLoading = false;
    if (!samReady) samReady = useSegmenter(segmentKey());
    updateSamButtons(); updateHistoryButtons();
  }
};
$('remove-apply').onclick = () => {
  if (pending?.kind !== 'remove' || removing) return;
  pushState(pending.image);
  setAiMode(samReady ? 1 : null);
  status('Removal applied. Use undo to go back.');
};

const countSimilarity = () => Number($('count-similarity').value) / 100;
async function runCount() {
  if (!selectedMask) return status('Tap an example object first.');
  const request = ++countRequest, reference = { data: selectedMask, width: canvas.width, height: canvas.height };
  // Count on the clean image, not on the outlines of an earlier count.
  const base = pending?.kind === 'count' ? pending.base
    : countState && currentState() === countState ? countBase : currentState();
  const maskDisplay = maskCanvas.style.display;
  counting = true; updateSamButtons();
  try {
    const result = await countSimilarObjects(canvas, reference, countSimilarity(), status, () => request !== countRequest, async partial => {
      if (request !== countRequest) return;
      draw(renderCount(base, partial));
      maskCanvas.style.display = 'none';
      await new Promise(resolve => setTimeout(resolve, 0));
    });
    if (!result || request !== countRequest) return;
    counting = false;
    showCount(base, result);
    selectedMask = reference.data; updateSamButtons(); // keep the example so the count can be re-run
    status(`Found ${result.count} object${result.count === 1 ? '' : 's'} similar to the example. Tap Apply to keep the result.`);
  } catch (error) {
    if (request === countRequest) {
      draw(pending?.image || currentState());
      maskCanvas.style.display = maskDisplay;
      status(error.message || 'Counting failed.');
    }
  }
  finally { if (request === countRequest) { counting = false; updateSamButtons(); } }
}
$('count').onclick = runCount;
['add', 'remove'].forEach(mode => $(`count-${mode}`).onclick = () => {
  segmentRequest++;
  countEditMode = countEditMode === mode ? null : mode;
  updateSamButtons();
  status(countEditMode ? `Tap an object to ${mode} it ${mode === 'add' ? 'to' : 'from'} the count.` : 'Manual editing off.');
});
$('count-apply').onclick = () => {
  if (pending?.kind !== 'count' || counting) return;
  const { image, base } = pending;
  pushState(image, true);
  countBase = base; countState = image;
  leaveTools(); setMenu(null);
  status('Count applied. Use undo to go back.');
};
$('count-similarity').oninput = () => { $('count-similarity-value').textContent = `${$('count-similarity').value}%`; };
$('count-similarity').onchange = () => { if (countResult && !counting) runCount(); };
$('stylize').onclick = async () => {
  if (!hasImage) return;
  try {
    const result = await stylizeImage(canvas, $('style-choice').value, status);
    pushState(result);
    status('Neural style applied.');
  } catch (error) { status(error.message || 'Style transfer failed.'); }
};

// ---------- Gallery ----------

function database() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open('warp-gallery', 1);
    request.onupgradeneeded = () => request.result.createObjectStore('images', { keyPath: 'id', autoIncrement: true });
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}
async function galleryRequest(mode, action) {
  const db = await database();
  return new Promise((resolve, reject) => {
    const transaction = db.transaction('images', mode);
    const request = action(transaction.objectStore('images'));
    transaction.oncomplete = () => { db.close(); resolve(request.result); };
    transaction.onerror = () => { db.close(); reject(transaction.error); };
    transaction.onabort = () => { db.close(); reject(transaction.error); };
  });
}
$('save-gallery').onclick = async () => {
  if (!hasImage) return status('Open an image first.');
  const blob = await stateBlob();
  if (!blob) return status('Could not encode the image.');
  try {
    await galleryRequest('readwrite', store => store.add({ blob, date: new Date().toLocaleString() }));
    setMenu(null);
    status('Saved to your local gallery.');
  } catch { status('Could not save to gallery. Check browser storage permissions and space.'); }
};
$('gallery-close').onclick = () => { $('gallery-list').hidden = true; };
$('show-gallery').onclick = async () => {
  const list = $('gallery-items');
  try {
    const images = await galleryRequest('readonly', store => store.getAll());
    list.replaceChildren(); $('gallery-list').hidden = false; setMenu(null);
    if (!images.length) { list.textContent = 'Your gallery is empty.'; return; }
    for (const image of images.reverse()) {
      const card = document.createElement('article'), preview = document.createElement('img');
      const url = URL.createObjectURL(image.blob);
      preview.src = url; preview.alt = `Saved image from ${image.date}`;
      preview.onload = preview.onerror = () => URL.revokeObjectURL(url);
      const open = document.createElement('button'); open.textContent = 'Open';
      open.onclick = async () => {
        try {
          const bitmap = await createImageBitmap(image.blob);
          leaveTools(); setImage(bitmap, bitmap.width, bitmap.height); bitmap.close();
          $('gallery-list').hidden = true; status('Gallery image opened.');
        } catch { status('Could not open this gallery image.'); }
      };
      const remove = document.createElement('button'); remove.textContent = 'Delete'; remove.className = 'quiet';
      remove.onclick = async () => {
        try { await galleryRequest('readwrite', store => store.delete(image.id)); card.remove(); status('Gallery image deleted.'); }
        catch { status('Could not delete gallery image.'); }
      };
      card.append(preview, open, remove); list.append(card);
    }
  } catch { status('Could not open the gallery. Check browser storage permissions.'); }
};

window.addEventListener('pagehide', stopCamera);
updateHistoryButtons();
status('Your images stay on this device.');
