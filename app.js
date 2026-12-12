import { processImageGPU, warpImageGPU } from './gpu.js';
import { inpaintImage, modelSize, prepareSegmenter, resetSegmenter, segmentImage, stylizeImage } from './ai.js';

const $ = id => document.getElementById(id);
const canvas = $('canvas'), ctx = canvas.getContext('2d', { willReadFrequently: true });
const maskCanvas = $('mask-overlay'), maskCtx = maskCanvas.getContext('2d');
const status = message => { $('status').textContent = message; };
let hasImage = false, previous = null, stream = null, selectedEffect = null, warpMode = false;
let orientation = null, scene = null, dragStart = null, aiMode = null, aiPoints = [], selectedMask = null;
let segmentRequest = 0;
const MAX_SIDE = 1600;

function setImage(source, width, height) {
  const scale = Math.min(1, MAX_SIDE / Math.max(width, height));
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
  hasImage = true;
  clearSelection();
  resetSegmenter();
  $('empty').hidden = true;
  canvas.style.display = 'block';
  document.querySelectorAll('[data-needs-image]').forEach(button => { button.disabled = false; });
  previous = null;
  $('undo').disabled = true;
}

function clearSelection() {
  segmentRequest++;
  selectedMask = null; aiPoints = [];
  maskCanvas.width = canvas.width; maskCanvas.height = canvas.height;
  maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
  maskCanvas.style.display = 'none';
  $('sam-positive').disabled = true; $('sam-negative').disabled = true;
  $('sam-clear').disabled = true; $('inpaint').disabled = true;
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
  selectedMask = mask.data;
  $('sam-clear').disabled = false; $('inpaint').disabled = false;
}

async function updateSegmentation() {
  const request = ++segmentRequest;
  try {
    status('Running SAM segmentation locally…');
    const mask = await segmentImage(canvas, aiPoints);
    if (request !== segmentRequest) return;
    showMask(mask);
    status(`Object selected (score ${Number(mask.score).toFixed(2)}). Add more positive or negative points to refine it.`);
  } catch (error) { status(error.message || 'Segmentation failed.'); }
}

function remember() {
  previous = ctx.getImageData(0, 0, canvas.width, canvas.height);
  $('undo').disabled = false;
}

function stopCamera() {
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null; scene = null;
  $('video').srcObject = null; $('video').hidden = true;
  $('camera-controls').hidden = true;
  $('scene-start').hidden = false; $('scene-finish').hidden = true;
  canvas.style.display = hasImage ? 'block' : 'none';
  $('empty').hidden = hasImage;
}

function resetTools() {
  warpMode = false; dragStart = null; selectedEffect = null; aiMode = null;
  $('controls').hidden = true;
  canvas.style.cursor = '';
}

document.querySelectorAll('[data-needs-image]').forEach(button => { button.disabled = true; });
document.querySelectorAll('[data-menu]').forEach(button => button.addEventListener('click', () => {
  const target = $(button.dataset.menu), wasHidden = target.hidden;
  document.querySelectorAll('.menu').forEach(menu => { menu.hidden = true; });
  target.hidden = !wasHidden;
  $('gallery-list').hidden = true;
  aiMode = null;
}));

$('upload').onclick = () => $('file').click();
$('file').onchange = async event => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    const bitmap = await createImageBitmap(file);
    stopCamera(); resetTools();
    setImage(bitmap, bitmap.width, bitmap.height);
    bitmap.close();
    status('Image loaded. Choose a tool to start editing.');
  } catch { status('Could not open this image. Try another image file.'); }
  event.target.value = '';
};

$('camera').onclick = async () => {
  if (!navigator.mediaDevices?.getUserMedia) return status('Camera access requires HTTPS or localhost and a supported browser.');
  try {
    stopCamera(); resetTools();
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' }, audio: false });
    $('video').srcObject = stream;
    $('video').hidden = false; $('empty').hidden = true; canvas.style.display = 'none';
    $('camera-controls').hidden = false;
    status('Camera ready. Take a photo or start a scene.');
  } catch { stopCamera(); status('Camera unavailable or permission denied.'); }
};
$('camera-close').onclick = () => { stopCamera(); status('Camera closed.'); };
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
  if (!video.videoWidth || !video.videoHeight) return status('Camera is still starting. Try again.');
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
    stopCamera();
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
  stopCamera();
  status('Scene stitched approximately from orientation. Alignment depends on your device and camera lens.');
};

document.querySelectorAll('[data-effect]').forEach(button => button.onclick = () => {
  if (!hasImage) return;
  stopCamera(); resetTools(); selectedEffect = button.dataset.effect;
  $('controls').hidden = false;
  status(`Adjust strength and apply ${button.textContent.toLowerCase()}.`);
});
$('apply').onclick = () => {
  if (!selectedEffect || !hasImage) return;
  remember();
  status('Processing image…');
  processImageGPU(previous, selectedEffect, Number($('amount').value) / 100).then(result => {
    ctx.putImageData(result, 0, 0);
    clearSelection(); resetSegmenter(); resetTools(); status('Effect applied.');
  }).catch(() => status('Image processing failed.'));
};
$('cancel').onclick = () => { resetTools(); status('Edit cancelled.'); };
$('undo').onclick = () => {
  if (!previous) return;
  ctx.putImageData(previous, 0, 0); previous = null; $('undo').disabled = true;
  status('Last edit undone.');
};
$('warp').onclick = () => {
  if (!hasImage) return;
  stopCamera(); resetTools(); warpMode = true; canvas.style.cursor = 'crosshair';
  status('Drag on the image to warp it. Select another tool to finish.');
};
function point(event) {
  const rect = canvas.getBoundingClientRect();
  return { x: (event.clientX - rect.left) * canvas.width / rect.width, y: (event.clientY - rect.top) * canvas.height / rect.height };
}
canvas.addEventListener('pointerdown', event => {
  if (aiMode !== null) {
    const p = point(event);
    aiPoints.push({ ...p, label: aiMode });
    updateSegmentation();
    return;
  }
  if (!warpMode) return;
  dragStart = point(event); canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener('pointerup', event => {
  if (!warpMode || !dragStart) return;
  const end = point(event);
  if (Math.hypot(end.x - dragStart.x, end.y - dragStart.y) > 1) {
    remember();
    warpImageGPU(previous, dragStart, end, Math.max(canvas.width, canvas.height) * .2).then(result => {
      ctx.putImageData(result, 0, 0);
      clearSelection(); resetSegmenter();
      status('Warp applied.');
    }).catch(() => status('Image warping failed.'));
  }
  dragStart = null;
});
canvas.addEventListener('pointercancel', () => { dragStart = null; });

$('sam-load').onclick = async () => {
  if (!confirm('Load the SlimSAM segmentation model (~20 MB) from Hugging Face? It runs on this device and is cached by your browser.')) return;
  resetTools(); clearSelection();
  try {
    await prepareSegmenter(canvas, status);
    $('sam-positive').disabled = false; $('sam-negative').disabled = false;
    aiMode = 1;
    status('SAM ready. Tap the object to select it; tap Exclude point and tap background to refine.');
  } catch (error) { status(error.message || 'Could not load the SAM model.'); }
};
$('sam-positive').onclick = () => {
  aiMode = 1; status('Tap the object to add a positive point.');
};
$('sam-negative').onclick = () => {
  aiMode = 0; status('Tap the background to add an exclusion point.');
};
$('sam-clear').onclick = () => {
  segmentRequest++; clearSelection(); aiMode = 1;
  status('Selection cleared. Tap Add object point and start again.');
};
$('inpaint').onclick = async () => {
  if (!selectedMask) return status('Select an object with SAM first.');
  if (!confirm(`Download or use the MI-GAN inpainting model (~${modelSize('migan')} MB)? The image is processed locally.`)) return;
  try {
    remember();
    const result = await inpaintImage(previous, selectedMask, status);
    ctx.putImageData(result, 0, 0);
    clearSelection(); resetSegmenter(); resetTools(); status('Selected object removed with local AI inpainting.');
  } catch (error) { previous = null; $('undo').disabled = true; status(error.message || 'Inpainting failed.'); }
};
$('stylize').onclick = async () => {
  const style = $('style-choice').value;
  if (!confirm(`Download or use the ${$('style-choice').selectedOptions[0].textContent} style model (~${modelSize(style)} MB)? The image is processed locally at reduced resolution.`)) return;
  try {
    remember();
    const result = await stylizeImage(canvas, style, status);
    ctx.putImageData(result, 0, 0);
    clearSelection(); resetSegmenter(); resetTools(); status('Neural style applied.');
  } catch (error) { previous = null; $('undo').disabled = true; status(error.message || 'Style transfer failed.'); }
};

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
  const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
  if (!blob) return status('Could not encode the image.');
  try {
    await galleryRequest('readwrite', store => store.add({ blob, date: new Date().toLocaleString() }));
    status('Saved to your local gallery.');
  } catch { status('Could not save to gallery. Check browser storage permissions and space.'); }
};
$('show-gallery').onclick = async () => {
  const list = $('gallery-list');
  try {
    const images = await galleryRequest('readonly', store => store.getAll());
    list.replaceChildren(); list.hidden = false;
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
          stopCamera(); resetTools(); setImage(bitmap, bitmap.width, bitmap.height); bitmap.close();
          list.hidden = true; status('Gallery image opened.');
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
$('download').onclick = () => {
  if (!hasImage) return;
  canvas.toBlob(blob => {
    if (!blob) return status('Could not encode the image.');
    const url = URL.createObjectURL(blob), link = document.createElement('a');
    link.href = url; link.download = 'warp-image.png'; link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }, 'image/png');
};
window.addEventListener('pagehide', stopCamera);
