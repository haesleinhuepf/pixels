# Warp

A browser-only, mobile-friendly image editor. Images are processed on your device;
there is no application server or account.

## Run and deploy

Serve this directory over localhost (for example, `python3 -m http.server 8000`)
and open <http://localhost:8000>. A secure context (HTTPS or localhost) is
required for the camera, and motion sensors also require browser permission.
For GitHub Pages, select **GitHub Actions** as the Pages source in repository
settings. The deployment workflow runs on pushes to `main` or manually.

## Use

Use **Add** to upload an image or open the camera. For a scene, start scene
capture, hold the phone upright, rotate slowly, and take overlapping photos
before choosing **Stitch scene**. This uses device orientation and an estimated
field of view, not image registration or camera calibration: alignment is
approximate and motion sensor support varies by device. Translation, roll,
parallax and different lenses can produce seams or misalignment.

Choose a filter or fisheye effect, adjust its strength, and apply it. Filters
and warping use WebGPU when available, with the original CPU implementation as
a fallback. **Drag to warp** lets you drag directly on the image. Undo restores
the last edit. Images are limited to 1600 pixels on their longest side for
mobile performance.

The **AI** menu provides point-guided SlimSAM object segmentation, MI-GAN object
removal, and neural style transfer (Candy, Mosaic, Udnie, Rain Princess, and
Pointillism). Select an object point and optionally add exclusion points to
refine its mask, then remove the object. Each model is downloaded only after
you confirm its approximate size; model files are cached in your browser.
Style transfer runs on a 224 × 224 preview and scales the result back to the
image dimensions. AI model downloads and first-time runtime downloads require
an internet connection; images are processed on-device. ONNX models use
WebGPU when supported and fall back to WebAssembly on CPU.
Model sources: [SlimSAM](https://huggingface.co/Xenova/slimsam-77-uniform),
[MI-GAN](https://huggingface.co/andraniksargsyan/migan) (MIT), and the
[ONNX fast-neural-style models](https://github.com/onnx/models/tree/main/validated/vision/style_transfer/fast_neural_style)
(BSD-3-Clause).

Save images to the local **Gallery**, or download a PNG. Gallery data lives in
the browser's IndexedDB and can be lost when browser data is cleared; download
important images for safekeeping.