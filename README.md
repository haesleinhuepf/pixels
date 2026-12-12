# ⬛▪️◾ pixels

A browser-only, mobile-friendly image editor. Images are processed on your device;
there is no application server or account.

You can access it at [https://haesleinhuepf.github.io/pixels]

## Run and deploy

To develop it locally, just serve this directory over localhost (for example, `python3 -m http.server 8000`)
and open <http://localhost:8000>. A secure context (HTTPS or localhost) is
required for the camera, and motion sensors also require browser permission.

The version shown on the start screen is bumped automatically (minor version +1)
by a git pre-commit hook. Enable it once per clone with
`git config core.hooksPath hooks`.

## Use

The image fills the whole window; tools sit in the bottom bar. **Camera** opens
the camera right away; take a photo, **Switch camera** (front/back on phones,
cycles devices on desktops) or **Add scene**: hold the phone upright, rotate
slowly, take overlapping photos and choose **Stitch scene**. Scene stitching uses
device orientation and an estimated field of view, not image registration, so
alignment is approximate. **Upload image** in the same menu opens an image
file; you can also drop one onto the page.

**Filters** (brightness, contrast, gamma, fisheye, mean, median, Gaussian,
minimum, maximum, top-hat, blur edges) preview live while you move the slider;
**Apply** keeps the result. **Warp** lets you drag directly on the image.
Filters and warping use WebGPU when available, with a CPU fallback. The top bar
offers reset to original, multi-step undo and redo (up to 20 steps, Ctrl+Z /
Ctrl+Y). Images are limited to 1600 pixels on their longest side.

Three AI tools are available:

- **Style** applies a neural style (Candy, Mosaic, Udnie, Rain Princess, or
  Pointillism).
- **Remove** uses point-guided SAM 2.1 segmentation and LaMa inpainting. Tap an
  object, optionally add exclusion points to refine its mask, then remove it.
- **Count** uses the same SAM 2.1 model. Tap one example object; its SAM image
  features are compared with the rest of the image, each similar location is
  segmented, and masks that match the example in size and appearance are
  outlined and numbered. Use **Add object** or **Remove object** and tap the
  image to correct the count before applying it to the undo history. Changing
  the similarity slider re-counts and replaces any manual corrections.

Each model is downloaded on first use and cached in your browser.
Object removal inpaints a region around the selection at 512 × 512 and blends
the filled pixels back into the full-resolution image.
Style transfer runs on a 224 × 224 preview and scales the result back to the
image dimensions. AI model downloads and first-time runtime downloads require
an internet connection; images are processed on-device. ONNX models use
WebGPU when supported and fall back to WebAssembly on CPU.
Model sources: [SAM 2.1 Hiera tiny](https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX),
[LaMa big-lama ONNX](https://huggingface.co/Carve/LaMa-ONNX) (Apache-2.0), and the
[ONNX fast-neural-style models](https://github.com/onnx/models/tree/main/validated/vision/style_transfer/fast_neural_style)
(BSD-3-Clause).

Save images to the local **Gallery**, or **Download** a PNG. **Info** lists
usage hints and the libraries used. Gallery data lives in
the browser's IndexedDB and can be lost when browser data is cleared; download
important images for safekeeping.