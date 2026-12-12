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

Choose a filter or fisheye effect, adjust its strength, and apply it. **Drag to
warp** lets you drag directly on the image. Undo restores the last edit.
Images are limited to 1600 pixels on their longest side for mobile performance.
Save images to the local **Gallery**, or download a PNG. Gallery data lives in
the browser's IndexedDB and can be lost when browser data is cleared; download
important images for safekeeping.

SAM segmentation, AI inpainting and AI style transfer are not yet implemented.
No AI models are bundled or downloaded.