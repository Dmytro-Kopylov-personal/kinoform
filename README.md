# Kinoform — Spike 0

Experimental WebGPU video AI & WGSL shader workbench where vision models act as **real-time GPU signal fields** (`DepthField`, `VectorField`) driving 60–120 fps reactive shaders.

Spike 0 intentionally skips node-editor UI chrome to prove and stabilize the underlying dual-lane WebGPU runtime first:

- **Fast Lane (60–120 fps):**
  - Zero-copy `GPUExternalTexture` video ingest (or built-in procedural GPU synth)
  - 3-level coarse-to-fine Gaussian-pyramid Lucas-Kanade optical flow (`L2 64×36 → L1 128×72 → L0 256×144`)
  - Dual optical-flow accumulators (`inFlightAccum` + `sinceAnchorAccum`) for **lag-compensated catch-up warping** of stale slow-lane depth and **single-hop non-recursive anchor projection** with smooth temporal crossfade
  - Expressive WGSL visual patches (`Refract` with 3×3 Sobel depth normals, `Contours` with major/minor isolines, `Kaleido`) + diagnostics (`Depth`, `Flow`, `Source`, `Split Alignment`)
- **Slow Lane (Depth Anything V2 Small):**
  - **Worker Isolated (default):** Runs ONNX Runtime WebGPU on a dedicated Web Worker with its own `GPUDevice`, transferring compact `ImageBitmap` in and normalized `Float32Array` out so the 60 fps main loop stays unblocked.
  - **Zero-Copy (Main):** Shared `GPUDevice` + `Tensor.fromGpuBuffer` + GPU-only atomic min/max normalization (`0` CPU data readbacks/frame).
  - **Naive CPU:** Deliberate `getImageData` + `getData` compare path (`2` readbacks/frame).
  - **Selectable ViT resolution** (`224` / `252` [default] / `280` / `336` / `392` / `518`, auto-falls back to `518` if an ONNX export has fixed spatial dims).
- **Benchmarking:** Built-in 5-second recorder (`p50`, `p95`, `p99`, jitter `σ`, dropped frames, slow-lane ms) with one-click JSON export.

## Quickstart

```bash
npm install
npm run dev
```

Open `http://localhost:5173` in Chrome/Edge (WebGPU enabled).

### Controls
- `1`–`7`: Switch modes (`Refract`, `Contours`, `Kaleido`, `Depth`, `Flow`, `Source`, `Split Alignment`)
- `Space`: Pause / resume motion
- `H`: Toggle HUD
- **Bench 5s / Export JSON**: Record a 5-second frame-pacing report to compare `Worker Isolated` vs. `Zero-Copy (Main)` vs. `Naive CPU` and resolutions (`224px`–`518px`).
