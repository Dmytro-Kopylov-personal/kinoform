# Kinoform — Spike 0

Experimental WebGPU video AI & WGSL shader workbench where vision models act as **real-time GPU signal fields** (`DepthField`, `VectorField`) driving 60–120 fps reactive shaders.

Spike 0 intentionally skips node-editor UI chrome to prove and measure the underlying dual-lane WebGPU runtime first:

- **Fast Lane (60–120 fps):** `GPUExternalTexture` zero-copy video ingestion (or built-in procedural GPU synth), WGSL dense Lucas-Kanade optical flow (`RG16F`), backward optical-flow warping of the depth field, and expressive WGSL shaders (`Refract`, `Contours`, `Kaleido`) + debug views (`Depth`, `Flow`, `Source`).
- **Slow Lane (configurable cadence):** Quantized **Depth Anything V2 Small** via `onnxruntime-web/webgpu` sharing the same `GPUDevice`, with **zero-copy GPU IO-binding** (`Tensor.fromGpuBuffer` + GPU-only atomic min/max normalization) and a live toggle against a **Naive CPU Readback** path for honest A/B measurement.

## Quickstart

```bash
npm install
npm run dev
```

Open `http://localhost:5173` in Chrome/Edge (WebGPU enabled).

- **Works immediately on frame 1** with the built-in GPU procedural synth + optical flow + synthetic depth warp.
- Click **Webcam** or drag-and-drop any `.mp4` / `.webm` onto the canvas.
- Click **Load Model** to fetch `onnx-community/depth-anything-v2-small` (`fp16` / `q4f16` / `fp32`) directly into the browser, or drop a local `.onnx` file onto the canvas.

### Controls
- `1`–`6`: Switch visual/debug modes (`Refract`, `Contours`, `Kaleido`, `Depth`, `Flow`, `Source`)
- `Space`: Pause / resume motion
- `H`: Toggle HUD

## Spike 0 Hypotheses Under Test

1. **Zero-copy handoff:** Toggle between `Zero-Copy GPU IO-Binding` (`0` data readbacks/frame) and `Naive CPU Readback` (`2` readbacks/frame) and compare frame pacing & slow-lane latency.
2. **Single-queue contention:** Watch the frame-time sparkline (amber bars mark slow-lane depth ticks; red bars mark `> 24 ms` stalls) across cadences (`1`–`12` frames).
3. **Temporal smoothness:** Switch to `Depth` (`4`) or `Contours` (`2`), set cadence to `6`–`10` frames, and toggle **Optical-flow depth warp** on/off to inspect motion smoothness vs. disocclusion halos.
