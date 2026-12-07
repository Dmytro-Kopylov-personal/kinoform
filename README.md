# Kinoform

**One-stop interactive browser video & edge-AI reference + live 120 fps WebGPU workbench.**

A dry, precision Swiss-instrument playground designed to make **how browser video and real-time vision AI actually hold together** completely explicit, inspectable, and breakable on your own GPU.

## Three Workspaces (`PIPELINE` | `PATCHER` | `STAGE`)

1. **`PIPELINE` (Lab 00 — Browser Video Architecture Reference):**
   - **Live Browser Hardware & Codec Audit:** Probes your actual browser on load for WebGPU (`timestamp-query`, `shader-f16`), WebCodecs HW decode/encode across **H.264, VP9, AV1, HEVC**, `MediaStreamTrackProcessor`, **WebRTC Encoded Transform (`RTCRtpScriptTransform`)**, `OffscreenCanvas`, `SharedArrayBuffer` (COOP/COEP), and OPFS.
   - **4-Memory-Domain Interactive Schematic:** Trace frames across `BITSTREAM` → `HW SURFACE` → `GPU VRAM` → `CPU HEAP (Trap)` across 5 filterable tracks (Container/WebCodecs, Camera/Track, WebRTC Encoded Transform, Zero-Copy WebGPU, Encode & Mux) with clickable Technical Spec Sheets, browser support matrices, failure modes, and idiomatic code snippets.
   - **Live Bus Bandwidth & Frame-Budget Calculator:** Compare `Zero-Copy (0 MB/s)` vs `NV12` vs `RGBA Canvas2D Readback` vs `FP32 CHW Tensor` at `720p / 1080p / 4K` × `30 / 60 / 120 fps`.
2. **`PATCHER` (Labs 01–05 + Multi-Model Cascade Workbench):**
   - **Typed GPU Node Graph:** Wire `Texture2D`, `VectorField`, `DepthField`, `MaskField`, `PointBuffer`, `BoxBuffer`, and `FeedbackField` live over a 120 fps WebGPU canvas.
   - **True 2-Stage Multi-Model Cascading (Lab 04):** `YOLOv8n / YOLO11n` object detector worker (`BoxBuffer`) drives a zero-copy WGSL GPU `ROI Crop` node (`roiCrop.wgsl`, `320×320 rgba8unorm`) rendered in a live Picture-in-Picture inset + selective refraction strictly inside the primary detected object.
   - **Wire X-Ray & Node Inspector:** Click any wire to inspect its GPU format, VRAM footprint, live Hz, transfer path, and readback warnings (`Del` or double-click disconnects). Every node provides **`Controls | Under the Hood | WGSL`** tabs to read the exact live compute/render shader.
   - **4 Staggered WebGPU ONNX Workers:** Depth Anything V2 Small (`224–518px`), YOLOv8n/YOLO11n, MODNet, and MoveNet SinglePose Lightning — measured at **120.0 fps locked (`p99 = 9.33 ms`, `σ = 0.48 ms`, `0` drops, `0.384 ms` full-span Fast GPU)** on Apple Silicon ([docs/spike-0-benchmarks.md](docs/spike-0-benchmarks.md)).
3. **`STAGE` (`Tab`):** Zero-chrome fullscreen 120 fps WebGPU output.

## Quickstart

```bash
npm install
npm run dev
```

Open `http://localhost:5173` in Chrome/Edge (WebGPU enabled).

### Shortcuts
- `Tab`: Toggle `PATCHER` ↔ `STAGE`
- `H`: Collapse/expand right inspector sidebar
- `1`–`0`: Switch stage visual/debug modes
- `Space`: Pause / resume motion
- `Del` / `Backspace` or double-click wire: Disconnect selected wire
- `Esc`: Exit solo node peek / clear wire selection

---

*Kinoform — phase-only diffractive optical element (Lesem, Hirsch & Jordan, IBM 1969): shaping light via phase, not amplitude.*
