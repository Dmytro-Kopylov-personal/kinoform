# Kinoform

Browser-native, Cables.gl-inspired **real-time Video AI & WGSL shader patcher** where neural vision models act as **modular GPU signal fields** (`DepthField`, `MaskField`, `VectorField`, `PointBuffer`, `FeedbackField`) driving 60–120 fps shaders.

## Architecture

- **Visual Node Patcher (`Tab` to toggle):**
  - Drag nodes, wire color-coded typed GPU ports, solo-peek any node's live field, and switch between 4 built-in presets (*Optical Glass*, *Ghost Trails*, *Pose Dipole*, *Full 3-Model Studio*).
  - Live per-node telemetry pills updated at 8 Hz (zero impact on 120 fps GPU pacing) and **pulsing red CPU-readback wires** whenever a node switches to `naive-cpu`.
  - Shareable URL hashes (`#patch=...`) and JSON import/export.
- **Fast Lane (60–120 fps, `<0.4 ms` GPU on Apple Silicon):**
  - Zero-copy `GPUExternalTexture` video ingest (or procedural GPU synth), 3-level coarse-to-fine pyramidal Lucas-Kanade optical flow, dual flow accumulators for lag-compensated depth/mask projection, flow-advected HDR feedback trails, and 10 WGSL render/debug views (`1`–`0`).
- **Slow Lanes (Staggered Dedicated WebGPU Web Workers):**
  - **Depth Anything V2 Small** (`DepthField`, selectable `224`–`518px`, `Worker Isolated` / `Zero-Copy Main` / `Naive CPU`)
  - **MODNet** (`MaskField`, foreground portrait matting)
  - **MoveNet SinglePose Lightning** (`PointBuffer`, 17 One-Euro velocity-smoothed COCO keypoints)

Measured on Apple Silicon ProMotion 120 Hz with all 3 models running concurrently on live webcam: **120.0 fps locked (`p99 = 9.33 ms`, `σ = 0.48 ms`, `0` drops, `0.384 ms` full-span Fast GPU)** — see [docs/spike-0-benchmarks.md](docs/spike-0-benchmarks.md).

## Quickstart

```bash
npm install
npm run dev
```

Open `http://localhost:5173` in Chrome/Edge (WebGPU enabled).

### Shortcuts
- `Tab`: Toggle visual patcher overlay (`Patcher` ↔ `Stage Only`)
- `H`: Collapse/expand inspector sidebar
- `1`–`0`: Switch stage visual/debug modes (`Refract`, `Contours`, `Kaleido`, `Depth`, `Flow`, `Source`, `Split`, `Trails`, `PoseField`, `Mask`)
- `Space`: Pause / resume motion
- `Esc`: Exit solo node peek
