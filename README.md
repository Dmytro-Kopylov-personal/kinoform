# Kinoform

An interactive guide and WebGPU workbench for browser video pipelines and local neural vision models.

**Live site:** [dmytro-kopylov-personal.github.io/kinoform](https://dmytro-kopylov-personal.github.io/kinoform/) · **Standalone API Micro-Programs:** [/examples/](https://dmytro-kopylov-personal.github.io/kinoform/examples/)

It covers container parsing, hardware decode, zero-copy GPU textures, asynchronous ONNX WebGPU workers, optical-flow temporal warping, and multi-model VRAM cascades—both as a 10-chapter interactive monograph and as a live node graph you can rewire and benchmark directly in the browser.

*Named after the [kinoform](https://doi.org/10.1147/rd.132.0150) (Lesem, Hirsch & Jordan, IBM Journal of Research and Development, 1969): a diffractive optical element that shapes light purely by modulating phase.*

---

## Workspaces

Kinoform is organized into four views in the top navigation bar:

| View | Purpose |
|---|---|
| **`STORY`** *(default)* | A 10-chapter interactive monograph split into **Part I** (universal browser video foundations with 7 Canvas2D micro-simulations, architectural plates, and runnable TypeScript/WGSL code tabs) and **Part II** (applied WebGPU case study with live embedded neural stages). |
| **`REFERENCE`** | Interactive 12-stage browser video pipeline blueprint across four memory domains (`Bitstream → HW Surface → GPU VRAM → CPU Heap`), paired with a live hardware/codec capability probe and a bus-bandwidth calculator. |
| **`WORKBENCH`** | Topological visual node patcher (`Texture2D`, `VectorField`, `DepthField`, `MaskField`, `PointBuffer`, `BoxBuffer`, `FeedbackField`, `Scalar`) with stackable shader layers, live-editable Custom WGSL, GPU simulations, signal modulation, Wire X-Ray, 6-tile Contact Sheet (`C`), WebCodecs MP4 export, guided Labs (`00`–`07`), URL/JSON sharing, and a 5-second `GPUQuerySet` benchmark recorder. |
| **`STAGE`** | Fullscreen view of the live WebGPU output (`Tab` from Workbench). |

---

## The Monograph (`STORY`)

### Part I — The Browser Video Machine
Universal mechanics of browser video, runnable in any modern browser (no WebGPU required):

1. **A Frame Is Not an Image** — ISO BMFF boxes (`ftyp`, `moov`, `stbl`, `mdat`, `+faststart`), `AVCC` vs. `Annex B`, GOP dependencies, `IDR` seeks, NV12/I420 chroma subsampling, and `VideoDecoder`.
2. **Time, Clocks & Audio/Video Sync** — Audio hardware clock as master, PTS vs. DTS, jitter buffers, and `requestVideoFrameCallback`.
3. **Threads, Workers & Moving Bytes Across Boundaries** — Structured clone vs. zero-copy `Transferable` ownership, `OffscreenCanvas`, and `SharedArrayBuffer` / `COOP`+`COEP`.
4. **How the Browser Talks to Your GPU** — `GPUExternalTexture` zero-copy import, `blitExternal.wgsl` persistence, texture vs. storage buffer formats, and the readback tax.
5. **Encoding, Recording & Shipping Video Back Out** — `MediaRecorder` vs. `VideoEncoder`, `RTCRtpScriptTransform`, and muxing back to MP4/WebM.

### Part II — 47 Milliseconds Inside an 8-Millisecond Window
Live WebGPU stages running directly inside the page:

6. **Putting Dual-Lane Inference to the Test** — Decoupling display refresh (60–120 Hz) from asynchronous neural inference, and measuring the `O(N²)` Vision Transformer attention wall (`224 px` → `518 px`).
7. **The Time-Travel Bug** — Why stale neural outputs snap backward on arrival, and how dual-accumulator pyramidal optical flow (`inFlightAccumFlow` + `sinceAnchorFlow`) warps depth forward to the live frame.
8. **Shaping Light With Phase** — Driving refractive dispersion, topographic contours, and flow-advected feedback trails from continuous neural fields.
9. **Cascading Models Without Leaving VRAM** — Feeding a 256-byte `BoxBuffer` from YOLOv8n directly into `roiCrop.wgsl` (`320×320 rgba8unorm`) without touching a 2D canvas.
10. **Open the Cabinet** — Transition into the full node Workbench, presets, and repeatable 5-second jitter benchmarks.

---

## Architecture

To hold locked display refresh rates while running multi-tens-of-milliseconds neural models, Kinoform splits execution into two asynchronous lanes:

```text
  Video / Webcam / Synth
          │
          ▼  GPUExternalTexture (zero-copy, single JS turn)
   ┌────────────────────────────────────────────────────────────┐
   │  FAST LANE · 60–120 Hz · Pure WebGPU / WGSL (~0.38 ms GPU) │
   │  blitExternal → luma pyramid → 3-level opticalFlow         │
   │  → dual flow accumulators → warpDepth → ROI crop           │
   │  → Topological RenderGraphExecutor (aliased rgba16float)   │
   │    [Shader Layers · Blend · CustomWGSL · 65k Particles ·   │
   │     Navier-Stokes Fluid · Fresnel Kinoform · Signal Bus]   │
   │  → Output Stage / 6-Tile Contact Sheet → WebCodecs MP4     │
   └─────────────────────────┬────────────────────────▲─────────┘
                             │ cadence-gated / ROI    │ Transferable / GPU buffer
                             ▼                        │
   ┌────────────────────────────────────────────────────────────┐
   │  SLOW LANE · Async ONNX Runtime Web (WebGPU EP in Workers) │
   │  Depth Anything V2 Small · MODNet · MoveNet · YOLOv8n      │
   └────────────────────────────────────────────────────────────┘
```

For full mathematical, memory-layout, and protocol documentation of every subsystem, see **[docs/architecture/README.md](docs/architecture/README.md)**.

### Models

Models are fetched on demand from Hugging Face (or loaded locally via drag-and-drop `.onnx`) and run in dedicated ES-module Web Workers (`onnxruntime-web` 1.31.1, `numThreads = 1`):

| Model | Field Type | Role |
|---|---|---|
| [**Depth Anything V2 Small**](https://huggingface.co/onnx-community/depth-anything-v2-small) (`fp16` ONNX) | `DepthField` (`rgba16float`, `320×180`) | Monocular depth (`224` / `252` / `280` / `336` / `392` / `518 px`); supports `worker-isolated`, `zero-copy` (main-thread IO binding), and `naive-cpu` (deliberate readback comparison). |
| [**MODNet**](https://huggingface.co/Xenova/modnet) | `MaskField` (`rgba16float`, `320×180`) | Foreground alpha matting (`256`–`512 px`). |
| [**MoveNet SinglePose Lightning**](https://huggingface.co/onnx-community/movenet-lightning-web) | `PointBuffer` (`272 B`) | 17-keypoint 2D body pose driving vector/particle fields. |
| [**YOLOv8n**](https://huggingface.co/Kalray/yolov8) (COCO) | `BoxBuffer` (`256 B`) | Up to 8 detections driving `roiCrop.wgsl` (`320×320` VRAM crop) and target-locked refraction. |

### Reference Telemetry

Verified 5-second capture on an Apple Silicon 120 Hz ProMotion display (`8.33 ms` frame budget) with live webcam running Depth Anything V2 (`392 px`, cadence 4) + MODNet + MoveNet concurrently (see [docs/spike-0-benchmarks.md](docs/spike-0-benchmarks.md)):

- **Display pacing:** `120.0 fps` (`p50 = 8.33 ms`, `p95 = 9.25 ms`, `p99 = 9.33 ms`, `σ = 0.48 ms`, `0` dropped frames)
- **Fast-lane GPU (`GPUQuerySet`):** `0.384 ms` mean / `0.571 ms` p95, `0` main-thread readbacks
- **Slow-lane Depth (async):** `47.20 ms` mean (`15.0 Hz`)

---

## Getting Started

Requires Node.js 22+ (`volta` pins `22.23.5` in `package.json`).

```bash
npm install
npm run dev
```

Open `http://localhost:5173`.

### Scripts

| Command | Action |
|---|---|
| `npm run dev` | Start Vite dev server on port `5173` (with `COOP`/`COEP` headers enabled locally). |
| `npm run build` | Type-check (`tsc --noEmit`) and bundle static output to `dist/` (`base: './'`). |
| `npm run preview` | Preview the production build locally. |
| `npm run typecheck` | Run TypeScript checks without emitting files. |

### Browser Support & Hosting

- **Part I (`STORY` Ch 01–05) and `REFERENCE`:** Run in any modern desktop browser with Canvas2D; if WebGPU is unavailable, Kinoform degrades gracefully instead of blocking the page.
- **Part II live stages, `WORKBENCH`, and `STAGE`:** Require WebGPU (Chrome/Edge 113+, Safari 26+, or Firefox 141+ on Windows / 147+ on macOS). Hardware `GPUQuerySet` GPU timing requires `timestamp-query`.
- **Static hosting:** Workers run single-threaded (`numThreads = 1`), so production builds deploy cleanly to static hosts without requiring `COOP`/`COEP` response headers.

### Drag & Drop

Drop any of the following directly onto the window:

- `.onnx` — Load a local Depth ONNX model without network fetches.
- `.json` — Import an exported Workbench patch graph.
- `video/*` — Use a local video file as the live pipeline source.

---

## Workbench Shortcuts

Active in `WORKBENCH` and `STAGE` modes:

| Key | Action |
|---|---|
| `Tab` | Toggle `WORKBENCH` ↔ `STAGE` |
| `H` | Collapse / expand right inspector sidebar *(Workbench)* |
| `C` | Toggle live 6-tile GPU Contact Sheet (`Frame \| Flow \| Depth \| Mask \| Layers`) |
| `B` | Bypass / re-enable selected shader or simulation node (`0` GPU passes when bypassed) |
| `Cmd/Ctrl + Z` / `Shift + Z` | Undo / redo Workbench graph edits (40-step history) |
| `←` / `→` | Step frame-by-frame through a dropped `.mp4` via WebCodecs `VideoDecoder` (exact IDR rewind + PTS) |
| `1`–`0` | Switch classic stage render mode (`1` Refract, `2` Contours, `3` Kaleido, `4` Depth, `5` Flow, `6` Source, `7` Split, `8` Trails, `9` Pose, `0` Mask) |
| `Space` | Pause / resume video source |
| `Del` / `Backspace` | Disconnect selected wire (or double-click a wire) |
| `Esc` | Exit solo node peek / clear wire selection |

### URL Deep Links
Jump directly to any workspace, chapter, or preset:
- `#story-ch1` … `#story-ch10-cabinet` — Specific Monograph chapter
- `#reference` — 12-Stage Browser Video Pipeline Reference
- `#preset=layered-optics`, `#preset=fresnel-kinoform`, `#preset=particle-wake`, `#preset=navier-stokes-fluid`, `#preset=custom-wgsl-lab`, `#preset=roi-depth-mp4` — Direct Workbench preset
- `#patch=<base64url>` — Full serialized custom graph (including Custom WGSL code)

---

## Repository Layout

```text
src/
├── main.ts            App bootstrap, workspace routing, rAF loop, telemetry HUD
├── types.ts           Shared pipeline, render-graph, signal bus, and recorder types
├── story/             10-chapter monograph (storyView.ts, story.css) + 7 Canvas2D sims (sim*.ts)
├── lab0/              12-stage browser video blueprint, live browser probe, bandwidth calc
├── gpu/               WebGPU device, KinoformPipeline, RenderGraphExecutor, SignalBus, per-pass timers
├── shaders/           22 raw WGSL shaders (opticalFlow, shaderEffect, particles, fluidSim, fresnelOptics, ...)
├── ml/                Main-thread DepthEngine + 4 dedicated ONNX WebGPU workers & clients
├── graph/             8-port/18-node schema, Kahn topological compiler, slot aliasing, 11 presets
├── labs/              Guided Labs 00–07 definitions, node docs, and Wire X-Ray metadata
├── media/             VideoSourceManager, WebCodecs MP4 demuxer/stepper, VideoEncoder & +faststart MP4 muxer
└── ui/                PatchCanvas node editor, NodeInspector (with live WGSL editor), workbench styles
public/
├── og-card.svg        Social preview card
└── examples/          7 zero-build standalone HTML/JS micro-programs (ISO BMFF, WebCodecs, WebGPU, Workers)
scripts/
└── smoke-test.mjs     Headless Chromium Playwright smoke test (run in .github/workflows/ci.yml)
docs/
├── architecture/      Deep-dive specs for dual-lane engine, render graph, shaders, signal bus & MP4 muxer
└── spike-0-benchmarks.md   GPUQuerySet instrumentation audit & recorded runs
```

---

## References

- **Browser Video & GPU Specs:** [W3C WebCodecs](https://www.w3.org/TR/webcodecs/) · [WebCodecs Codec Registry](https://www.w3.org/TR/webcodecs-codec-registry/) · [W3C WebGPU](https://www.w3.org/TR/webgpu/) · [WGSL](https://www.w3.org/TR/WGSL/) · [MDN `GPUExternalTexture`](https://developer.mozilla.org/en-US/docs/Web/API/GPUExternalTexture) · [MDN `requestVideoFrameCallback`](https://developer.mozilla.org/en-US/docs/Web/API/HTMLVideoElement/requestVideoFrameCallback) · [MDN `RTCRtpScriptTransform`](https://developer.mozilla.org/en-US/docs/Web/API/RTCRtpScriptTransform) · [ISO/IEC 14496-12 (ISO BMFF)](https://www.iso.org/standard/83102.html)
- **Container Tooling & Runtime:** [MP4Box.js](https://github.com/gpac/mp4box.js) · [mp4-muxer](https://github.com/Vanilagy/mp4-muxer) · [ONNX Runtime Web (WebGPU EP)](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html)
- **Papers:** [Lesem, Hirsch & Jordan (1969) — *The Kinoform*](https://doi.org/10.1147/rd.132.0150) · [Depth Anything V2 (Yang et al., 2024)](https://arxiv.org/abs/2406.09414) · [MODNet (Ke et al., AAAI 2022)](https://arxiv.org/abs/2011.11961) · [MoveNet (TensorFlow)](https://blog.tensorflow.org/2021/05/next-generation-pose-detection-with-movenet-and-tensorflowjs.html) · [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/)

## License

[MIT](LICENSE)
