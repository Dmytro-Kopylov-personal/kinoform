# Kinoform Architecture & Systems Reference

This directory contains the complete low-level engineering documentation for **Kinoform** — covering the dual-lane WebGPU/ONNX engine, the topological render-graph compiler and transient texture pool, every WGSL shader pass and GPU simulation, the cross-domain scalar modulation bus, true 2-stage ROI neural cascading, and the WebCodecs + ISO BMFF (`+faststart`) MP4 export pipeline.

---

## Documentation Index

| Document | Scope |
|---|---|
| [01 — Dual-Lane Engine & Profiling](01-dual-lane-engine.md) | `KinoformPipeline`, `GPUExternalTexture` zero-copy ingest, 3-level luminance pyramid, pyramidal optical flow, dual-accumulator temporal warp math, staggered 4-worker ONNX dispatch, `dispatchEpoch` invalidation, and 256-byte aligned `GPUQuerySet` ring profiling. |
| [02 — Render-Graph Compiler & Custom WGSL](02-render-graph-compiler.md) | Typed 8-port / 18-node graph schema, JSON/URL sanitization, backward reachability, Kahn topological sort, linear-scan transient `GPUTexture` slot aliasing, uniform buffer hazard avoidance, and async hot-compiled `CustomWGSL` pipeline cache with last-good fallback. |
| [03 — Shader Layers & GPU Simulations](03-shader-layers-and-simulations.md) | Exact math, uniform struct layouts, bind groups, and workgroup dispatches for `shaderEffect.wgsl` (8 modes), `blendCompositor.wgsl` (6 modes), `fieldRemap.wgsl`, `particles.wgsl` (65,536 particles), `fluidSim.wgsl` (Navier-Stokes + Gray-Scott), `fresnelOptics.wgsl` (Lesem 1969 complex Fresnel diffraction), and `contactSheet.wgsl`. |
| [04 — Scalar Modulation Bus & Bindings](04-modulation-bus-and-bindings.md) | `SignalModulationBus`, 16×16 GPU parallel tree reduction (`fieldReduce.wgsl`), non-blocking 16-byte `MAP_READ` ring buffer, MoveNet joint kinematics, YOLO area tracking, Web Audio FFT bands, LFO, EMA smoothing, and `mod` / `modTarget` parameter binding. |
| [05 — WebCodecs MP4 Muxer & ROI Cascade](05-webcodecs-mp4-and-roi-cascade.md) | True 2-stage `YOLO → roiCrop.wgsl → Depth/Pose` cascade, WebCodecs `VideoEncoder` hardware encoding under queue backpressure, and byte-level pure-TypeScript `+faststart` ISO BMFF (`ftyp`/`moov`/`stbl`/`avcC`/`mdat`) muxer specification. |
| [Spike 0 Benchmarks](../spike-0-benchmarks.md) | `GPUQuerySet` instrumentation audit and verified 120 Hz Apple Silicon telemetry captures. |

---

## High-Level System Architecture

```mermaid
flowchart LR
  subgraph Ingest["1. Zero-Copy Frame Ingest (60–120 Hz)"]
    SRC["VideoSourceManager\n(Webcam / File / Synth)"]
    EXT["GPUExternalTexture\n(Single JS Turn)"]
    FRAME["frameTex\n960×540 rgba8unorm"]
    SRC --> EXT --> FRAME
  end

  subgraph FastCore["2. Fast-Lane Motion & Alignment (Pure WGSL)"]
    PYR["3-Level Luma Pyramid\n256×144 → 128×72 → 64×36"]
    FLOW["Pyramidal Optical Flow\n(opticalFlow.wgsl)"]
    ACCUM["Dual Flow Accumulators\ninFlight + sinceAnchor"]
    WARP["Depth & Mask Temporal Warp\n(warpDepth.wgsl)"]
    ROI["GPU ROI Crop\n320×320 (roiCrop.wgsl)"]
    FRAME --> PYR --> FLOW --> ACCUM --> WARP
    FRAME --> ROI
  end

  subgraph SlowLane["3. Async Slow Lane (4 Isolated ES Workers)"]
    DEPTH["Depth Anything V2 Small\n224–518px · WebGPU EP"]
    MASK["MODNet Matting\n256–512px · WebGPU EP"]
    POSE["MoveNet Lightning\n192px → 272 B PointBuffer"]
    YOLO["YOLOv8n / YOLO11n\n640px → 256 B BoxBuffer"]
  end

  subgraph ComposableDAG["4. Topological Render-Graph Executor (RenderGraphExecutor)"]
    SIG["SignalModulationBus\n16B GPU Reduce + Pose + Audio FFT"]
    POOL["Transient rgba16float Pool\n(Lifetime Slot Aliasing)"]
    FX["Shader Layers / Blend / FieldRemap\nCustomWGSL (Hot-Compiled)"]
    SIMS["Stateful GPU Sims\n65k Particles · Navier-Stokes · Fresnel"]
    PRESENT["Output Stage / 6-Tile Contact Sheet\n(contactSheet.wgsl / render.wgsl)"]
    MP4["WebCodecs VideoEncoder\n+faststart ISO BMFF .mp4"]
  end

  FRAME -. "cadence % N" .-> DEPTH
  FRAME -. "(N+1) % M" .-> MASK
  FRAME -. "(N+2) % P" .-> POSE
  FRAME -. "(N+3) % D" .-> YOLO
  ROI -. "2-Stage Cascade" .-> DEPTH
  ROI -. "2-Stage Cascade" .-> POSE

  YOLO -->|"256 B BoxBuffer"| ROI
  DEPTH -->|"Transferable / GPU Buf"| WARP
  MASK -->|"Transferable"| WARP
  FLOW --> SIG
  WARP --> SIG
  POSE --> SIG
  YOLO --> SIG

  FRAME --> FX
  WARP --> FX
  SIG -->|"Scalar mod"| FX
  SIG -->|"Scalar mod"| SIMS
  FX <--> POOL
  SIMS <--> POOL
  POOL --> PRESENT
  PRESENT --> MP4
```

---

## Complete GPU VRAM & Memory Budget

All allocations are created once at startup (or lazily on first activation of a simulation node) and reused every frame — **zero per-frame `createTexture()` or `createBuffer()` allocations** occur on the fast lane.

| Resource Group | Dimensions / Count | Format / Layout | VRAM Footprint | Lifecycle |
|---|---|---|---|---|
| `frameTex` | `960 × 540` | `rgba8unorm` (4 B/px) | `2.07 MB` | Persistent |
| `synthDepthTex` | `960 × 540` | `rgba16float` (8 B/px) | `4.15 MB` | Persistent |
| Luminance Pyramid (`L0`, `L1`, `L2` × 2 ping-pong) | `256×144`, `128×72`, `64×36` | `rgba16float` | `0.77 MB` | Persistent |
| Optical Flow (`L2`, `L1`, `L0 × 2`) + 3 Dual Accumulators (`× 2`) | `256×144` base | `rgba16float` | `2.45 MB` | Persistent |
| Depth Fields (`raw`, `anchor`, `display × 2`) | `320 × 180` | `rgba16float` | `1.84 MB` | Persistent |
| Mask Fields (`anchor`, `display × 2`) | `320 × 180` | `rgba16float` | `1.38 MB` | Persistent |
| Feedback Trails (`× 2` ping-pong) | `480 × 270` | `rgba16float` | `2.07 MB` | Persistent |
| GPU ROI Crop (`roiTex`) | `320 × 320` | `rgba8unorm` | `0.41 MB` | Persistent |
| ML Staging Buffers (`modelInputBuf`, `uploadDepthBuf`, `uploadMaskBuf`) | `518²×12 B`, `518²×4 B`, `512²×4 B` | `f32` storage | `5.34 MB` | Persistent |
| Storage Buffers (`posePointsBuf`, `boxesBuf`, `boundsBuf`, `statsBuf`) | `272 B`, `256 B`, `16 B`, `16 B` | `vec4<f32>` storage | `< 1 KB` | Persistent |
| `GpuPassTimer` (`3 slots × 32 queries`, resolve + 3 readbacks) | `96 × u64` | `256 B` stride | `1.5 KB` | Persistent |
| **Transient `Texture2D` Pool (aliased)** | `960 × 540 × K` (`K ≈ 2–4`) | `rgba16float` | `4.15 MB × K` | Lazy / Aliased |
| **Transient `DepthField` Pool (aliased)** | `320 × 180 × M` (`M ≈ 1–2`) | `rgba16float` | `0.46 MB × M` | Lazy / Aliased |
| **GPU Particle Simulation (`particleSim`)** | `65,536 × 32 B` + `2 × 960×540` | Storage + `rgba16float` | `10.39 MB` | Lazy (on use) |
| **Eulerian Fluid / RD (`fluidSim`)** | `9 × 384×216` ping-pong | `rgba16float` | `5.97 MB` | Lazy (on use) |
| **Fresnel Wave-Optics (`fresnelOptics`)** | `2 × 480×270` (`Re`, `Im`) | `rgba16float` | `2.07 MB` | Lazy (on use) |

Typical active Workbench session total VRAM (excluding ONNX Runtime worker weights): **`~30–48 MB`**, well inside mobile and integrated-GPU budgets.

---

## Source-to-Subsystem Ownership Map

| Directory / File | Responsibility |
|---|---|
| [`src/gpu/device.ts`](../../src/gpu/device.ts) | Non-fatal WebGPU adapter/device acquisition (`timestamp-query`, `shader-f16` optional negotiation). |
| [`src/gpu/timers.ts`](../../src/gpu/timers.ts) | 3-slot × 32-query non-blocking `GPUQuerySet` ring supporting full fast-lane span + 15 per-node pass intervals. |
| [`src/gpu/pipeline.ts`](../../src/gpu/pipeline.ts) | Master frame coordinator: ingest, pyramid, optical flow, temporal catch-up, 4 async ONNX workers, ROI cascade, render graph dispatch, and MP4 frame tap. |
| [`src/gpu/renderGraph.ts`](../../src/gpu/renderGraph.ts) | Topological pass executor, transient `GPUTexture` pool, hot-compiled `CustomWGSL` cache, stateful simulations, and Contact Sheet presentation. |
| [`src/gpu/signalBus.ts`](../../src/gpu/signalBus.ts) | Cross-domain `Scalar` modulation bus (`fieldReduce.wgsl`, MoveNet, YOLO, Web Audio FFT, LFO, EMA/remap). |
| [`src/graph/schema.ts`](../../src/graph/schema.ts) | Authoritative catalog of 8 port types & 18 node kinds, cycle-free edge validation, strict param clamping, JSON & URL-hash serialization. |
| [`src/graph/compiler.ts`](../../src/graph/compiler.ts) | Backward sink reachability, Kahn topological sort, interval slot aliasing, ROI cascade detection, and Contact Sheet tile planning. |
| [`src/graph/presets.ts`](../../src/graph/presets.ts) | 11 curated Workbench presets spanning classic multi-model, stacked shaders, 65k particles, Navier-Stokes fluid, Fresnel kinoform, live WGSL, and 2-stage ROI→Depth + MP4 export. |
| [`src/media/mp4Muxer.ts`](../../src/media/mp4Muxer.ts) | Pure-TypeScript two-pass `+faststart` ISO BMFF MP4 muxer (`ftyp` → `moov` → `mdat`). |
| [`src/media/mp4Recorder.ts`](../../src/media/mp4Recorder.ts) | Hardware WebCodecs `VideoEncoder` recorder with queue backpressure and deterministic `VideoFrame.close()`. |
| [`src/shaders/*.wgsl`](../../src/shaders) | 22 raw WGSL compute & render shaders (14 core fast-lane + 8 composable/simulation/reduction shaders) plus `customWgslTemplate.ts`. |
