# 01 — Dual-Lane Engine, Temporal Alignment & GPU Profiling

This document specifies the runtime execution model of [`KinoformPipeline`](../../src/gpu/pipeline.ts) and [`GpuPassTimer`](../../src/gpu/timers.ts).

---

## 1. The Core Scheduling Problem

Modern displays refresh every **8.33 ms** (120 Hz) or **16.67 ms** (60 Hz), whereas a high-accuracy Vision Transformer (Depth Anything V2 Small at `392 px` = 784 patch tokens) requires **30–55 ms** of GPU compute. Running inference inline with `requestAnimationFrame` drops display throughput to ~18–25 fps and introduces severe frame-time jitter.

Kinoform decouples execution into two asynchronous lanes:

1. **Fast Lane (60–120 Hz, `~0.38 ms` GPU):** Pure WebGPU compute and render passes running every VSync on the main `GPUDevice`. Never blocks on CPU readbacks (`0` main-thread `mapAsync` stalls).
2. **Slow Lane (10–30 Hz async):** Four dedicated ES-module Web Workers (`depthWorker`, `maskWorker`, `poseWorker`, `detectWorker`), each running `onnxruntime-web` (`1.31.1`) with `numThreads = 1` and its own isolated WebGPU Execution Provider (`GPUDevice`) or WASM fallback.

---

## 2. Single-Turn Zero-Copy Frame Ingest

When a webcam or `<video>` file is active, `KinoformPipeline.step()` imports the hardware decoder surface directly into WebGPU via:

```ts
const extTex = device.importExternalTexture({ source: this.source.video });
```

### Critical Spec Lifetime Constraint
Per the W3C WebGPU specification, a `GPUExternalTexture` created from an `HTMLVideoElement` **expires automatically at the end of the current JavaScript microtask/task turn** (and one created from a `VideoFrame` expires immediately when `frame.close()` is called). It cannot be cached across `await` or `requestAnimationFrame`, nor bound as a storage texture.

Kinoform immediately runs one compute pass ([`blitExternal.wgsl`](../../src/shaders/blitExternal.wgsl)) inside the same `GPUCommandEncoder` to persist the hardware YUV→RGB sampled image into `this.frameTex` (`960×540 rgba8unorm`). Every downstream fast-lane shader and composable render-graph pass reads `frameTex` with zero CPU heap copies.

---

## 3. Three-Level Pyramidal Optical Flow

To track sub-pixel and large-displacement motion at 120 Hz without running a neural optical-flow model (e.g., RAFT), Kinoform computes coarse-to-fine Lucas-Kanade optical flow in pure WGSL:

1. **Luminance Extraction (`extractLuma.wgsl`):** Converts `frameTex` (`960×540`) to Rec.709 luminance $I = 0.2126 R + 0.7152 G + 0.0722 B$ at `L0` (`256×144 rgba16float`, ping-ponged `[prev, curr]`).
2. **Gaussian Downsample (`pyramidDown.wgsl`):** Builds `L1` (`128×72`) and `L2` (`64×36`) for both current and previous frames.
3. **Coarse-to-Fine Refinement (`opticalFlow.wgsl`):**
   - Solves `L2` (`64×36`) from zero initial guess → `flowL2Tex`.
   - Upsamples `flowL2Tex` as prior warp into `L1` (`128×72`) → `flowL1Tex`.
   - Upsamples `flowL1Tex` into `L0` (`256×144`) → `flowL0[curr]` storing `(du, dv, speed, confidence)`.

At `256×144`, the entire 3-level pyramid + flow solve takes **`< 0.12 ms`** on integrated Apple Silicon GPUs.

---

## 4. The Time-Travel Bug & Dual-Accumulator Catch-Up

### Why Asynchronous Neural Outputs Snap Backward
Suppose a Depth Anything V2 job is dispatched at frame $t_0$ and completes 5 frames later at $t_5$:

- By frame $t_5$, the subject has moved by cumulative displacement $\Delta \mathbf{u}_{0 \to 5}$.
- Simply swapping in the newly arrived depth map $D(t_0)$ makes contours **jump backward in time** by 5 frames — the *"time-travel pop"*.

### Dual-Accumulator Solution (`accumulateFlow.wgsl` + `warpDepth.wgsl`)
Kinoform maintains **two independent ping-pong UV displacement accumulators** (`256×144 rgba16float`):

1. **`inFlightAccum` ($\mathbf{F}_{\text{flight}}$):**
   - Reset to $(0, 0)$ at the exact frame $t_0$ when a slow depth inference job is dispatched (`pendingInFlightReset = true`).
   - Composed every fast frame while the worker is busy via semi-Lagrangian backward composition:
     $$\mathbf{F}_{\text{flight}}^{(k)}(x) = \mathbf{f}_k(x) + \mathbf{F}_{\text{flight}}^{(k-1)}\!\big(x + \mathbf{f}_k(x)\big)$$
   - When the worker delivers $D(t_0)$ at frame $t_5$, `catchUpAnchor` warps $D(t_0)$ forward in a single GPU compute pass using $\mathbf{F}_{\text{flight}}$ to synthesize an up-to-date anchor $\hat{D}(t_5)$, then resets `sinceAnchorAccum` to $(0, 0)$.

2. **`sinceAnchorAccum` ($\mathbf{F}_{\text{anchor}}$):**
   - Accumulates optical flow from $t_5$ onward while waiting for the *next* depth arrival.
   - Every fast frame $t_{5+m}$, `projectDepth` backward-warps the caught-up anchor $\hat{D}(t_5)$ by $\mathbf{F}_{\text{anchor}}$ with temporal EMA blending (`displayDepth[curr]`) and finite-difference gradient extraction `(∂z/∂x, ∂z/∂y)` in channels `.gb`.

For `MODNet` foreground masks, Kinoform uses a single post-arrival accumulator (`maskSinceAnchorAccum` → `projectDepth` → `displayMask`) to smoothly advect arrived mattes between worker ticks.

---

## 5. Staggered Multi-Worker Dispatch & Race Hardening

To prevent all four neural models from triggering bitmap resize and worker submission on the same VSync, Kinoform staggers dispatches across distinct modulo offsets:

| Worker | Offset Condition | Guard Flags | Output Contract |
|---|---|---|---|
| **Depth Anything V2** | `frameCounter % depthCadence === 0` | `!depthDispatching && !isModelBusy` | `Float32Array` (`Transferable`) or zero-copy `GPUBuffer` |
| **MODNet Matte** | `(frameCounter + 1) % maskCadence === 0` | `!maskDispatching && !maskClient.isBusy` | `Float32Array` (`Transferable`) |
| **MoveNet Pose** | `(frameCounter + 2) % poseCadence === 0` | `!poseDispatching && !poseClient.isBusy` | `Float32Array(68)` → `272 B` `posePointsBuf` |
| **YOLOv8n / YOLO11n** | `(frameCounter + 3) % detectCadence === 0` | `!detectDispatching && !detectClient.isBusy` | `Float32Array(64)` → `256 B` `boxesBuf` |

### `dispatchEpoch` Stale-Result Invalidation
Whenever the user switches video sources, hot-swaps Depth I/O mode (`worker-isolated` ↔ `zero-copy` ↔ `naive-cpu`), or resets the pipeline, `invalidateInFlight()` increments `this.dispatchEpoch`. Any async `createImageBitmap` or worker promise resolving with `epoch !== this.dispatchEpoch` immediately disposes its bitmap/tensor and discards the stale result, preventing cross-source visual ghosts or disposed-buffer faults.

---

## 6. Per-Node Non-Blocking `GPUQuerySet` Ring Profiler

[`src/gpu/timers.ts`](../../src/gpu/timers.ts) implements a lock-free 3-slot timestamp ring buffer when the adapter exposes `timestamp-query`:

### Ring Slot Memory Layout (`256 bytes / slot`)
WebGPU mandates that `encoder.resolveQuerySet(..., destinationOffset)` be a multiple of **256 bytes**. By allocating exactly **32 `u64` timestamps per slot** (`32 × 8 = 256 bytes`), every ring slot aligns naturally with zero wasted padding:

```text
Slot s (base = s * 32, resolve byte offset = s * 256):
  [base + 0]       -> Fast-Lane Begin (attached to first ingest/synth compute pass)
  [base + 1]       -> Fast-Lane End   (attached to final swapchain render pass)
  [base + 2 + 2k]  -> Composable Pass k Begin  (k = 0..14)
  [base + 3 + 2k]  -> Composable Pass k End    (k = 0..14)
```

### Non-Blocking Readback Protocol
1. `beginSlot()` checks `inFlight[slot]`. If the GPU readback from 3 frames ago hasn't finished mapping yet, the frame skips timing cleanly (`slot = -1`) instead of stalling.
2. During pass encoding, each composable node calls `timerSession.allocatePass(pass.nodeId)`, claiming the next `(begin, end)` timestamp pair and recording `passNames.push(nodeId)`.
3. Before `device.queue.submit()`, `resolve(encoder, session)` resolves `2 + passNames.length * 2` queries into `resolveBuf` and copies them into `readbackBufs[slot]` (`MAP_READ`).
4. After `submit()`, `scheduleRead(session)` calls `mapAsync(GPUMapMode.READ)` asynchronously, converts nanosecond deltas (`BigUint64Array`) into EMA-smoothed milliseconds (`0.8 * prev + 0.2 * curr`), updates `latestNodeMs`, unmaps, and clears `inFlight[slot]`.
