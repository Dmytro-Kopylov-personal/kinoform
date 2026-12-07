# Kinoform — Spike 0 Benchmarks & Instrumentation Notes

Date: 2026-12-07
Model: `onnx-community/depth-anything-v2-small` (`fp16` ONNX via `onnxruntime-web/webgpu`)
Display: Apple Silicon ProMotion 120 Hz (`8.33 ms` frame budget)

## Instrumentation Audit

- **Initial capture (`9330adb`):** `fastLaneGpuMs` reported `0.034 ms` because `GPUQuerySet` `timestampWrites` were only attached to the first compute pass (`blitExternal`), omitting luminance pyramid, 3-level optical flow, accumulators, depth warp, and final render.
- **Fixed instrument:** `firstPassWrites` records `beginningOfPassWriteIndex` on the first compute pass (`blitExternal` / `synth`), and `finalPassWrites` records `endOfPassWriteIndex` on the final `renderPass`, capturing the full fast-lane GPU execution span.
- **Caveat on `avgReadbacksPerFrame`:** Counts main-thread blocking readbacks (`0` in `worker-isolated` and `zero-copy`, `2` in `naive-cpu`). In `worker-isolated` mode, the off-main-thread Worker still reads `252×252` pixels on its own `OffscreenCanvas` and transfers a normalized `Float32Array` back via `Transferable` — off the 120 Hz critical path.

## Recorded Runs

| Config | Source | ViT Size | Cadence | Active Models | Display p50 / p95 / p99 | Jitter σ | Drops | Fast GPU (mean / p95) | Slow Depth (mean / p95 / Hz) |
|---|---|---:|---:|---|---|---:|---:|---|---|
| `worker-isolated` *(pre-timer-fix)* | webcam | 252px | 2 | Depth | 8.33 / 9.28 / 9.33 ms | 0.50 ms | 0 | _(blit-only 0.034 ms)_ | 14.97 / 16.70 ms (~51.5 Hz) |
| `worker-isolated` | webcam | 392px | 4 | **Depth + MODNet + MoveNet** | **8.33 / 9.25 / 9.33 ms** | **0.48 ms** | **0** | **0.384 / 0.571 ms** | **47.20 / 54.27 ms (15.0 Hz)** |
| `zero-copy` (main) | webcam | 252px | 2 | Depth | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| `naive-cpu` (main) | webcam | 252px | 2 | Depth | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| `worker-isolated` | webcam | 518px | 4 | Depth | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

## How to Run the A/B Matrix

1. Open `http://localhost:5173`, switch to **Webcam**, load **Depth Anything V2 Small (fp16)**.
2. For each row above, select **IO path**, **ViT Size**, and **Cadence**, let it settle ~2 seconds, click **Bench 5s**, then **Export JSON** (or paste the JSON summary here to append to this table).
