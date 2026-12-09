# 04 — Cross-Domain Scalar Modulation Bus & Parameter Bindings

This document specifies Kinoform's real-time control-signal architecture ([`src/gpu/signalBus.ts`](../../src/gpu/signalBus.ts) and [`src/shaders/fieldReduce.wgsl`](../../src/shaders/fieldReduce.wgsl)).

---

## 1. Design Goal: Closing the Loop Between Vision & Shaders

Classic image graphs only connect raster textures to raster textures (`Texture2D → Texture2D`). In Kinoform, any neural or optical-flow field can also be reduced into a smooth `Scalar` control signal and wired into any downstream node's **`mod`** input port to drive numeric shader parameters continuously at 60–120 Hz — **without introducing synchronous GPU readback stalls**.

---

## 2. Zero-Stall GPU Parallel Tree Reduction (`fieldReduce.wgsl`)

Extracting global statistics (`flowEnergy`, `depthCentroid`) from GPU textures naively via `copyTextureToBuffer` on a full texture would read back hundreds of kilobytes per frame. Instead, Kinoform reduces both fields on GPU down to **16 bytes (`vec4<f32>`)** before touching the PCIe/unified memory bus:

1. **Stratified Sampling:** A single compute workgroup of `@workgroup_size(16, 16)` (`256` threads) samples `flowTex` and `depthTex` at normalized coordinates `uv = (lid.xy + 0.5) / 16.0`.
2. **Workgroup Shared Memory Reduction:** Four `var<workgroup> array<f32, 256>` arrays perform an 8-stage parallel binary tree reduction (`stride = 128, 64, 32, 16, 8, 4, 2, 1`) synchronized by `workgroupBarrier()`.
3. **16-Byte Output:** Thread `0` writes:
   ```wgsl
   outStats = vec4<f32>(
     meanFlowSpeed,   // sum / 256
     maxFlowSpeed,    // peak local speed
     meanDepth,       // mean scene depth [0..1]
     nearestDepth     // max (closest) depth [0..1]
   );
   ```
4. **3-Slot Non-Blocking `MAP_READ` Ring Buffer:** `SignalModulationBus.encodeReduction()` copies those 16 bytes into `readbackBufs[slot]` only if `!inFlight[slot]`. After `device.queue.submit()`, `scheduleReductionRead()` maps the buffer asynchronously via `mapAsync(GPUMapMode.READ)` and updates `this.gpuStats` cleanly on resolution — **zero main-thread stalls, 16 bytes/frame**.

---

## 3. Six Supported Signal Sources

| `signalSource` | Domain | Extraction Formula (Normalized $r \in [0, 1]$) |
|---|---|---|
| `flowEnergy` | GPU Reduction | $\min(1,\; 1.35\,\bar{v}_{\text{flow}} + 0.25\,v_{\max})$ |
| `depthCentroid` | GPU Reduction | $\text{clamp}(0.65\,z_{\text{near}} + 0.35\,\bar{z},\; 0,\; 1)$ |
| `poseJoint` | Host (MoveNet) | For selected COCO joint $j \in [0..16]$ with confidence $> 0.2$: $\min(1,\; 5.0\,v_j + 0.45\,(1 - y_j))$ |
| `boxTracker` | Host (YOLOv8n) | For primary detection $B_0$: $\min(1,\; 1.45\,\sqrt{\text{area}(B_0)} \cdot \text{score}(B_0))$ |
| `audioFft` | Web Audio API | Mean normalized magnitude from 256-point `AnalyserNode` (`bass`: bins `1..7`, `mid`: `8..35`, `treble`: `36..95`) × `1.45` |
| `lfo` | Oscillator | $0.5 + 0.5\sin(2\pi\,f_{\text{LFO}}\,t)$ |

---

## 4. Remapping, EMA Smoothing & Parameter Binding

Each active `signalExtractor` node maps its raw normalized reading $r \in [0, 1]$ through linear range scaling and exponential moving average (EMA) filtering:

$$y_{\text{target}} = y_{\min} + r \cdot (y_{\max} - y_{\min})$$
$$y_t = y_{t-1} + \alpha \cdot (y_{\text{target}} - y_{t-1}), \qquad \alpha = \text{smoothing} \in [0.02, 1.0]$$

### Target Resolution in `RenderGraphExecutor`
Every modulatable node exposes:
- An optional `mod: Scalar` input port.
- A `modTarget` parameter selecting which numeric control receives the live value:

| Node Kind | Supported `modTarget` Parameters |
|---|---|
| `shaderEffect` | `strength`, `paramA`, `paramB` |
| `blendCompositor` | `mix`, `depthSplit` |
| `fieldRemap` | `gamma`, `lo`, `hi` |
| `customWgsl` | `u0`, `u1`, `u2`, `u3` (plus always exposed directly as `u.modVal`) |
| `particleSim` | `turbulence`, `flowForce`, `pointSize` |
| `fluidSim` | `forceGain`, `viscosity` |
| `fresnelOptics` | `propagation`, `phaseDepth`, `dispersion` |
| `feedbackTrail` | `decay` |
| `outputStage` | `intensity` |

During pass execution, `numParam(params, key, fallback, modTarget, modValue)` substitutes `modValue` in $O(1)$ whenever `modValue !== undefined && modTarget === key`, leaving all other sliders untouched.
