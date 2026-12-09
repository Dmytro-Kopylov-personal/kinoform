# 02 — Topological Render-Graph Compiler, Texture Pool & Live Custom WGSL

This document specifies Kinoform's visual graph schema ([`src/graph/schema.ts`](../../src/graph/schema.ts)), topological DAG compiler ([`src/graph/compiler.ts`](../../src/graph/compiler.ts)), and render-graph runtime ([`src/gpu/renderGraph.ts`](../../src/gpu/renderGraph.ts)).

---

## 1. Typed Port & Node System

Every wire in the Workbench enforces strict compile-time and interactive type checking (`canConnect` requires `outPort.type === inPort.type` and performs a DFS cycle check `isReachable(edges, toNode, fromNode)` before permitting any connection).

### Eight Port Types

| Port Type | Color Token | Backing GPU Representation |
|---|---|---|
| `Texture2D` | `#1f5673` | `960×540 rgba8unorm` (`frameTex`), `320×320 rgba8unorm` (`roiTex`), or `960×540 rgba16float` (transient pool) |
| `VectorField` | `#246850` | `256×144 rgba16float` (`du, dv, speed, confidence`) |
| `DepthField` | `#96601a` | `320×180 rgba16float` (`depth, ∂z/∂x, ∂z/∂y, confidence`) |
| `MaskField` | `#b6382b` | `320×180 rgba16float` (`alpha, edge, 0, confidence`) |
| `PointBuffer` | `#664478` | `272 B` storage buffer (`array<vec4<f32>, 17>`: `u, v, conf, speed`) |
| `BoxBuffer` | `#3d6b7c` | `256 B` storage buffer (`array<vec4<f32>, 16>`: 8 × `[rect, info]`) |
| `FeedbackField` | `#8c4a5c` | `480×270 rgba16float` ping-pong HDR wake |
| `Scalar` | `#b86f1c` | `f32` EMA-smoothed control signal (`SignalModulationBus` → pass uniform) |

### Serialization & Security Sanitization
Graphs serialize to JSON (`serializeGraph`) and Base64URL `#patch=...` hashes (`encodeGraphToHash`). On import (`deserializeGraph`), every untrusted payload is strictly validated:
- Hard ceilings: `MAX_GRAPH_JSON_CHARS = 131_072`, `MAX_HASH_CHARS = 65_536`, `MAX_NODES = 64`, `MAX_EDGES = 256`, `MAX_WGSL_CHARS = 16_384`.
- All numeric parameters are finite-checked and clamped to safe domain bounds; all enums (`effect`, `blendMode`, `signalSource`, `simMode`, `codec`, `ioMode`) are allowlist-checked; model URLs are restricted to `https://`, `http://`, `./`, or `/`.

---

## 2. Topological Compilation (`compilePatchGraph`)

Compilation executes in four deterministic stages on every graph edit:

### Stage A — Backward Sink Reachability
Starting from all active sink nodes (`outputStage` and `mp4Export`), a reverse DFS marks `activeNodeIds` and `activeEdgeIds`. Disconnected or dead subgraphs are pruned — they consume zero GPU compute passes and zero transient texture slots.

### Stage B — Kahn's Topological Sort
All active composable nodes (`shaderEffect`, `blendCompositor`, `fieldRemap`, `customWgsl`, `particleSim`, `fluidSim`, `fresnelOptics`) are sorted using **Kahn's algorithm**:
1. Compute `inDegree[n]` counting only active edges between composable nodes.
2. Seed `readyQueue` with all zero-in-degree nodes, sorted deterministically by `(node.x, node.id)`.
3. Pop the next ready node into `topoOrder`, decrement `inDegree` of outgoing neighbors, and re-sort any newly unblocked nodes.

Deterministic tie-breaking guarantees stable uniform buffer indices, stable Contact Sheet ordering, and zero pass-order flicker when moving unrelated nodes.

### Stage C — Linear-Scan Transient Texture Slot Aliasing
Instead of allocating one permanent `960×540 rgba16float` texture (`4.15 MB`) per shader node, `compilePatchGraph` performs **interval-based register allocation** over topological step indices:

1. For each pass $i \in [0, N-1]$, compute its liveness interval $[i, \text{lastConsumerStep}(i)]$, where $\text{lastConsumerStep}(i)$ is the maximum topological index of any downstream pass consuming pass $i$'s output (or $N$ if consumed directly by `outputStage`).
2. Maintain two independent slot availability tables (`texSlotFreeAt[]` for `Texture2D` passes, `fieldSlotFreeAt[]` for `DepthField` passes).
3. For pass $i$, scan for the first slot $s$ with `freeAt[s] < i`. If found, reuse slot $s$ and set `freeAt[s] = endStep`; otherwise allocate a new slot.

#### Worked Example — Layered Optical Stack (5 Composable Nodes)
```text
Step 0: fx-refract  -> interval [0, 2] -> Slot 0
Step 1: fx-sobel    -> interval [1, 3] -> Slot 1  (Slot 0 still live!)
Step 2: fx-dof      -> interval [2, 3] -> Slot 2  (Slot 0 freed after Step 2; Slot 1 still live)
Step 3: comp-1      -> interval [3, 4] -> Slot 0  (REUSES Slot 0 — last used at Step 2 < 3!)
Step 4: fx-grade    -> interval [4, 5] -> Slot 1  (REUSES Slot 1 — last used at Step 3 < 4!)
```
Result: **5 full-resolution HDR shader layers execute in only 3 aliased textures (`12.4 MB` instead of `20.7 MB`)**, and a 10-pass linear chain uses only **2 ping-pong textures (`8.3 MB`)**!

#### Contact Sheet Aliasing Bypass
When `outputStage.params.contactSheet === true`, `allowAlias` is set to `false` so every intermediate pass retains its own un-overwritten texture slot through the end of the frame — enabling the 6-tile GPU Contact Sheet (`contactSheet.wgsl`) to inspect every intermediate layer simultaneously without extra blit copies.

### Stage D — Uniform Buffer Write-Hazard Elimination
Because `device.queue.writeBuffer()` executes *before* any commands in the submitted `GPUCommandEncoder`, reusing a single `GPUBuffer` for multiple passes in the same encoder would overwrite earlier passes' uniforms with the last pass's data. `RenderGraphExecutor` therefore maintains a pool of **32 dedicated 64-byte uniform buffers** (`passUniformBufs[0..31]`), advancing `uniformCursor` once per pass so every pass reads immutable uniform memory.

---

## 3. Hot-Compiled `CustomWGSL` Pipeline Cache

[`src/shaders/customWgslTemplate.ts`](../../src/shaders/customWgslTemplate.ts) and `RenderGraphExecutor.getOrCompileCustomPipeline()` enable live WGSL editing inside the Workbench without ever crashing the 120 Hz render loop.

### Standard Bind Group Contract (`@group(0)`)

The user only writes `fn shade(uv: vec2<f32>) -> vec4<f32>`. The executor automatically prepends `CUSTOM_WGSL_PRELUDE` and appends the `@compute @workgroup_size(8, 8) fn csMain(...)` entry point:

| Binding | WGSL Declaration | Content |
|---|---|---|
| `0` | `var uSamp: sampler` | Linear clamp-to-edge sampler |
| `1` | `var uTex0: texture_2d<f32>` | Primary wired `Texture2D` (defaults to `frameTex`) |
| `2` | `var uTex1: texture_2d<f32>` | Secondary wired `Texture2D` (defaults to `uTex0`) |
| `3` | `var uDepth: texture_2d<f32>` | Wired `DepthField` (defaults to `displayDepth`) |
| `4` | `var uFlow: texture_2d<f32>` | Wired `VectorField` (defaults to `flowL0`) |
| `5` | `var uMask: texture_2d<f32>` | Wired `MaskField` (defaults to `displayMask`) |
| `6` | `var<uniform> u: CustomUniforms` | `res: vec2<f32>, time: f32, modVal: f32, p: vec4<f32>` (`u0..u3`) |
| `7` | `var uOut: texture_storage_2d<rgba16float, write>` | Assigned transient pool output texture |

Helper functions `sampleTex0(uv)`, `sampleTex1(uv)`, `sampleDepth(uv)`, `sampleFlow(uv)`, and `sampleMask(uv)` clamp UVs to `[0, 1]` and call `textureSampleLevel(..., 0.0)` safely inside compute uniform control flow.

### Async Validation, Line Remapping & Last-Good Fallback
1. Editing in the Inspector debounces `420 ms` (or triggers immediately via `Cmd/Ctrl + Enter` or **Compile**).
2. `device.createShaderModule({ code: assembleCustomWgsl(userCode) })` runs off the critical path; `module.getCompilationInfo()` inspects every `GPUCompilationMessage`.
3. Each diagnostic's `lineNum` is mapped back to user-editor coordinates via `Math.max(1, m.lineNum - CUSTOM_WGSL_PRELUDE_LINES)` and surfaced inline in the Inspector (`L7:14 [error] ...`) while the node badge pulses amber (`WGSL ERR`).
4. If any message has `severity === 'error'`, the cache **preserves the previous valid `GPUComputePipeline`**, keeping the live 120 Hz stage running uninterrupted.
5. On zero errors, `device.createComputePipelineAsync()` swaps the new pipeline in atomically on completion.
