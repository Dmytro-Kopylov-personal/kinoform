# 05 — True 2-Stage ROI Neural Cascade & WebCodecs `+faststart` MP4 Export

This document specifies how Kinoform closes the loop between Part I (Browser Video Containers & Codecs) and Part II (Multi-Model WebGPU AI), covering [`src/gpu/pipeline.ts`](../../src/gpu/pipeline.ts), [`src/media/mp4Recorder.ts`](../../src/media/mp4Recorder.ts), and [`src/media/mp4Muxer.ts`](../../src/media/mp4Muxer.ts).

---

## 1. True 2-Stage Neural ROI Cascade (`YOLO → GPU ROI → Depth / Pose`)

In earlier versions, `roiCrop.wgsl` cropped the primary YOLOv8n bounding box into `roiTex` (`320×320 rgba8unorm`) strictly for visual PiP display. Kinoform now supports **true 2-stage semantic cascading** directly in the visual node graph:

```text
VideoSource.Frame ──► YOLOv8n Detect ──(256 B BoxBuffer)──► WGSL ROI Crop (320×320)
        │                                                            │
        └────────────────────────────────────────────────────────────┤
                                                                     ▼ (roi: Texture2D)
                                                       Depth Anything V2 / MoveNet Pose
```

### Compiler Detection (`src/graph/compiler.ts`)
`compilePatchGraph()` inspects the active incoming edge on `depthModel.frame` and `poseModel.frame`:
- `depthFromRoi = (src.kind === 'roiCrop' && edge.fromPort === 'roi')`
- `poseFromRoi = (src.kind === 'roiCrop' && edge.fromPort === 'roi')`

### Execution Paths (`src/gpu/pipeline.ts`)
1. **`zero-copy` (Main-Thread WebGPU IO Binding):** When `depthFromRoi` is true, `packDepth.wgsl` binds `this.roiTex.createView()` directly instead of `this.frameTex.createView()`. The cropped target is resized and normalized into the NCHW FP32 input tensor **100% inside VRAM** with zero host copies.
2. **`worker-isolated` (Dedicated WebGPU Worker):** When `depthFromRoi` or `poseFromRoi` triggers a slow-lane tick, the fast lane blits `this.roiTex` onto a dedicated `320×320` `OffscreenCanvas` (`roiSnapCanvas`) backed by a WebGPU `GPUCanvasContext`, and hands `createImageBitmap(roiSnapCanvas, ...)` to the worker. Because the cropped object now fills the entire `252×252` or `192×192` neural input grid, effective spatial resolution on distant subjects increases by 3×–6×.

---

## 2. WebCodecs Hardware `VideoEncoder` Sink (`mp4Recorder.ts`)

[`WebCodecsMp4Recorder`](../../src/media/mp4Recorder.ts) implements the exact production recording architecture taught in Monograph Chapter 05:

### Configuration & Codec Fallback Ladder
1. **Even-Dimension Enforcement:** Hardware video encoders (VideoToolbox, MediaFoundation, VA-API) reject odd widths/heights; capture dimensions are rounded down via `width & ~1`, `height & ~1`.
2. **Probing via `VideoEncoder.isConfigSupported()`:** Tests the user-selected codec first, then falls back cleanly across:
   - `avc1.640028` (H.264 High Profile Level 4.0, `avc: { format: 'avc' }` length-prefixed AVCC)
   - `avc1.42001f` (H.264 Baseline Profile Level 3.1)
   - `vp09.00.41.08` (VP9 Profile 0)
3. **Deterministic Frame Capture & Backpressure:**
   - Invoked immediately after `device.queue.submit()` on the presented WebGPU `<canvas>` at the target capture FPS (`24–60 fps`).
   - Checks `encoder.encodeQueueSize > 8` and drops excess capture ticks rather than stalling the 120 Hz stage.
   - Wraps `new VideoFrame(canvas, { timestamp, duration })` in `try { encoder.encode(frame, { keyFrame }); } finally { frame.close(); }` so the OS hardware surface pool never leaks.
   - Forces an IDR keyframe on frame `0` and every `2 * targetFps` frames for fast random-access seeking.
   - Captures `metadata.decoderConfig.description` (the raw `avcC` or `vpcC` codec extradata bytes) on the first emitted chunk.

---

## 3. Pure-TypeScript `+faststart` ISO BMFF MP4 Muxer (`mp4Muxer.ts`)

[`src/media/mp4Muxer.ts`](../../src/media/mp4Muxer.ts) writes a complete, zero-dependency ISO/IEC 14496-12 MP4 container directly matching Chapter 01's exact box hierarchy — with **`moov` placed before `mdat`** (`+faststart`) so browsers and players can begin playback and scrubbing immediately from byte 0.

### Output Box Hierarchy

```text
[0x0000] ftyp (32 B)         major='isom', compatible=['isom','iso2','avc1'|'vp09','mp41']
[0x0020] moov                Movie metadata container (+faststart: placed BEFORE mdat)
         ├── mvhd (108 B)    timescale = 90,000 Hz, total duration ticks, identity 3×3 matrix
         └── trak
             ├── tkhd (92 B) track_ID = 1, flags = 0x03 (enabled | in_movie), width/height 16.16
             └── mdia
                 ├── mdhd    timescale = 90,000 Hz, media duration, lang = 'und' (0x55c4)
                 ├── hdlr    handler_type = 'vide', name = 'Kinoform Video\0'
                 └── minf
                     ├── vmhd  flags = 1 (graphicsmode = 0)
                     ├── dinf -> dref -> url (flags = 1, self-contained)
                     └── stbl
                         ├── stsd -> VisualSampleEntry (78 B fixed) + avcC (or vpcC)
                         ├── stts  Run-length encoded per-sample decode durations (90 kHz ticks)
                         ├── stss  1-based indices of all IDR sync samples
                         ├── stsc  Single contiguous chunk holding all N samples
                         ├── stsz  Exact byte length of every encoded access unit
                         └── stco  Single 32-bit chunk offset = ftyp.length + moov.length + 8
[offset] mdat                8-byte header + concatenated EncodedVideoChunk payloads
```

### Two-Pass `+faststart` Offset Solver
Because `stco` inside `moov` must store the exact byte offset of `mdat`'s payload — which itself depends on `moov.byteLength` — `muxToMp4()` executes in two deterministic passes:
1. **Pass 1 (Measure):** Builds `moovDry` with placeholder chunk offset `0` to obtain exact `moovDry.byteLength`.
2. **Pass 2 (Patch):** Computes `mdatPayloadOffset = ftyp.byteLength + moovDry.byteLength + 8`, rebuilds `moov` with exact `stco = mdatPayloadOffset` (identical byte length!), and concatenates `[ftyp, moov, mdat]`.
