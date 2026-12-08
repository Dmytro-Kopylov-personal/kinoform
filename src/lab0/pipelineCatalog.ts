export type MemoryDomain = 'BITSTREAM' | 'HW_SURFACE' | 'GPU_VRAM' | 'CPU_HEAP';

export const MEMORY_DOMAIN_META: Record<
  MemoryDomain,
  { label: string; short: string; color: string; summary: string }
> = {
  BITSTREAM: {
    label: 'BITSTREAM',
    short: 'BITSTREAM',
    color: '#664478',
    summary: 'Entropy-coded container packets and NAL units (~1–20 MB/s).',
  },
  HW_SURFACE: {
    label: 'HW SURFACE',
    short: 'HW SURF',
    color: '#96601a',
    summary: 'OS-managed YUV planar surfaces (IOSurface / DMABuf / DXGI NV12).',
  },
  GPU_VRAM: {
    label: 'GPU VRAM',
    short: 'GPU VRAM',
    color: '#1f5673',
    summary: 'Zero-copy WebGPU textures, compute buffers, and swapchain targets.',
  },
  CPU_HEAP: {
    label: 'CPU HEAP',
    short: 'CPU TRAP',
    color: '#b6382b',
    summary: 'Synchronized GPU→CPU readback into JS ArrayBuffer / ImageData.',
  },
};

export type PipelineTrackId = 'all' | 'webcodecs' | 'camera' | 'webrtc' | 'webgpu' | 'encode';

export interface PipelineTrackDef {
  id: PipelineTrackId;
  label: string;
  summary: string;
  stageIds: string[];
}

export interface BrowserSupport {
  chrome: string;
  safari: string;
  firefox: string;
}

export interface PipelineDocLink {
  label: string;
  url: string;
}

export interface PipelineStageSpec {
  id: string;
  title: string;
  subtitle: string;
  api: string;
  domain: MemoryDomain;
  thread: 'Main / Worker' | 'Worker Preferred' | 'Worker Only' | 'GPU Queue' | 'Main Thread Trap';
  tracks: Exclude<PipelineTrackId, 'all'>[];
  col: number; // 0..4 column index in schematic grid
  row: number; // 0..3 row index
  summary: string;
  gotchas: string[];
  support: BrowserSupport;
  snippet: string;
  docs: readonly PipelineDocLink[];
}

export interface PipelineEdgeSpec {
  from: string;
  to: string;
  label?: string;
  tracks: Exclude<PipelineTrackId, 'all'>[];
  warn?: boolean;
}

export const PIPELINE_STAGES: readonly PipelineStageSpec[] = [
  {
    id: 'demux',
    title: 'Container Demux',
    subtitle: 'MP4 moov/stss & WebM EBML',
    api: 'MP4Box.js / Mediabunny / WASM',
    domain: 'BITSTREAM',
    thread: 'Worker Preferred',
    tracks: ['webcodecs'],
    col: 0,
    row: 0,
    summary:
      'WebCodecs deliberately ships with NO built-in container demuxer. You must parse MP4 boxes (ftyp, moov, trak, stss, mdat) or WebM EBML clusters in JS/WASM to extract codec extradata (avcC/hvcC/av1C) and frame-accurate sample byte offsets before decoding.',
    gotchas: [
      'MP4 avc1/hvc1 stores length-prefixed NALUs (AVCC/HVCC) and requires the avcC/hvcC box in VideoDecoderConfig.description; Annex-B start codes fail if description is set.',
      'Non-fragmented MP4 files frequently place the moov index at EOF; use HTTP Range requests or fragmented MP4 (moof/mdat) for low-latency start.',
      'Frame-accurate seeking requires jumping back to the nearest stss IDR keyframe and decoding forward while discarding frames with timestamp < targetUs.',
    ],
    support: {
      chrome: 'All (JS / WASM)',
      safari: 'All (JS / WASM)',
      firefox: 'All (JS / WASM)',
    },
    snippet: `// Extract avcC extradata from MP4 trak before configuring VideoDecoder
const description = extractAvcCBox(mp4Track);
decoder.configure({
  codec: 'avc1.640028',
  codedWidth: track.video.width,
  codedHeight: track.video.height,
  description,
  hardwareAcceleration: 'prefer-hardware',
});
// Emit per-sample chunks from mdat byte ranges
const chunk = new EncodedVideoChunk({
  type: sample.is_sync ? 'key' : 'delta',
  timestamp: Math.round((sample.cts * 1_000_000) / sample.timescale),
  duration: Math.round((sample.duration * 1_000_000) / sample.timescale),
  data: sample.data,
});`,
    docs: [
      { label: 'ISO/IEC 14496-12 (ISO BMFF)', url: 'https://www.iso.org/standard/83102.html' },
      { label: 'MP4Box.js (GitHub)', url: 'https://github.com/gpac/mp4box.js' },
      { label: 'W3C WebCodecs Codec Registry', url: 'https://www.w3.org/TR/webcodecs-codec-registry/' },
    ],
  },
  {
    id: 'encoded-chunk',
    title: 'EncodedVideoChunk',
    subtitle: 'IDR keyframes, delta frames & us PTS',
    api: 'EncodedVideoChunk',
    domain: 'BITSTREAM',
    thread: 'Main / Worker',
    tracks: ['webcodecs', 'webrtc', 'encode'],
    col: 1,
    row: 0,
    summary:
      'Immutable handle for one compressed video access unit carrying type ("key" | "delta"), microsecond presentation timestamp, optional duration, and encoded payload bytes. Serves as the typed contract between demuxers, RTP transport, and hardware codecs.',
    gotchas: [
      'Timestamps are integer microseconds (1_000_000 / fps), never milliseconds or seconds — timescale rounding errors drift A/V sync and distort bitrate control.',
      'The very first chunk after configure() or reset() MUST have type: "key"; submitting a delta frame throws DataError.',
      'Payload bytes are read-only; call chunk.copyTo(uint8Array) when handing compressed bytes to a muxer or OPFS writer.',
    ],
    support: {
      chrome: '94+',
      safari: '16.4+',
      firefox: '130+',
    },
    snippet: `const chunk = new EncodedVideoChunk({
  type: isKeyFrame ? 'key' : 'delta',
  timestamp: frameIndex * Math.round(1_000_000 / 60),
  duration: Math.round(1_000_000 / 60),
  data: compressedNalBytes,
});

// Copy compressed access unit out for MP4/WebM muxing
const out = new Uint8Array(chunk.byteLength);
chunk.copyTo(out);`,
    docs: [
      { label: 'MDN: EncodedVideoChunk', url: 'https://developer.mozilla.org/en-US/docs/Web/API/EncodedVideoChunk' },
      { label: 'W3C WebCodecs Specification', url: 'https://www.w3.org/TR/webcodecs/' },
    ],
  },
  {
    id: 'rtc-encoded-transform',
    title: 'WebRTC Encoded Transform',
    subtitle: 'Bitstream-level RTP worker hook',
    api: 'RTCRtpScriptTransform',
    domain: 'BITSTREAM',
    thread: 'Worker Only',
    tracks: ['webrtc'],
    col: 1,
    row: 1,
    summary:
      'Intercepts compressed RTCEncodedVideoFrame payloads inside a dedicated Worker immediately after the WebRTC encoder (sender) or before the WebRTC decoder (receiver). Built for E2EE (SFrame), custom NAL metadata, and packet inspection — NOT pixel-level AI, because frames here are still entropy-coded bitstreams.',
    gotchas: [
      'Operates strictly on compressed NAL/bitstream bytes, NOT decoded pixels; for vision AI, tap decoded VideoFrames via MediaStreamTrackProcessor + WebGPU instead.',
      'Attach RTCRtpScriptTransform synchronously on the RTCRtpSender/Receiver before negotiation completes; Chromium legacy createEncodedStreams() is deprecated.',
      'Encrypting or rewriting codec payload headers without leaving SFU-required unencrypted header bytes breaks selective forwarding and triggers PLI keyframe storms.',
    ],
    support: {
      chrome: '141+ (std)',
      safari: '15.4+',
      firefox: '117+',
    },
    snippet: `// Dedicated Worker: compressed RTP bitstream transform (not pixels)
self.onrtctransform = (event) => {
  const { readable, writable } = event.transformer;
  const transform = new TransformStream({
    transform(encodedFrame, controller) {
      const bytes = new Uint8Array(encodedFrame.data);
      // Inspect or SFrame-encrypt compressed payload after codec header
      encodedFrame.data = encryptPayloadInPlace(bytes).buffer;
      controller.enqueue(encodedFrame);
    },
  });
  readable.pipeThrough(transform).pipeTo(writable);
};`,
    docs: [
      { label: 'MDN: RTCRtpScriptTransform', url: 'https://developer.mozilla.org/en-US/docs/Web/API/RTCRtpScriptTransform' },
      { label: 'W3C WebRTC Encoded Transform', url: 'https://www.w3.org/TR/webrtc-encoded-transform/' },
    ],
  },
  {
    id: 'video-decoder',
    title: 'WebCodecs VideoDecoder',
    subtitle: 'HW decode queue & backpressure',
    api: 'VideoDecoder',
    domain: 'HW_SURFACE',
    thread: 'Worker Preferred',
    tracks: ['webcodecs', 'webrtc'],
    col: 2,
    row: 0,
    summary:
      'Wraps native OS hardware video decoders (VideoToolbox, MediaFoundation/D3D11, VA-API) behind an asynchronous FIFO queue. Reorders B-frames internally and emits decoded VideoFrame handles in presentation order through the output callback.',
    gotchas: [
      'Apply explicit backpressure via decoder.decodeQueueSize (pause demuxing when > 8 and resume on ondequeue) or compressed chunks will exhaust tab memory.',
      'Always probe VideoDecoder.isConfigSupported({ ..., hardwareAcceleration: "prefer-hardware" }) first; unsupported profiles silently fall back to CPU or throw.',
      'Call await decoder.flush() at end-of-stream before close() to drain reordered B-frames still buffered in the hardware pipeline.',
    ],
    support: {
      chrome: '94+',
      safari: '16.4+',
      firefox: '130+',
    },
    snippet: `const decoder = new VideoDecoder({
  output: (frame) => {
    try { renderExternalTexture(frame); }
    finally { frame.close(); }
  },
  error: (err) => console.error('Decode fault:', err),
});
decoder.configure({ codec: 'avc1.640028', hardwareAcceleration: 'prefer-hardware' });
if (decoder.decodeQueueSize < 8) {
  decoder.decode(encodedChunk);
}`,
    docs: [
      { label: 'MDN: VideoDecoder', url: 'https://developer.mozilla.org/en-US/docs/Web/API/VideoDecoder' },
      { label: 'W3C WebCodecs: VideoDecoder', url: 'https://www.w3.org/TR/webcodecs/#videodecoder-interface' },
    ],
  },
  {
    id: 'camera-track',
    title: 'MediaStreamTrack / Processor',
    subtitle: 'Live camera & screen capture frames',
    api: 'MediaStreamTrackProcessor',
    domain: 'HW_SURFACE',
    thread: 'Main / Worker',
    tracks: ['camera', 'webgpu', 'encode'],
    col: 0,
    row: 2,
    summary:
      'Turns a getUserMedia(), getDisplayMedia(), or remote WebRTC MediaStreamTrack into a ReadableStream<VideoFrame> without DOM layout overhead. On browsers without MediaStreamTrackProcessor, fall back to an off-DOM HTMLVideoElement + requestVideoFrameCallback().',
    gotchas: [
      'MediaStreamTrackProcessor is Chromium-only on the main thread (Safari restricts it to Workers; Firefox requires HTMLVideoElement + requestVideoFrameCallback).',
      'Failing to read frames or close them promptly stalls the OS capture ring buffer and causes silent frame drops.',
      'Inspect track.getSettings() after capture starts — physical sensors frequently ignore ideal resolution/FPS constraints or deliver portrait orientation.',
    ],
    support: {
      chrome: '94+',
      safari: '18+ (Worker only)',
      firefox: 'Use rVFC fallback',
    },
    snippet: `const stream = await navigator.mediaDevices.getUserMedia({
  video: { width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 60 } },
});
const [track] = stream.getVideoTracks();
// Note: On Safari 18+, transfer the track to a Worker first (Worker-only API):
// worker.postMessage({ track }, [track]);
const reader = new MediaStreamTrackProcessor({ track }).readable.getReader();
while (running) {
  const { value: frame, done } = await reader.read();
  if (done || !frame) break;
  try { submitToGpu(frame); } finally { frame.close(); }
}`,
    docs: [
      { label: 'MDN: MediaStreamTrackProcessor', url: 'https://developer.mozilla.org/en-US/docs/Web/API/MediaStreamTrackProcessor' },
      { label: 'MDN: requestVideoFrameCallback', url: 'https://developer.mozilla.org/en-US/docs/Web/API/HTMLVideoElement/requestVideoFrameCallback' },
    ],
  },
  {
    id: 'video-frame',
    title: 'VideoFrame',
    subtitle: 'OS hardware surface handle (MUST .close())',
    api: 'VideoFrame',
    domain: 'HW_SURFACE',
    thread: 'Main / Worker',
    tracks: ['webcodecs', 'camera', 'webrtc', 'webgpu', 'encode'],
    col: 2,
    row: 1,
    summary:
      'Thin JS handle pointing to an OS hardware surface (NV12/I420 IOSurface, D3D11 texture, or DMABuf). Supports zero-copy transfer across Workers via postMessage(frame, [frame]) and direct zero-copy import into WebGPU.',
    gotchas: [
      'MUST call frame.close() deterministically immediately after GPU command submission; waiting for JS GC exhausts the finite OS decoder surface pool (8–16 slots) and deadlocks playback.',
      'codedWidth/codedHeight include codec block alignment padding (16px H.264 macroblocks, up to 64–128px HEVC/AV1 superblocks); always use displayWidth/displayHeight and visibleRect when computing UV bounds.',
      'Calling frame.copyTo() forces an expensive GPU→CPU YUV readback into ArrayBuffer; keep frames on GPU via importExternalTexture() instead.',
    ],
    support: {
      chrome: '94+',
      safari: '16.4+',
      firefox: '130+',
    },
    snippet: `function processFrame(frame: VideoFrame, worker: Worker): void {
  // Clone creates a second ref-counted handle to the same OS surface
  const forAi = frame.clone();
  try {
    renderZeroCopy(frame);
    // Transfer ownership with zero pixel copy (detaches forAi here)
    worker.postMessage({ type: 'frame', frame: forAi }, [forAi]);
  } finally {
    frame.close(); // Release hardware surface slot immediately
  }
}`,
    docs: [
      { label: 'MDN: VideoFrame', url: 'https://developer.mozilla.org/en-US/docs/Web/API/VideoFrame' },
      { label: 'MDN: Transferable Objects', url: 'https://developer.mozilla.org/en-US/docs/Web/API/Web_Workers_API/Transferable_objects' },
    ],
  },
  {
    id: 'external-texture',
    title: 'GPUExternalTexture',
    subtitle: 'Zero-copy YUV→RGB bind (expires end of task)',
    api: 'device.importExternalTexture()',
    domain: 'GPU_VRAM',
    thread: 'GPU Queue',
    tracks: ['webcodecs', 'camera', 'webgpu', 'encode'],
    col: 3,
    row: 0,
    summary:
      'Binds a VideoFrame or HTMLVideoElement directly to a WebGPU pipeline with zero CPU memory copies. The GPU driver performs hardware BT.709/BT.2020 YUV→RGB matrix conversion and chroma upsampling transparently inside WGSL.',
    gotchas: [
      'STRICT LIFETIME: For HTMLVideoElement sources, GPUExternalTexture expires at the end of the current JS task; for VideoFrame sources, it expires as soon as frame.close() is called. Never cache it or its GPUBindGroup across await or rAF.',
      'Cannot be bound as a storage texture or render attachment; WGSL must declare texture_external and sample exclusively via textureSampleBaseClampToEdge(tex, samp, uv).',
      'Always encode commands and call device.queue.submit([encoder.finish()]) synchronously in the same tick before calling frame.close().',
    ],
    support: {
      chrome: '113+',
      safari: '26+',
      firefox: '141+ Win / 147+ macOS',
    },
    snippet: `// Must import, bind, encode, and submit within a single JS task
const extTex = device.importExternalTexture({ source: videoFrame });
const bindGroup = device.createBindGroup({
  layout: pipeline.getBindGroupLayout(0),
  entries: [
    { binding: 0, resource: linearSampler },
    { binding: 1, resource: extTex },
  ],
});
// WGSL: let rgb = textureSampleBaseClampToEdge(uVideo, uSamp, uv).rgb;
pass.setBindGroup(0, bindGroup);
device.queue.submit([encoder.finish()]);
videoFrame.close();`,
    docs: [
      { label: 'MDN: GPUExternalTexture', url: 'https://developer.mozilla.org/en-US/docs/Web/API/GPUExternalTexture' },
      { label: 'W3C WebGPU: importExternalTexture', url: 'https://www.w3.org/TR/webgpu/#dom-gpudevice-importexternaltexture' },
    ],
  },
  {
    id: 'gpu-texture',
    title: 'GPUTexture / GPUBuffer',
    subtitle: 'Persistent RGBA8/16F & compute storage',
    api: 'GPUTexture / GPUBuffer',
    domain: 'GPU_VRAM',
    thread: 'GPU Queue',
    tracks: ['webgpu', 'encode'],
    col: 3,
    row: 1,
    summary:
      'Persistent VRAM allocations reused across frames. Captures blitted/downsampled frames from GPUExternalTexture, holds ping-pong temporal history for WGSL optical flow and EMA smoothing, and packs normalized ROI crops or depth/mask fields entirely on GPU.',
    gotchas: [
      'Allocate GPUTexture and GPUBuffer pools once per resolution change — per-frame createTexture() triggers driver allocator stalls and memory spikes.',
      'Prefer rgba16float / r16float over rgba8unorm for optical flow vectors, depth maps, and temporal accumulation to prevent 8-bit quantization banding.',
      'Fuse YUV sampling, resize, and normalization inside one WGSL pass writing directly to a storage buffer/texture instead of chaining redundant intermediate copies.',
    ],
    support: {
      chrome: '113+',
      safari: '26+',
      firefox: '141+ Win / 147+ macOS',
    },
    snippet: `const flowTex = device.createTexture({
  size: [width, height],
  format: 'rgba16float',
  usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
});
const pass = encoder.beginComputePass();
pass.setPipeline(opticalFlowPipeline);
pass.setBindGroup(0, flowBindGroup);
pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
pass.end();`,
    docs: [
      { label: 'W3C WebGPU Specification', url: 'https://www.w3.org/TR/webgpu/' },
      { label: 'W3C WGSL Specification', url: 'https://www.w3.org/TR/WGSL/' },
    ],
  },
  {
    id: 'ort-worker',
    title: 'Isolated WebGPU Worker',
    subtitle: 'Dedicated Worker + separate GPUDevice for AI',
    api: 'Worker + onnxruntime-web/webgpu',
    domain: 'GPU_VRAM',
    thread: 'Worker Only',
    tracks: ['webgpu'],
    col: 3,
    row: 2,
    summary:
      'Executes quantized ONNX vision models (depth, matting, pose, segmentation) inside a dedicated Worker owning its own GPUDevice so 20–50 ms ML graph submissions never block the 60/120 Hz display loop. Consumes downsampled inputs and emits compact signal fields.',
    gotchas: [
      'Running ONNX Runtime WebGPU on the main thread stalls rAF pacing during synchronous command encoding and shader compilation.',
      'Never feed raw 1080p/4K FP32 tensors (1.5–6.0 GB/s) into ML inference; downsample to model dimensions (e.g. 256×256–518×518) and enforce latest-frame-wins dropping while busy.',
      'Enable shader-f16 where supported to cut VRAM bandwidth in half and accelerate matrix-multiply kernels on Apple Silicon and modern discrete GPUs.',
    ],
    support: {
      chrome: '113+',
      safari: '26+',
      firefox: '141+ Win / 147+ macOS',
    },
    snippet: `// Worker thread: dedicated GPUDevice + latest-frame-wins AI queue
const session = await ort.InferenceSession.create(modelUrl, {
  executionProviders: ['webgpu'],
  graphOptimizationLevel: 'all',
});
async function inferLatest(inputTensor: ort.Tensor): Promise<void> {
  try {
    const out = await session.run({ pixel_values: inputTensor });
    const depth = out.predicted_depth;
    try {
      const raw = (await depth.getData()) as Float32Array; // async GPU->CPU read
      const copy = new Float32Array(raw);
      self.postMessage({ type: 'field', data: copy }, [copy.buffer]);
    } finally {
      for (const t of Object.values(out)) t.dispose();
    }
  } finally {
    inputTensor.dispose();
  }
}`,
    docs: [
      { label: 'ONNX Runtime Web: WebGPU EP', url: 'https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html' },
      { label: 'MDN: Web Workers API', url: 'https://developer.mozilla.org/en-US/docs/Web/API/Web_Workers_API' },
    ],
  },
  {
    id: 'canvas2d-trap',
    title: 'Canvas2D getImageData',
    subtitle: 'ANTI-PATTERN: GPU→CPU sync stall (~500 MB/s)',
    api: 'CanvasRenderingContext2D.getImageData()',
    domain: 'CPU_HEAP',
    thread: 'Main Thread Trap',
    tracks: ['webcodecs', 'camera'],
    col: 3,
    row: 3,
    summary:
      'Drawing a video frame to Canvas2D and calling getImageData() forces an implicit GPU pipeline flush and synchronous GPU→CPU bus transfer on the main thread. At 1080p@60, RGBA8 readback copies ~498 MB/s into the JS heap and destroys frame pacing.',
    gotchas: [
      'Synchronously blocks the main thread waiting for the GPU command queue to drain, introducing multi-millisecond jitter and dropped display frames.',
      'Allocates 8.29 MB per 1080p frame (33.18 MB at 4K) in RGBA8 CPU RAM, hammering GC and memory bandwidth unnecessarily.',
      '{ willReadFrequently: true } does not fix the architecture — it disables GPU acceleration and moves rasterization to CPU software. Replace with GPUExternalTexture + WGSL.',
    ],
    support: {
      chrome: 'All (AVOID)',
      safari: 'All (AVOID)',
      firefox: 'All (AVOID)',
    },
    snippet: `// ANTI-PATTERN — blocks main thread & floods ~498 MB/s @ 1080p60:
ctx2d.drawImage(video, 0, 0, 1920, 1080);
const img = ctx2d.getImageData(0, 0, 1920, 1080); // <-- GPU->CPU STALL!

// REPLACEMENT — 0 MB/s CPU copy via WebGPU:
const ext = device.importExternalTexture({ source: video });
// Sample directly in WGSL compute/fragment shader without touching CPU RAM`,
    docs: [
      { label: 'MDN: getImageData()', url: 'https://developer.mozilla.org/en-US/docs/Web/API/CanvasRenderingContext2D/getImageData' },
      { label: 'MDN: GPUExternalTexture', url: 'https://developer.mozilla.org/en-US/docs/Web/API/GPUExternalTexture' },
    ],
  },
  {
    id: 'webgpu-present',
    title: 'WebGPU Canvas / OffscreenCanvas',
    subtitle: 'Swapchain present & GPUQuerySet timing',
    api: 'GPUCanvasContext / GPUQuerySet',
    domain: 'GPU_VRAM',
    thread: 'GPU Queue',
    tracks: ['webcodecs', 'camera', 'webgpu', 'encode'],
    col: 4,
    row: 0,
    summary:
      'Acquires the compositor swapchain surface via context.getCurrentTexture(), executes the final composite pass, and optionally captures hardware GPU pass timings via GPUQuerySet ("timestamp-query") without stalling the render thread. Offloadable to a Worker via OffscreenCanvas.',
    gotchas: [
      'Always configure with navigator.gpu.getPreferredCanvasFormat() (bgra8unorm vs rgba8unorm) instead of hardcoding a swapchain texture format.',
      'Read back GPUQuerySet timestamps asynchronously using a ring buffer of MAP_READ staging buffers (256-byte aligned resolveQuerySet offsets); note timestamp-query is often unavailable on Safari & Firefox.',
      'Changing canvas.width/height immediately invalidates swapchain textures; recreate matching size-dependent render targets on resize.',
    ],
    support: {
      chrome: '113+',
      safari: '26+',
      firefox: '141+ Win / 147+ macOS',
    },
    snippet: `const view = canvasContext.getCurrentTexture().createView();
const pass = encoder.beginRenderPass({
  colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store' }],
  timestampWrites: hasTimestamps
    ? { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 }
    : undefined,
});
pass.setPipeline(compositePipeline);
pass.draw(3); // fullscreen triangle
pass.end();
device.queue.submit([encoder.finish()]);`,
    docs: [
      { label: 'MDN: GPUCanvasContext', url: 'https://developer.mozilla.org/en-US/docs/Web/API/GPUCanvasContext' },
      { label: 'MDN: GPUQuerySet', url: 'https://developer.mozilla.org/en-US/docs/Web/API/GPUQuerySet' },
      { label: 'MDN: OffscreenCanvas', url: 'https://developer.mozilla.org/en-US/docs/Web/API/OffscreenCanvas' },
    ],
  },
  {
    id: 'video-encoder',
    title: 'WebCodecs VideoEncoder + Mux',
    subtitle: 'HW VideoFrame → EncodedVideoChunk export',
    api: 'VideoEncoder',
    domain: 'BITSTREAM',
    thread: 'Worker Preferred',
    tracks: ['encode'],
    col: 4,
    row: 1,
    summary:
      'Wraps a WebGPU canvas/OffscreenCanvas or processed frame in a VideoFrame and hardware-encodes it (H.264, VP9, AV1, HEVC) into EncodedVideoChunk packets for MP4/WebM muxing, streaming upload, or OPFS disk recording.',
    gotchas: [
      'Hardware encoders require even dimensions (and codec level bounds, e.g. H.264 Level 4.0/5.1); odd widths or heights reject configure() or fail at encode().',
      'Throttle frame submission using encoder.encodeQueueSize and force periodic { keyFrame: idx % gop === 0 } so exported files remain seekable.',
      'Capture metadata.decoderConfig.description on the first output chunk — MP4/WebM muxers require it to write valid avcC/hvcC/av1C track headers.',
    ],
    support: {
      chrome: '94+',
      safari: '16.4+',
      firefox: '130+',
    },
    snippet: `const frame = new VideoFrame(offscreenCanvas, {
  timestamp: Math.round(frameIdx * (1_000_000 / 60)),
  duration: Math.round(1_000_000 / 60),
});
try {
  if (encoder.encodeQueueSize < 6) {
    encoder.encode(frame, { keyFrame: frameIdx % 120 === 0 });
  }
} finally {
  frame.close();
}`,
    docs: [
      { label: 'MDN: VideoEncoder', url: 'https://developer.mozilla.org/en-US/docs/Web/API/VideoEncoder' },
      { label: 'mp4-muxer (GitHub)', url: 'https://github.com/Vanilagy/mp4-muxer' },
    ],
  },
];

export const PIPELINE_TRACKS: readonly PipelineTrackDef[] = [
  {
    id: 'all',
    label: 'All Paths',
    summary:
      'Complete browser video memory architecture across Bitstream, OS HW Surface, WebGPU VRAM, and CPU Heap readback.',
    stageIds: PIPELINE_STAGES.map((stage) => stage.id),
  },
  {
    id: 'webcodecs',
    label: 'WebCodecs Decode',
    summary:
      'File/stream demux → EncodedVideoChunk → VideoDecoder → VideoFrame → zero-copy WebGPU (vs Canvas2D readback trap).',
    stageIds: [
      'demux',
      'encoded-chunk',
      'video-decoder',
      'video-frame',
      'external-texture',
      'webgpu-present',
      'canvas2d-trap',
    ],
  },
  {
    id: 'camera',
    label: 'Camera / Track',
    summary:
      'Live getUserMedia / WebRTC track → MediaStreamTrackProcessor → VideoFrame → GPUExternalTexture → swapchain.',
    stageIds: [
      'camera-track',
      'video-frame',
      'external-texture',
      'webgpu-present',
      'canvas2d-trap',
    ],
  },
  {
    id: 'webrtc',
    label: 'Encoded Transform',
    summary:
      'Compressed RTP bitstream hook (RTCRtpScriptTransform) before hardware decode — E2EE & packet metadata, not pixel AI.',
    stageIds: ['encoded-chunk', 'rtc-encoded-transform', 'video-decoder', 'video-frame'],
  },
  {
    id: 'webgpu',
    label: 'Zero-Copy WebGPU',
    summary:
      'Zero CPU readback: VideoFrame → GPUExternalTexture → persistent GPUTexture compute + isolated ORT Worker → swapchain.',
    stageIds: [
      'camera-track',
      'video-frame',
      'external-texture',
      'gpu-texture',
      'ort-worker',
      'webgpu-present',
    ],
  },
  {
    id: 'encode',
    label: 'Encode & Export',
    summary:
      'GPU-processed canvas / OffscreenCanvas → new VideoFrame() → hardware VideoEncoder → EncodedVideoChunk → MP4/WebM mux.',
    stageIds: [
      'camera-track',
      'video-frame',
      'external-texture',
      'gpu-texture',
      'webgpu-present',
      'video-encoder',
    ],
  },
];

export const PIPELINE_EDGES: readonly PipelineEdgeSpec[] = [
  { from: 'demux', to: 'encoded-chunk', label: 'NAL units', tracks: ['webcodecs'] },
  { from: 'encoded-chunk', to: 'video-decoder', label: 'decode()', tracks: ['webcodecs'] },
  { from: 'encoded-chunk', to: 'rtc-encoded-transform', label: 'RTP frame', tracks: ['webrtc'] },
  { from: 'rtc-encoded-transform', to: 'video-decoder', label: 'bitstream', tracks: ['webrtc'] },
  { from: 'video-decoder', to: 'video-frame', label: 'NV12 / I420', tracks: ['webcodecs', 'webrtc'] },
  {
    from: 'camera-track',
    to: 'video-frame',
    label: 'Stream<VideoFrame>',
    tracks: ['camera', 'webgpu', 'encode'],
  },
  {
    from: 'video-frame',
    to: 'external-texture',
    label: 'importExternalTexture',
    tracks: ['webcodecs', 'camera', 'webgpu', 'encode'],
  },
  {
    from: 'video-frame',
    to: 'canvas2d-trap',
    label: 'getImageData() stall',
    tracks: ['webcodecs', 'camera'],
    warn: true,
  },
  {
    from: 'external-texture',
    to: 'webgpu-present',
    label: 'zero-copy pass',
    tracks: ['webcodecs', 'camera', 'webgpu'],
  },
  {
    from: 'external-texture',
    to: 'gpu-texture',
    label: 'blit / downsample',
    tracks: ['webgpu', 'encode'],
  },
  { from: 'gpu-texture', to: 'ort-worker', label: 'ROI / tensor', tracks: ['webgpu'] },
  { from: 'ort-worker', to: 'gpu-texture', label: 'AI signal field', tracks: ['webgpu'] },
  { from: 'gpu-texture', to: 'webgpu-present', label: 'composite', tracks: ['webgpu', 'encode'] },
  { from: 'gpu-texture', to: 'video-encoder', label: 'VideoFrame', tracks: ['encode'] },
  { from: 'webgpu-present', to: 'video-encoder', label: 'OffscreenCanvas', tracks: ['encode'] },
];

export interface BandwidthMetrics {
  resolution: string;
  fps: number;
  frameBudgetMs: number;
  zeroCopyMBs: number;
  nv12MBs: number;
  rgbaReadbackMBs: number;
  fp32TensorMBs: number;
  rgbaMBPerFrame: number;
}

export function computeBandwidthMetrics(
  width: number,
  height: number,
  fps: number,
): BandwidthMetrics {
  const safeWidth = Math.max(1, Math.round(width));
  const safeHeight = Math.max(1, Math.round(height));
  const safeFps = Math.max(1, fps);
  const pixels = safeWidth * safeHeight;

  let tag = '';
  if (safeWidth === 1280 && safeHeight === 720) tag = ' (720p)';
  else if (safeWidth === 1920 && safeHeight === 1080) tag = ' (1080p)';
  else if (safeWidth === 3840 && safeHeight === 2160) tag = ' (4K)';

  const rgbaBytesPerFrame = pixels * 4;
  const nv12BytesPerFrame = pixels * 1.5;
  const fp32RgbBytesPerFrame = pixels * 3 * 4;

  return {
    resolution: `${safeWidth}x${safeHeight}${tag}`,
    fps: safeFps,
    frameBudgetMs: Number((1000 / safeFps).toFixed(2)),
    zeroCopyMBs: 0,
    nv12MBs: Number(((nv12BytesPerFrame * safeFps) / 1_000_000).toFixed(1)),
    rgbaReadbackMBs: Number(((rgbaBytesPerFrame * safeFps) / 1_000_000).toFixed(1)),
    fp32TensorMBs: Number(((fp32RgbBytesPerFrame * safeFps) / 1_000_000).toFixed(1)),
    rgbaMBPerFrame: Number((rgbaBytesPerFrame / 1_000_000).toFixed(2)),
  };
}
