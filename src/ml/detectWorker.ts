import * as ort from 'onnxruntime-web/webgpu';
import type { DetectedBox } from './detectWorkerClient';

export type { DetectedBox };

export const MAX_BOXES = 8;
export const DEFAULT_DETECT_INPUT_SIZE = 640;

const COCO_GROUPS: readonly (readonly string[])[] = [
  // 0..8: person & vehicles
  ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat'],
  // 9..13: street fixtures
  ['traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench'],
  // 14..23: animals
  ['bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe'],
  // 24..28: personal accessories
  ['backpack', 'umbrella', 'handbag', 'tie', 'suitcase'],
  // 29..38: sports gear
  [
    'frisbee',
    'skis',
    'snowboard',
    'sports ball',
    'kite',
    'baseball bat',
    'baseball glove',
    'skateboard',
    'surfboard',
    'tennis racket',
  ],
  // 39..45: kitchenware
  ['bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl'],
  // 46..55: food items
  [
    'banana',
    'apple',
    'sandwich',
    'orange',
    'broccoli',
    'carrot',
    'hot dog',
    'pizza',
    'donut',
    'cake',
  ],
  // 56..61: furniture
  ['chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet'],
  // 62..67: electronics
  ['tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone'],
  // 68..72: appliances
  ['microwave', 'oven', 'toaster', 'sink', 'refrigerator'],
  // 73..79: indoor objects
  ['book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'],
];

export const COCO_CLASSES: readonly string[] = Object.freeze(COCO_GROUPS.flat());

export type DetectExecutionBackend = 'webgpu' | 'wasm';

export type DetectWorkerInMessage =
  | { type: 'load-url'; url: string }
  | { type: 'load-bytes'; bytes: ArrayBuffer }
  | {
      type: 'infer';
      frameBitmap: ImageBitmap;
      seqId: number;
      confThreshold: number;
      classFilter: number;
    }
  | { type: 'dispose' };

export type DetectWorkerOutMessage =
  | { type: 'status'; message: string }
  | {
      type: 'ready';
      inputName: string;
      outputName: string;
      inputSize: number;
      backend: DetectExecutionBackend;
    }
  | { type: 'load-error'; message: string }
  | {
      type: 'result';
      seqId: number;
      boxBuffer: Float32Array;
      boxes: DetectedBox[];
      inferenceMs: number;
      inputSize: number;
    }
  | {
      type: 'infer-error';
      seqId: number;
      message: string;
    };

interface DedicatedWorkerScopeLike {
  onmessage: ((ev: MessageEvent<DetectWorkerInMessage>) => void) | null;
  postMessage(message: DetectWorkerOutMessage, transfer?: Transferable[]): void;
  close(): void;
}

interface DetectModelSpec {
  inputName: string;
  outputName: string;
  inputSize: number;
}

interface LetterboxTransform {
  scale: number;
  scaledW: number;
  scaledH: number;
  padX: number;
  padY: number;
}

interface PrimaryBoxState {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  score: number;
  classId: number;
}

const DEFAULT_CONF_THRESHOLD = 0.35;
const NMS_IOU_THRESHOLD = 0.45;
const MAX_NMS_CANDIDATES = 300;
const PRIMARY_SMOOTH_ALPHA = 0.45;
const PRIMARY_SMOOTH_IOU_MIN = 0.35;
const LETTERBOX_PAD_STYLE = 'rgb(114, 114, 114)';

const isWorkerContext =
  typeof self !== 'undefined' &&
  typeof (self as unknown as { document?: unknown }).document === 'undefined';
const isPthreadWorker =
  typeof self !== 'undefined' && typeof self.name === 'string' && self.name.startsWith('em-pthread');

const workerSelf = self as unknown as DedicatedWorkerScopeLike;

let backendInitPromise: Promise<DetectExecutionBackend> | null = null;
let session: ort.InferenceSession | null = null;
let modelSpec: DetectModelSpec = {
  inputName: 'images',
  outputName: 'output0',
  inputSize: DEFAULT_DETECT_INPUT_SIZE,
};
let inferBusy = false;
let loadGeneration = 0;
let activeAbort: AbortController | null = null;
let opChain: Promise<void> = Promise.resolve();

function enqueueOp(fn: () => Promise<void>): Promise<void> {
  const run = opChain.then(fn, fn);
  opChain = run.then(
    () => undefined,
    () => undefined,
  );
  return run;
}

// Persistent offscreen canvas and reusable float32 NCHW input buffer
let offscreenCanvas: OffscreenCanvas | null = null;
let offscreenCtx: OffscreenCanvasRenderingContext2D | null = null;
let float32InputBuf: Float32Array | null = null;

// Temporal smoothing state for primary box (boxes[0]) to keep GPU ROI crop steady
let prevPrimaryBox: PrimaryBoxState | null = null;

function postStatus(message: string): void {
  workerSelf.postMessage({ type: 'status', message });
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function resetSmoothingState(): void {
  prevPrimaryBox = null;
}

function ensureOffscreenContext(size: number): OffscreenCanvasRenderingContext2D {
  if (!offscreenCanvas) {
    offscreenCanvas = new OffscreenCanvas(size, size);
    const ctx = offscreenCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('Could not create 2D OffscreenCanvas context in detect worker.');
    }
    offscreenCtx = ctx;
  } else if (offscreenCanvas.width !== size || offscreenCanvas.height !== size) {
    offscreenCanvas.width = size;
    offscreenCanvas.height = size;
  }
  if (!offscreenCtx) {
    throw new Error('OffscreenCanvas 2D context is unavailable in detect worker.');
  }
  return offscreenCtx;
}

function ensureFloat32Buffer(length: number): Float32Array {
  if (!float32InputBuf || float32InputBuf.length !== length) {
    float32InputBuf = new Float32Array(length);
  }
  return float32InputBuf;
}

function packRgbaToNchwFloat32(rgba: Uint8ClampedArray, size: number): Float32Array {
  const pixelCount = size * size;
  const out = ensureFloat32Buffer(pixelCount * 3);
  const plane2 = pixelCount * 2;
  const inv255 = 1 / 255;

  for (let i = 0; i < pixelCount; i++) {
    const src = i * 4;
    out[i] = rgba[src] * inv255;
    out[pixelCount + i] = rgba[src + 1] * inv255;
    out[plane2 + i] = rgba[src + 2] * inv255;
  }
  return out;
}

function computeIoU(
  a: { x0: number; y0: number; x1: number; y1: number },
  b: { x0: number; y0: number; x1: number; y1: number },
): number {
  const interX0 = a.x0 > b.x0 ? a.x0 : b.x0;
  const interY0 = a.y0 > b.y0 ? a.y0 : b.y0;
  const interX1 = a.x1 < b.x1 ? a.x1 : b.x1;
  const interY1 = a.y1 < b.y1 ? a.y1 : b.y1;

  const interW = interX1 - interX0;
  const interH = interY1 - interY0;
  if (interW <= 0 || interH <= 0) return 0;

  const interArea = interW * interH;
  const areaA = Math.max(0, a.x1 - a.x0) * Math.max(0, a.y1 - a.y0);
  const areaB = Math.max(0, b.x1 - b.x0) * Math.max(0, b.y1 - b.y0);
  const unionArea = areaA + areaB - interArea;
  return unionArea > 0 ? interArea / unionArea : 0;
}

async function downloadModelBytes(
  url: string,
  onStatus: (msg: string) => void,
  signal?: AbortSignal,
): Promise<Uint8Array> {
  onStatus('Downloading YOLO ONNX model...');
  const res = await fetch(url, { signal });
  if (!res.ok) {
    throw new Error(
      `YOLO model download failed (${res.status} ${res.statusText}). Try local .onnx or another variant.`,
    );
  }

  const total = Number(res.headers.get('content-length') ?? '0');
  const reader = res.body?.getReader();

  if (reader && total > 0) {
    const chunks: Uint8Array[] = [];
    let loaded = 0;
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        loaded += value.byteLength;
        const pct = Math.min(100, Math.round((loaded / total) * 100));
        onStatus(`Downloading YOLO model... ${pct}% (${(loaded / 1_048_576).toFixed(1)} MB)`);
      }
    } catch (err) {
      await reader.cancel().catch(() => undefined);
      throw err;
    }
    const buffer = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) {
      buffer.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return buffer;
  }

  return new Uint8Array(await res.arrayBuffer());
}

async function ensureWorkerRuntime(): Promise<DetectExecutionBackend> {
  if (backendInitPromise) return backendInitPromise;

  backendInitPromise = (async (): Promise<DetectExecutionBackend> => {
    ort.env.logLevel = 'warning';
    ort.env.wasm.proxy = false;
    // Keep WASM single-threaded inside dedicated workers so COOP/COEP never spawns em-pthread workers.
    ort.env.wasm.numThreads = 1;

    if (typeof navigator === 'undefined' || !navigator.gpu) {
      console.warn('[Kinoform Detect Worker] WebGPU unavailable; falling back to WASM backend.');
      return 'wasm';
    }

    try {
      const adapter = await navigator.gpu.requestAdapter({
        powerPreference: 'high-performance',
      });
      if (!adapter) {
        console.warn(
          '[Kinoform Detect Worker] Could not acquire WebGPU adapter; falling back to WASM backend.',
        );
        return 'wasm';
      }

      const requiredFeatures: GPUFeatureName[] = [];
      if (adapter.features.has('shader-f16')) {
        requiredFeatures.push('shader-f16');
      }

      const requiredLimits: Record<string, number> = {
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
        maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
      };

      const device = await adapter.requestDevice({
        requiredFeatures,
        requiredLimits,
      });

      device.lost.then((info) => {
        console.error('[Kinoform Detect Worker] WebGPU device lost:', info.reason, info.message);
        backendInitPromise = null;
        session = null;
      });

      ort.env.webgpu.device = device;
      return 'webgpu';
    } catch (err) {
      console.warn(
        '[Kinoform Detect Worker] WebGPU initialization failed; falling back to WASM backend:',
        err,
      );
      return 'wasm';
    }
  })();

  try {
    return await backendInitPromise;
  } catch (err) {
    backendInitPromise = null;
    throw err;
  }
}

function isValidSpatialDim(dim: number | string | undefined): dim is number {
  return typeof dim === 'number' && Number.isFinite(dim) && dim >= 128 && dim <= 1280;
}

function inspectDetectSession(
  nextSession: ort.InferenceSession,
  urlHint?: string,
): DetectModelSpec {
  const inputName = nextSession.inputNames[0] ?? 'images';
  const outputName = nextSession.outputNames[0] ?? 'output0';
  let inputSize =
    urlHint && /(?:^|[^0-9])320(?:[^0-9]|$)/.test(urlHint) ? 320 : DEFAULT_DETECT_INPUT_SIZE;

  try {
    const metadata = nextSession.inputMetadata;
    if (Array.isArray(metadata) && metadata.length > 0) {
      const entry = metadata.find((m) => m.name === inputName) ?? metadata[0];
      if (entry && entry.isTensor) {
        const shape = entry.shape;
        if (Array.isArray(shape) && shape.length === 4) {
          const d1 = shape[1];
          const d2 = shape[2];
          const d3 = shape[3];

          if (d1 === 3 && d3 !== 3) {
            if (isValidSpatialDim(d2)) {
              inputSize = d2;
            } else if (isValidSpatialDim(d3)) {
              inputSize = d3;
            }
          } else if (d3 === 3 && d1 !== 3) {
            if (isValidSpatialDim(d1)) {
              inputSize = d1;
            } else if (isValidSpatialDim(d2)) {
              inputSize = d2;
            }
          } else if (isValidSpatialDim(d2)) {
            inputSize = d2;
          } else if (isValidSpatialDim(d3)) {
            inputSize = d3;
          } else if (isValidSpatialDim(d1)) {
            inputSize = d1;
          }
        }
      }
    }
  } catch {
    // Metadata inspection is best-effort; defaults cover standard 640x640 YOLOv8n/YOLO11n.
  }

  return { inputName, outputName, inputSize };
}

async function createSessionFromBytes(
  bytes: Uint8Array,
  generation: number,
  urlHint?: string,
): Promise<void> {
  const preferredBackend = await ensureWorkerRuntime();
  if (generation !== loadGeneration) return;

  if (session) {
    const old = session;
    session = null;
    await old.release();
  }
  resetSmoothingState();

  let nextSession: ort.InferenceSession;
  let activeBackend: DetectExecutionBackend = preferredBackend;

  if (preferredBackend === 'webgpu') {
    postStatus('Compiling YOLO WebGPU ONNX session...');
    try {
      nextSession = await ort.InferenceSession.create(bytes, {
        executionProviders: ['webgpu'],
        graphOptimizationLevel: 'all',
      });
    } catch (webgpuErr) {
      if (generation !== loadGeneration) return;
      console.warn(
        '[Kinoform Detect Worker] WebGPU session creation failed; retrying with WASM backend:',
        webgpuErr,
      );
      postStatus('WebGPU session failed; compiling YOLO WASM fallback...');
      activeBackend = 'wasm';
      nextSession = await ort.InferenceSession.create(bytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
    }
  } else {
    postStatus('Compiling YOLO WASM ONNX session...');
    nextSession = await ort.InferenceSession.create(bytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
  }

  if (generation !== loadGeneration) {
    await nextSession.release();
    return;
  }

  session = nextSession;
  modelSpec = inspectDetectSession(nextSession, urlHint);

  const backendLabel = activeBackend === 'webgpu' ? 'Worker WebGPU' : 'Worker WASM';
  postStatus(`Ready (${backendLabel}: YOLO NCHW float32 ${modelSpec.inputSize}px)`);

  workerSelf.postMessage({
    type: 'ready',
    inputName: modelSpec.inputName,
    outputName: modelSpec.outputName,
    inputSize: modelSpec.inputSize,
    backend: activeBackend,
  });
}

function resolveOutputLayout(
  dims: readonly number[],
  rawLength: number,
): { numChannels: number; numBoxes: number; channelsFirst: boolean } {
  let d1 = 0;
  let d2 = 0;

  if (dims.length === 3) {
    d1 = dims[1];
    d2 = dims[2];
  } else if (dims.length === 2) {
    d1 = dims[0];
    d2 = dims[1];
  } else {
    throw new Error(
      `Unsupported YOLO output tensor rank ${dims.length} (shape [${dims.join(', ')}]).`,
    );
  }

  if (d1 <= 0 || d2 <= 0 || d1 * d2 > rawLength) {
    throw new Error(
      `Invalid YOLO output tensor shape [${dims.join(', ')}] for buffer length ${rawLength}.`,
    );
  }

  // Standard Ultralytics YOLOv8n / YOLO11n emits [1, 84, N] (channels-first),
  // while transposed exports emit [1, N, 84] (boxes-first).
  const d1IsChannel = d1 === 84 || (d1 >= 5 && d1 < d2 && d1 <= 128);
  const d2IsChannel = d2 === 84 || (d2 >= 5 && d2 < d1 && d2 <= 128);

  if (d1IsChannel && !d2IsChannel) {
    return { numChannels: d1, numBoxes: d2, channelsFirst: true };
  }
  if (d2IsChannel && !d1IsChannel) {
    return { numChannels: d2, numBoxes: d1, channelsFirst: false };
  }
  if (d1 <= d2) {
    return { numChannels: d1, numBoxes: d2, channelsFirst: true };
  }
  return { numChannels: d2, numBoxes: d1, channelsFirst: false };
}

function detectCoordScale(
  raw: Float32Array,
  numChannels: number,
  numBoxes: number,
  channelsFirst: boolean,
  inputSize: number,
): number {
  const sampleCount = Math.min(numBoxes, 64);
  const step = Math.max(1, Math.floor(numBoxes / Math.max(1, sampleCount)));
  let maxCoord = 0;

  if (channelsFirst) {
    const stride = numBoxes;
    for (let i = 0; i < numBoxes; i += step) {
      const cx = raw[i];
      const cy = raw[stride + i];
      const w = raw[stride * 2 + i];
      const h = raw[stride * 3 + i];
      if (cx > maxCoord) maxCoord = cx;
      if (cy > maxCoord) maxCoord = cy;
      if (w > maxCoord) maxCoord = w;
      if (h > maxCoord) maxCoord = h;
      if (maxCoord > 2.0) return 1;
    }
  } else {
    for (let i = 0; i < numBoxes; i += step) {
      const base = i * numChannels;
      const cx = raw[base];
      const cy = raw[base + 1];
      const w = raw[base + 2];
      const h = raw[base + 3];
      if (cx > maxCoord) maxCoord = cx;
      if (cy > maxCoord) maxCoord = cy;
      if (w > maxCoord) maxCoord = w;
      if (h > maxCoord) maxCoord = h;
      if (maxCoord > 2.0) return 1;
    }
  }

  return maxCoord > 0 && maxCoord <= 2.0 ? inputSize : 1;
}

/**
 * Decodes Ultralytics YOLOv8n / YOLO11n `[1, 84, N]` or `[1, N, 84]` outputs,
 * un-letterboxes into normalized [0, 1] UV space, runs Greedy NMS (IoU 0.45),
 * smooths the primary box (alpha 0.45 when IoU > 0.35), and packs the GPU BoxBuffer.
 */
function decodeAndPackBoxes(
  raw: Float32Array,
  dims: readonly number[],
  inputSize: number,
  lb: LetterboxTransform,
  confThreshold: number,
  classFilter: number,
): { boxBuffer: Float32Array<ArrayBuffer>; boxes: DetectedBox[] } {
  const { numChannels, numBoxes, channelsFirst } = resolveOutputLayout(dims, raw.length);
  const numClasses = Math.min(numChannels - 4, COCO_CLASSES.length);
  if (numClasses <= 0) {
    throw new Error(`YOLO output tensor has no class channels (shape [${dims.join(', ')}]).`);
  }

  const threshold = Number.isFinite(confThreshold)
    ? clamp(confThreshold, 0.01, 0.99)
    : DEFAULT_CONF_THRESHOLD;
  const filterClass = Number.isFinite(classFilter) ? Math.trunc(classFilter) : -1;

  const coordScale = detectCoordScale(raw, numChannels, numBoxes, channelsFirst, inputSize);
  const invScaledW = 1 / Math.max(1e-6, lb.scaledW);
  const invScaledH = 1 / Math.max(1e-6, lb.scaledH);

  const candidates: DetectedBox[] = [];

  if (channelsFirst) {
    const stride = numBoxes;
    const stride2 = stride * 2;
    const stride3 = stride * 3;
    const stride4 = stride * 4;

    for (let i = 0; i < numBoxes; i++) {
      let bestScore = -1;
      let bestClass = -1;
      let offset = stride4 + i;
      for (let c = 0; c < numClasses; c++) {
        const s = raw[offset];
        if (s > bestScore) {
          bestScore = s;
          bestClass = c;
        }
        offset += stride;
      }

      if (bestScore < threshold || bestClass < 0) continue;
      if (filterClass >= 0 && bestClass !== filterClass) continue;

      const cx = raw[i] * coordScale;
      const cy = raw[stride + i] * coordScale;
      const w = raw[stride2 + i] * coordScale;
      const h = raw[stride3 + i] * coordScale;

      if (w <= 0 || h <= 0) continue;

      const x0 = clamp((cx - w * 0.5 - lb.padX) * invScaledW, 0, 1);
      const y0 = clamp((cy - h * 0.5 - lb.padY) * invScaledH, 0, 1);
      const x1 = clamp((cx + w * 0.5 - lb.padX) * invScaledW, 0, 1);
      const y1 = clamp((cy + h * 0.5 - lb.padY) * invScaledH, 0, 1);

      if (x1 - x0 <= 1e-4 || y1 - y0 <= 1e-4) continue;

      candidates.push({
        x0,
        y0,
        x1,
        y1,
        score: clamp(bestScore, 0, 1),
        classId: bestClass,
        label: COCO_CLASSES[bestClass] ?? `class_${bestClass}`,
      });
    }
  } else {
    for (let i = 0; i < numBoxes; i++) {
      const base = i * numChannels;
      let bestScore = -1;
      let bestClass = -1;
      for (let c = 0; c < numClasses; c++) {
        const s = raw[base + 4 + c];
        if (s > bestScore) {
          bestScore = s;
          bestClass = c;
        }
      }

      if (bestScore < threshold || bestClass < 0) continue;
      if (filterClass >= 0 && bestClass !== filterClass) continue;

      const cx = raw[base] * coordScale;
      const cy = raw[base + 1] * coordScale;
      const w = raw[base + 2] * coordScale;
      const h = raw[base + 3] * coordScale;

      if (w <= 0 || h <= 0) continue;

      const x0 = clamp((cx - w * 0.5 - lb.padX) * invScaledW, 0, 1);
      const y0 = clamp((cy - h * 0.5 - lb.padY) * invScaledH, 0, 1);
      const x1 = clamp((cx + w * 0.5 - lb.padX) * invScaledW, 0, 1);
      const y1 = clamp((cy + h * 0.5 - lb.padY) * invScaledH, 0, 1);

      if (x1 - x0 <= 1e-4 || y1 - y0 <= 1e-4) continue;

      candidates.push({
        x0,
        y0,
        x1,
        y1,
        score: clamp(bestScore, 0, 1),
        classId: bestClass,
        label: COCO_CLASSES[bestClass] ?? `class_${bestClass}`,
      });
    }
  }

  candidates.sort((a, b) => b.score - a.score);
  if (candidates.length > MAX_NMS_CANDIDATES) {
    candidates.length = MAX_NMS_CANDIDATES;
  }

  // Greedy NMS keeping top MAX_BOXES sorted by descending confidence
  const boxes: DetectedBox[] = [];
  for (let i = 0; i < candidates.length && boxes.length < MAX_BOXES; i++) {
    const cand = candidates[i];
    let suppressed = false;
    for (let j = 0; j < boxes.length; j++) {
      if (computeIoU(cand, boxes[j]) > NMS_IOU_THRESHOLD) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      boxes.push(cand);
    }
  }

  // Gentle exponential smoothing on primary box (boxes[0]) to prevent ROI crop jitter
  if (boxes.length > 0) {
    const primary = boxes[0];
    if (prevPrimaryBox && computeIoU(primary, prevPrimaryBox) > PRIMARY_SMOOTH_IOU_MIN) {
      primary.x0 = clamp(
        prevPrimaryBox.x0 + (primary.x0 - prevPrimaryBox.x0) * PRIMARY_SMOOTH_ALPHA,
        0,
        1,
      );
      primary.y0 = clamp(
        prevPrimaryBox.y0 + (primary.y0 - prevPrimaryBox.y0) * PRIMARY_SMOOTH_ALPHA,
        0,
        1,
      );
      primary.x1 = clamp(
        prevPrimaryBox.x1 + (primary.x1 - prevPrimaryBox.x1) * PRIMARY_SMOOTH_ALPHA,
        0,
        1,
      );
      primary.y1 = clamp(
        prevPrimaryBox.y1 + (primary.y1 - prevPrimaryBox.y1) * PRIMARY_SMOOTH_ALPHA,
        0,
        1,
      );
    }
    prevPrimaryBox = {
      x0: primary.x0,
      y0: primary.y0,
      x1: primary.x1,
      y1: primary.y1,
      score: primary.score,
      classId: primary.classId,
    };
  } else {
    prevPrimaryBox = null;
  }

  // Pack GPU-ready BoxBuffer: MAX_BOXES * 8 floats = 16 * vec4<f32> = 256 bytes
  // Box i: vec4(x0, y0, x1, y1), vec4(score, classId, 0, 0)
  const boxBuffer = new Float32Array(MAX_BOXES * 8);
  for (let i = 0; i < boxes.length; i++) {
    const b = boxes[i];
    const base = i * 8;
    boxBuffer[base] = b.x0;
    boxBuffer[base + 1] = b.y0;
    boxBuffer[base + 2] = b.x1;
    boxBuffer[base + 3] = b.y1;
    boxBuffer[base + 4] = b.score;
    boxBuffer[base + 5] = b.classId;
    boxBuffer[base + 6] = 0;
    boxBuffer[base + 7] = 0;
  }

  return { boxBuffer, boxes };
}

async function runInference(
  frameBitmap: ImageBitmap,
  seqId: number,
  confThreshold: number,
  classFilter: number,
): Promise<void> {
  let bitmapClosed = false;
  const closeBitmap = (): void => {
    if (!bitmapClosed) {
      frameBitmap.close();
      bitmapClosed = true;
    }
  };

  if (!session || inferBusy) {
    closeBitmap();
    workerSelf.postMessage({
      type: 'infer-error',
      seqId,
      message: !session
        ? 'Detect worker model session is not ready.'
        : 'Detect worker inference is already busy.',
    });
    return;
  }

  inferBusy = true;
  const t0 = performance.now();

  try {
    const activeSession = session;
    const spec = modelSpec;
    const size = spec.inputSize;

    const srcW = Math.max(1, frameBitmap.width);
    const srcH = Math.max(1, frameBitmap.height);
    const scale = Math.min(size / srcW, size / srcH);
    const scaledW = srcW * scale;
    const scaledH = srcH * scale;
    const padX = (size - scaledW) * 0.5;
    const padY = (size - scaledH) * 0.5;
    const lb: LetterboxTransform = { scale, scaledW, scaledH, padX, padY };

    const ctx = ensureOffscreenContext(size);
    ctx.fillStyle = LETTERBOX_PAD_STYLE;
    ctx.fillRect(0, 0, size, size);
    ctx.drawImage(frameBitmap, padX, padY, scaledW, scaledH);
    closeBitmap();

    const rgba = ctx.getImageData(0, 0, size, size).data;
    const inputData = packRgbaToNchwFloat32(rgba, size);
    const inputTensor = new ort.Tensor('float32', inputData, [1, 3, size, size]);

    try {
      const results = await activeSession.run({ [spec.inputName]: inputTensor });
      const outTensor = results[spec.outputName];
      try {
        if (!outTensor) {
          throw new Error(`Expected YOLO output tensor "${spec.outputName}" not found.`);
        }
        if (outTensor.type !== 'float32') {
          throw new Error(
            `Unsupported YOLO output dtype "${outTensor.type}" (expected float32).`,
          );
        }

        const raw = (await outTensor.getData()) as Float32Array;
        const { boxBuffer, boxes } = decodeAndPackBoxes(
          raw,
          outTensor.dims,
          size,
          lb,
          confThreshold,
          classFilter,
        );
        const inferenceMs = performance.now() - t0;

        workerSelf.postMessage(
          {
            type: 'result',
            seqId,
            boxBuffer,
            boxes,
            inferenceMs,
            inputSize: size,
          },
          [boxBuffer.buffer],
        );
      } finally {
        for (const tensor of Object.values(results)) {
          tensor.dispose();
        }
      }
    } finally {
      inputTensor.dispose();
    }
  } catch (err) {
    workerSelf.postMessage({
      type: 'infer-error',
      seqId,
      message: err instanceof Error ? err.message : String(err),
    });
  } finally {
    closeBitmap();
    inferBusy = false;
  }
}

if (isWorkerContext && !isPthreadWorker) {
  workerSelf.onmessage = (ev: MessageEvent<DetectWorkerInMessage>): void => {
    const msg = ev.data;
    switch (msg.type) {
      case 'load-url': {
        activeAbort?.abort();
        const controller = new AbortController();
        activeAbort = controller;
        const gen = ++loadGeneration;
        void (async () => {
          try {
            const bytes = await downloadModelBytes(
              msg.url,
              (statusMsg) => {
                if (gen === loadGeneration) postStatus(statusMsg);
              },
              controller.signal,
            );
            if (gen !== loadGeneration) return;
            await enqueueOp(async () => {
              if (gen !== loadGeneration) return;
              await createSessionFromBytes(bytes, gen, msg.url);
            });
          } catch (err) {
            if (gen !== loadGeneration) return;
            workerSelf.postMessage({
              type: 'load-error',
              message: err instanceof Error ? err.message : String(err),
            });
          }
        })();
        break;
      }

      case 'load-bytes': {
        activeAbort?.abort();
        activeAbort = null;
        const gen = ++loadGeneration;
        const bytes = new Uint8Array(msg.bytes);
        void enqueueOp(async () => {
          if (gen !== loadGeneration) return;
          try {
            await createSessionFromBytes(bytes, gen);
          } catch (err) {
            if (gen !== loadGeneration) return;
            workerSelf.postMessage({
              type: 'load-error',
              message: err instanceof Error ? err.message : String(err),
            });
          }
        });
        break;
      }

      case 'infer': {
        void enqueueOp(async () => {
          await runInference(msg.frameBitmap, msg.seqId, msg.confThreshold, msg.classFilter);
        });
        break;
      }

      case 'dispose': {
        loadGeneration += 1;
        activeAbort?.abort();
        activeAbort = null;
        resetSmoothingState();
        void enqueueOp(async () => {
          if (session) {
            const s = session;
            session = null;
            await s.release().catch(() => undefined);
          }
          workerSelf.close();
        });
        break;
      }
    }
  };
}
