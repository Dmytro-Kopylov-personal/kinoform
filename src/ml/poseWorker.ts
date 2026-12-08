import * as ort from 'onnxruntime-web/webgpu';

export const POSE_KEYPOINT_COUNT = 17;
export const DEFAULT_POSE_INPUT_SIZE = 192;

export type PoseInputLayout = 'NHWC' | 'NCHW';
export type PoseInputDtype = 'int32' | 'uint8' | 'float32';
export type PoseExecutionBackend = 'webgpu' | 'wasm';

export type PoseWorkerInMessage =
  | { type: 'load-url'; url: string }
  | { type: 'load-bytes'; bytes: ArrayBuffer }
  | { type: 'infer'; frameBitmap: ImageBitmap; seqId: number }
  | { type: 'dispose' };

export type PoseWorkerOutMessage =
  | { type: 'status'; message: string }
  | {
      type: 'ready';
      inputName: string;
      outputName: string;
      inputSize: number;
      inputLayout: PoseInputLayout;
      inputDtype: PoseInputDtype;
      backend: PoseExecutionBackend;
    }
  | { type: 'load-error'; message: string }
  | {
      type: 'result';
      seqId: number;
      points: Float32Array;
      inferenceMs: number;
      inputSize: number;
      activeKeypoints: number;
    }
  | {
      type: 'infer-error';
      seqId: number;
      message: string;
    };

interface DedicatedWorkerScopeLike {
  onmessage: ((ev: MessageEvent<PoseWorkerInMessage>) => void) | null;
  postMessage(message: PoseWorkerOutMessage, transfer?: Transferable[]): void;
  close(): void;
}

interface PoseModelSpec {
  inputName: string;
  outputName: string;
  inputSize: number;
  layout: PoseInputLayout;
  dtype: PoseInputDtype;
}

type PackTarget = Int32Array | Uint8Array | Float32Array;

const isPthreadWorker =
  typeof self !== 'undefined' && typeof self.name === 'string' && self.name.startsWith('em-pthread');

const workerSelf = self as unknown as DedicatedWorkerScopeLike;

// One-Euro-style adaptive smoothing & velocity tracking constants (UV space [0, 1])
const KEYPOINT_SCORE_THRESHOLD = 0.22;
const REACQUIRE_SCORE_FLOOR = 0.05;
const DECAY_TIME_CONSTANT_SEC = 0.22;
const SCORE_CUTOFF_HZ = 4.0;
const MIN_CUTOFF_HZ = 1.4;
const SPEED_BETA = 12.0;
const DERIV_CUTOFF_HZ = 1.0;
const MAX_UV_SPEED = 4.0;
const STALE_RESET_MS = 1000;

let backendInitPromise: Promise<PoseExecutionBackend> | null = null;
let session: ort.InferenceSession | null = null;
let modelSpec: PoseModelSpec = {
  inputName: 'input',
  outputName: 'output_0',
  inputSize: DEFAULT_POSE_INPUT_SIZE,
  layout: 'NHWC',
  dtype: 'int32',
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

// Persistent offscreen canvas and reusable typed input buffers
let offscreenCanvas: OffscreenCanvas | null = null;
let offscreenCtx: OffscreenCanvasRenderingContext2D | null = null;
let int32InputBuf: Int32Array | null = null;
let uint8InputBuf: Uint8Array | null = null;
let float32InputBuf: Float32Array | null = null;

// Temporal smoothing & velocity state per COCO keypoint (in WebGPU UV space: u=x, v=y)
const prevX = new Float32Array(POSE_KEYPOINT_COUNT);
const prevY = new Float32Array(POSE_KEYPOINT_COUNT);
const prevScore = new Float32Array(POSE_KEYPOINT_COUNT);
const prevSpeed = new Float32Array(POSE_KEYPOINT_COUNT);
const keypointInitialized = new Uint8Array(POSE_KEYPOINT_COUNT);
let prevTimestampMs = 0;

function postStatus(message: string): void {
  workerSelf.postMessage({ type: 'status', message });
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function smoothingAlpha(cutoffHz: number, dtSec: number): number {
  const tau = 1 / (2 * Math.PI * cutoffHz);
  return 1 / (1 + tau / dtSec);
}

function resetTemporalState(): void {
  prevX.fill(0);
  prevY.fill(0);
  prevScore.fill(0);
  prevSpeed.fill(0);
  keypointInitialized.fill(0);
  prevTimestampMs = 0;
}

function ensureOffscreenContext(size: number): OffscreenCanvasRenderingContext2D {
  if (!offscreenCanvas) {
    offscreenCanvas = new OffscreenCanvas(size, size);
    const ctx = offscreenCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('Could not create 2D OffscreenCanvas context in pose worker.');
    }
    offscreenCtx = ctx;
  } else if (offscreenCanvas.width !== size || offscreenCanvas.height !== size) {
    offscreenCanvas.width = size;
    offscreenCanvas.height = size;
  }
  if (!offscreenCtx) {
    throw new Error('OffscreenCanvas 2D context is unavailable in pose worker.');
  }
  return offscreenCtx;
}

function ensureInt32Buffer(length: number): Int32Array {
  if (!int32InputBuf || int32InputBuf.length !== length) {
    int32InputBuf = new Int32Array(length);
  }
  return int32InputBuf;
}

function ensureUint8Buffer(length: number): Uint8Array {
  if (!uint8InputBuf || uint8InputBuf.length !== length) {
    uint8InputBuf = new Uint8Array(length);
  }
  return uint8InputBuf;
}

function ensureFloat32Buffer(length: number): Float32Array {
  if (!float32InputBuf || float32InputBuf.length !== length) {
    float32InputBuf = new Float32Array(length);
  }
  return float32InputBuf;
}

function packRgbaToTyped(
  rgba: Uint8ClampedArray,
  out: PackTarget,
  size: number,
  layout: PoseInputLayout,
): void {
  const pixelCount = size * size;
  if (layout === 'NHWC') {
    for (let i = 0; i < pixelCount; i++) {
      const src = i * 4;
      const dst = i * 3;
      out[dst] = rgba[src];
      out[dst + 1] = rgba[src + 1];
      out[dst + 2] = rgba[src + 2];
    }
  } else {
    const plane2 = pixelCount * 2;
    for (let i = 0; i < pixelCount; i++) {
      const src = i * 4;
      out[i] = rgba[src];
      out[pixelCount + i] = rgba[src + 1];
      out[plane2 + i] = rgba[src + 2];
    }
  }
}

function createInputTensor(rgba: Uint8ClampedArray, spec: PoseModelSpec): ort.Tensor {
  const size = spec.inputSize;
  const dims = spec.layout === 'NHWC' ? [1, size, size, 3] : [1, 3, size, size];
  const elementCount = 3 * size * size;

  if (spec.dtype === 'int32') {
    const buf = ensureInt32Buffer(elementCount);
    packRgbaToTyped(rgba, buf, size, spec.layout);
    return new ort.Tensor('int32', buf, dims);
  }

  if (spec.dtype === 'uint8') {
    const buf = ensureUint8Buffer(elementCount);
    packRgbaToTyped(rgba, buf, size, spec.layout);
    return new ort.Tensor('uint8', buf, dims);
  }

  const buf = ensureFloat32Buffer(elementCount);
  packRgbaToTyped(rgba, buf, size, spec.layout);
  return new ort.Tensor('float32', buf, dims);
}

async function downloadModelBytes(
  url: string,
  onStatus: (msg: string) => void,
  signal?: AbortSignal,
): Promise<Uint8Array> {
  onStatus('Downloading MoveNet ONNX model...');
  const res = await fetch(url, { signal });
  if (!res.ok) {
    throw new Error(
      `Pose model download failed (${res.status} ${res.statusText}). Try local .onnx or another variant.`,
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
        onStatus(`Downloading pose model... ${pct}% (${(loaded / 1_048_576).toFixed(1)} MB)`);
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

async function ensureWorkerRuntime(): Promise<PoseExecutionBackend> {
  if (backendInitPromise) return backendInitPromise;

  backendInitPromise = (async (): Promise<PoseExecutionBackend> => {
    ort.env.logLevel = 'warning';
    ort.env.wasm.proxy = false;
    // Keep WASM single-threaded inside dedicated workers so COOP/COEP never spawns em-pthread workers.
    ort.env.wasm.numThreads = 1;

    if (typeof navigator === 'undefined' || !navigator.gpu) {
      console.warn('[Kinoform Pose Worker] WebGPU unavailable; falling back to WASM backend.');
      return 'wasm';
    }

    try {
      const adapter = await navigator.gpu.requestAdapter({
        powerPreference: 'high-performance',
      });
      if (!adapter) {
        console.warn(
          '[Kinoform Pose Worker] Could not acquire WebGPU adapter; falling back to WASM backend.',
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
        console.error('[Kinoform Pose Worker] WebGPU device lost:', info.reason, info.message);
        backendInitPromise = null;
        session = null;
      });

      ort.env.webgpu.device = device;
      return 'webgpu';
    } catch (err) {
      console.warn(
        '[Kinoform Pose Worker] WebGPU initialization failed; falling back to WASM backend:',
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
  return typeof dim === 'number' && Number.isFinite(dim) && dim >= 64 && dim <= 1024;
}

function inspectPoseSession(
  nextSession: ort.InferenceSession,
  urlHint?: string,
): PoseModelSpec {
  const inputName = nextSession.inputNames[0] ?? 'input';
  const outputName = nextSession.outputNames[0] ?? 'output_0';
  let layout: PoseInputLayout = 'NHWC';
  let dtype: PoseInputDtype = 'int32';
  let inputSize =
    urlHint && urlHint.toLowerCase().includes('thunder') ? 256 : DEFAULT_POSE_INPUT_SIZE;

  try {
    const metadata = nextSession.inputMetadata;
    if (Array.isArray(metadata) && metadata.length > 0) {
      const entry = metadata.find((m) => m.name === inputName) ?? metadata[0];
      if (entry && entry.isTensor) {
        if (entry.type === 'int32') {
          dtype = 'int32';
        } else if (entry.type === 'uint8') {
          dtype = 'uint8';
        } else if (entry.type === 'float32') {
          dtype = 'float32';
        } else {
          dtype = 'float32';
        }

        const shape = entry.shape;
        if (Array.isArray(shape) && shape.length === 4) {
          const d1 = shape[1];
          const d2 = shape[2];
          const d3 = shape[3];

          if (d3 === 3 && d1 !== 3) {
            layout = 'NHWC';
            if (isValidSpatialDim(d1)) {
              inputSize = d1;
            } else if (isValidSpatialDim(d2)) {
              inputSize = d2;
            }
          } else if (d1 === 3 && d3 !== 3) {
            layout = 'NCHW';
            if (isValidSpatialDim(d2)) {
              inputSize = d2;
            } else if (isValidSpatialDim(d3)) {
              inputSize = d3;
            }
          } else if (isValidSpatialDim(d1) && d1 === d2) {
            layout = 'NHWC';
            inputSize = d1;
          } else if (isValidSpatialDim(d2) && d2 === d3) {
            layout = 'NCHW';
            inputSize = d2;
          }
        }
      }
    }
  } catch {
    // Metadata inspection is best-effort; defaults cover MoveNet Lightning NHWC int32 192x192.
  }

  return {
    inputName,
    outputName,
    inputSize,
    layout,
    dtype,
  };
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
  resetTemporalState();

  let nextSession: ort.InferenceSession;
  let activeBackend: PoseExecutionBackend = preferredBackend;

  if (preferredBackend === 'webgpu') {
    postStatus('Compiling MoveNet WebGPU ONNX session...');
    try {
      nextSession = await ort.InferenceSession.create(bytes, {
        executionProviders: ['webgpu'],
        graphOptimizationLevel: 'all',
      });
    } catch (webgpuErr) {
      if (generation !== loadGeneration) return;
      console.warn(
        '[Kinoform Pose Worker] WebGPU session creation failed; retrying with WASM backend:',
        webgpuErr,
      );
      postStatus('WebGPU session failed; compiling MoveNet WASM fallback...');
      activeBackend = 'wasm';
      nextSession = await ort.InferenceSession.create(bytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
    }
  } else {
    postStatus('Compiling MoveNet WASM ONNX session...');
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
  modelSpec = inspectPoseSession(nextSession, urlHint);

  const backendLabel = activeBackend === 'webgpu' ? 'Worker WebGPU' : 'Worker WASM';
  postStatus(
    `Ready (${backendLabel}: ${modelSpec.layout} ${modelSpec.dtype} ${modelSpec.inputSize}px)`,
  );

  workerSelf.postMessage({
    type: 'ready',
    inputName: modelSpec.inputName,
    outputName: modelSpec.outputName,
    inputSize: modelSpec.inputSize,
    inputLayout: modelSpec.layout,
    inputDtype: modelSpec.dtype,
    backend: activeBackend,
  });
}

/**
 * Parses MoveNet [1, 1, 17, 3] or [1, 17, 3] output ([y, x, score] per keypoint),
 * applies One-Euro-style adaptive smoothing + confidence decay + UV velocity tracking,
 * and packs into Float32Array(17 * 4) where each keypoint is vec4<f32>(u=x, v=y, score, speed).
 */
function smoothAndPackKeypoints(
  raw: Float32Array,
  dims: readonly number[],
  nowMs: number,
): { points: Float32Array<ArrayBuffer>; activeKeypoints: number } {
  const lastDim = dims.length > 0 ? dims[dims.length - 1] : 3;
  const stride = lastDim >= 3 ? lastDim : 3;
  if (raw.length < POSE_KEYPOINT_COUNT * stride) {
    throw new Error(
      `Unexpected MoveNet output tensor shape [${dims.join(', ')}] (expected at least ${POSE_KEYPOINT_COUNT * stride} values, got ${raw.length}).`,
    );
  }

  if (prevTimestampMs > 0 && nowMs - prevTimestampMs > STALE_RESET_MS) {
    resetTemporalState();
  }

  const dtSec =
    prevTimestampMs > 0 ? clamp((nowMs - prevTimestampMs) / 1000, 1 / 240, 0.25) : 1 / 30;
  prevTimestampMs = nowMs;

  const dAlpha = smoothingAlpha(DERIV_CUTOFF_HZ, dtSec);
  const scoreAlpha = smoothingAlpha(SCORE_CUTOFF_HZ, dtSec);
  const decay = Math.exp(-dtSec / DECAY_TIME_CONSTANT_SEC);

  const points = new Float32Array(POSE_KEYPOINT_COUNT * 4);
  let activeKeypoints = 0;

  for (let i = 0; i < POSE_KEYPOINT_COUNT; i++) {
    const base = i * stride;
    const rawY = raw[base];
    const rawX = raw[base + 1];
    const rawScore = raw[base + 2];

    const u = Number.isFinite(rawX) ? clamp(rawX, 0, 1) : 0;
    const v = Number.isFinite(rawY) ? clamp(rawY, 0, 1) : 0;
    const score = Number.isFinite(rawScore) ? clamp(rawScore, 0, 1) : 0;

    if (score >= KEYPOINT_SCORE_THRESHOLD) {
      if (keypointInitialized[i] === 0 || prevScore[i] < REACQUIRE_SCORE_FLOOR) {
        prevX[i] = u;
        prevY[i] = v;
        prevScore[i] = score;
        prevSpeed[i] = 0;
        keypointInitialized[i] = 1;
      } else {
        const rawDx = u - prevX[i];
        const rawDy = v - prevY[i];
        const rawSpeed = Math.hypot(rawDx, rawDy) / dtSec;
        const filteredDerivSpeed = prevSpeed[i] + (rawSpeed - prevSpeed[i]) * dAlpha;

        const adaptiveCutoff = MIN_CUTOFF_HZ + SPEED_BETA * filteredDerivSpeed;
        const posAlpha = smoothingAlpha(adaptiveCutoff, dtSec);

        const nextX = prevX[i] + rawDx * posAlpha;
        const nextY = prevY[i] + rawDy * posAlpha;
        const smoothDx = nextX - prevX[i];
        const smoothDy = nextY - prevY[i];
        const uvSpeed = clamp(Math.hypot(smoothDx, smoothDy) / dtSec, 0, MAX_UV_SPEED);

        prevX[i] = nextX;
        prevY[i] = nextY;
        prevScore[i] = prevScore[i] + (score - prevScore[i]) * scoreAlpha;
        prevSpeed[i] = uvSpeed;
      }
    } else if (keypointInitialized[i] !== 0) {
      // Decay confidence and velocity smoothly while holding last known position.
      prevScore[i] *= decay;
      prevSpeed[i] *= decay;
      if (prevScore[i] < 0.005) {
        prevScore[i] = 0;
        prevSpeed[i] = 0;
        keypointInitialized[i] = 0;
      }
    }

    if (prevScore[i] >= KEYPOINT_SCORE_THRESHOLD) {
      activeKeypoints += 1;
    }

    const outOffset = i * 4;
    points[outOffset] = prevX[i];
    points[outOffset + 1] = prevY[i];
    points[outOffset + 2] = prevScore[i];
    points[outOffset + 3] = clamp(prevSpeed[i], 0, MAX_UV_SPEED);
  }

  return { points, activeKeypoints };
}

async function runInference(frameBitmap: ImageBitmap, seqId: number): Promise<void> {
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
        ? 'Pose worker model session is not ready.'
        : 'Pose worker inference is already busy.',
    });
    return;
  }

  inferBusy = true;
  const t0 = performance.now();

  try {
    const activeSession = session;
    const spec = modelSpec;
    const size = spec.inputSize;

    const ctx = ensureOffscreenContext(size);
    ctx.drawImage(frameBitmap, 0, 0, size, size);
    closeBitmap();

    const rgba = ctx.getImageData(0, 0, size, size).data;
    const inputTensor = createInputTensor(rgba, spec);

    try {
      const results = await activeSession.run({ [spec.inputName]: inputTensor });
      const outTensor = results[spec.outputName];
      try {
        if (!outTensor) {
          throw new Error(`Expected pose output tensor "${spec.outputName}" not found.`);
        }
        if (outTensor.type !== 'float32') {
          throw new Error(`Unsupported pose output dtype "${outTensor.type}" (expected float32).`);
        }

        const raw = (await outTensor.getData()) as Float32Array;
        const nowMs = performance.now();
        const { points, activeKeypoints } = smoothAndPackKeypoints(raw, outTensor.dims, nowMs);
        const inferenceMs = nowMs - t0;

        workerSelf.postMessage(
          {
            type: 'result',
            seqId,
            points,
            inferenceMs,
            inputSize: size,
            activeKeypoints,
          },
          [points.buffer],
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

if (!isPthreadWorker) {
  workerSelf.onmessage = (ev: MessageEvent<PoseWorkerInMessage>): void => {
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
          await runInference(msg.frameBitmap, msg.seqId);
        });
        break;
      }

      case 'dispose': {
        loadGeneration += 1;
        activeAbort?.abort();
        activeAbort = null;
        resetTemporalState();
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
