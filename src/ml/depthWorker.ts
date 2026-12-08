import * as ort from 'onnxruntime-web/webgpu';
import {
  DEPTH_MODEL_SIZE,
  detectFixedModelSize,
  downloadModelBytes,
  isShapeMismatchError,
  packRgbaToChw,
  type DepthModelSize,
} from './depthEngine';

export type WorkerInMessage =
  | { type: 'load-url'; url: string }
  | { type: 'load-bytes'; bytes: ArrayBuffer }
  | { type: 'infer'; frameBitmap: ImageBitmap; modelSize: DepthModelSize; seqId: number }
  | { type: 'dispose' };

export type WorkerOutMessage =
  | { type: 'status'; message: string }
  | {
      type: 'ready';
      inputName: string;
      outputName: string;
      forcedModelSize: DepthModelSize | null;
      bytes?: ArrayBuffer;
    }
  | { type: 'load-error'; message: string }
  | {
      type: 'result';
      seqId: number;
      normalizedDepth: Float32Array;
      width: number;
      height: number;
      inferenceMs: number;
      effectiveModelSize: DepthModelSize;
      forcedModelSize: DepthModelSize | null;
    }
  | {
      type: 'infer-error';
      seqId: number;
      message: string;
      forcedModelSize: DepthModelSize | null;
    };

interface DedicatedWorkerScopeLike {
  onmessage: ((ev: MessageEvent<WorkerInMessage>) => void) | null;
  postMessage(message: WorkerOutMessage, transfer?: Transferable[]): void;
  close(): void;
}

type ExecutionProvider = 'webgpu' | 'wasm';

const isPthreadWorker =
  typeof self !== 'undefined' && typeof self.name === 'string' && self.name.startsWith('em-pthread');

const workerSelf = self as unknown as DedicatedWorkerScopeLike;

const BOUNDS_SMOOTH_ALPHA = 0.25;

let epInitPromise: Promise<ExecutionProvider> | null = null;
let session: ort.InferenceSession | null = null;
let inputName = 'pixel_values';
let outputName = 'predicted_depth';
let forcedModelSize: DepthModelSize | null = null;
let dynamicSizeVerified = false;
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

// Persistent canvas & input tensor buffer (sized for max 518x518 capacity)
let offscreenCanvas: OffscreenCanvas | null = null;
let offscreenCtx: OffscreenCanvasRenderingContext2D | null = null;
const inputBuffer = new Float32Array(3 * DEPTH_MODEL_SIZE * DEPTH_MODEL_SIZE);

// Exponentially smoothed running min/max (matches GPU depthBounds.wgsl finalizeBounds alpha=0.25)
let hasSmoothBounds = false;
let smoothMin = 0;
let smoothMax = 1;

function postStatus(message: string): void {
  workerSelf.postMessage({ type: 'status', message });
}

function resetSmoothBounds(): void {
  hasSmoothBounds = false;
  smoothMin = 0;
  smoothMax = 1;
}

function ensureOffscreenContext(size: DepthModelSize): OffscreenCanvasRenderingContext2D {
  if (!offscreenCanvas) {
    offscreenCanvas = new OffscreenCanvas(size, size);
    const ctx = offscreenCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('Could not create 2D OffscreenCanvas context in depth worker.');
    }
    offscreenCtx = ctx;
  } else if (offscreenCanvas.width !== size || offscreenCanvas.height !== size) {
    offscreenCanvas.width = size;
    offscreenCanvas.height = size;
  }
  if (!offscreenCtx) {
    throw new Error('OffscreenCanvas 2D context is unavailable.');
  }
  return offscreenCtx;
}

async function ensureExecutionProvider(): Promise<ExecutionProvider> {
  if (epInitPromise) return epInitPromise;

  epInitPromise = (async (): Promise<ExecutionProvider> => {
    ort.env.logLevel = 'warning';
    ort.env.wasm.proxy = false;
    // Keep WASM single-threaded inside dedicated workers so COOP/COEP never spawns em-pthread workers.
    ort.env.wasm.numThreads = 1;

    if (typeof navigator === 'undefined' || !navigator.gpu) {
      console.warn('[Kinoform DepthWorker] WebGPU unavailable; falling back to WASM EP.');
      return 'wasm';
    }

    try {
      const adapter = await navigator.gpu.requestAdapter({
        powerPreference: 'high-performance',
      });
      if (!adapter) {
        console.warn('[Kinoform DepthWorker] No WebGPU adapter available; falling back to WASM EP.');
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
        console.error('[Kinoform DepthWorker] WebGPU device lost:', info.reason, info.message);
        epInitPromise = null;
        session = null;
      });

      ort.env.webgpu.device = device;
      return 'webgpu';
    } catch (err) {
      console.warn('[Kinoform DepthWorker] WebGPU init failed; falling back to WASM EP:', err);
      return 'wasm';
    }
  })();

  try {
    return await epInitPromise;
  } catch (err) {
    epInitPromise = null;
    throw err;
  }
}

async function createSessionFromBytes(
  bytes: Uint8Array,
  generation: number,
  returnBytesToCaller: boolean,
): Promise<void> {
  const preferredEp = await ensureExecutionProvider();

  if (generation !== loadGeneration) return;

  if (session) {
    const old = session;
    session = null;
    await old.release();
  }
  forcedModelSize = null;
  dynamicSizeVerified = false;
  resetSmoothBounds();

  let nextSession: ort.InferenceSession;
  let activeEp: ExecutionProvider = preferredEp;

  if (preferredEp === 'webgpu') {
    try {
      postStatus('Compiling Worker WebGPU ONNX session...');
      nextSession = await ort.InferenceSession.create(bytes, {
        executionProviders: ['webgpu'],
        graphOptimizationLevel: 'all',
      });
    } catch (webgpuErr) {
      if (generation !== loadGeneration) return;
      console.warn(
        '[Kinoform DepthWorker] WebGPU session creation failed; retrying with WASM EP:',
        webgpuErr,
      );
      postStatus('WebGPU unavailable for model; compiling Worker WASM ONNX session...');
      activeEp = 'wasm';
      nextSession = await ort.InferenceSession.create(bytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
    }
  } else {
    postStatus('Compiling Worker WASM ONNX session...');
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
  inputName = nextSession.inputNames[0] ?? 'pixel_values';
  outputName = nextSession.outputNames[0] ?? 'predicted_depth';
  forcedModelSize = detectFixedModelSize(nextSession, inputName);

  const epLabel = activeEp === 'webgpu' ? 'Worker WebGPU' : 'Worker WASM';
  const shapeNote = forcedModelSize !== null ? ` [fixed ${forcedModelSize}px]` : '';
  postStatus(`Ready (${epLabel}: ${inputName} -> ${outputName})${shapeNote}`);

  if (returnBytesToCaller) {
    const transferableBuffer: ArrayBuffer =
      bytes.buffer instanceof ArrayBuffer &&
      bytes.byteOffset === 0 &&
      bytes.byteLength === bytes.buffer.byteLength
        ? bytes.buffer
        : bytes.slice().buffer;
    workerSelf.postMessage(
      {
        type: 'ready',
        inputName,
        outputName,
        forcedModelSize,
        bytes: transferableBuffer,
      },
      [transferableBuffer],
    );
  } else {
    workerSelf.postMessage({
      type: 'ready',
      inputName,
      outputName,
      forcedModelSize,
    });
  }
}

function normalizeWithSmoothedBounds(raw: Float32Array, count: number): Float32Array<ArrayBuffer> {
  let frameMin = Infinity;
  let frameMax = -Infinity;
  for (let i = 0; i < count; i++) {
    const v = raw[i];
    if (v === v) {
      if (v < frameMin) frameMin = v;
      if (v > frameMax) frameMax = v;
    }
  }

  if (!Number.isFinite(frameMin) || !Number.isFinite(frameMax)) {
    frameMin = 0;
    frameMax = 1;
  }
  const safeFrameMax = Math.max(frameMax, frameMin + 1e-4);

  if (!hasSmoothBounds || smoothMax <= smoothMin || smoothMax > 1e10) {
    smoothMin = frameMin;
    smoothMax = safeFrameMax;
    hasSmoothBounds = true;
  } else {
    smoothMin = smoothMin + (frameMin - smoothMin) * BOUNDS_SMOOTH_ALPHA;
    smoothMax = smoothMax + (safeFrameMax - smoothMax) * BOUNDS_SMOOTH_ALPHA;
  }

  const span = Math.max(smoothMax - smoothMin, 1e-4);
  const invSpan = 1 / span;

  const normalized = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const norm = (raw[i] - smoothMin) * invSpan;
    normalized[i] = norm < 0 ? 0 : norm > 1 ? 1 : norm;
  }
  return normalized;
}

async function runInference(
  frameBitmap: ImageBitmap,
  requestedSize: DepthModelSize,
  seqId: number,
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
      message: !session ? 'Worker model session is not ready.' : 'Worker inference is already busy.',
      forcedModelSize,
    });
    return;
  }

  inferBusy = true;
  const t0 = performance.now();

  const executeAtSize = async (
    size: DepthModelSize,
    closeImmediately: boolean,
  ): Promise<{
    normalized: Float32Array<ArrayBuffer>;
    width: number;
    height: number;
    effectiveModelSize: DepthModelSize;
  }> => {
    const ctx = ensureOffscreenContext(size);
    ctx.drawImage(frameBitmap, 0, 0, size, size);
    if (closeImmediately) {
      closeBitmap();
    }
    const rgba = ctx.getImageData(0, 0, size, size).data;

    const inputSlice = inputBuffer.subarray(0, 3 * size * size);
    packRgbaToChw(rgba, inputSlice, size);

    const inputTensor = new ort.Tensor('float32', inputSlice, [1, 3, size, size]);
    try {
      const results = await session!.run({ [inputName]: inputTensor });
      const outTensor = results[outputName];
      try {
        if (!outTensor) {
          throw new Error(`Expected output tensor "${outputName}" not found.`);
        }
        if (outTensor.type !== 'float32') {
          throw new Error(
            `Unsupported depth output dtype "${outTensor.type}" (expected float32).`,
          );
        }
        const raw = (await outTensor.getData()) as Float32Array;
        const dims = outTensor.dims;
        const height = dims[dims.length - 2] ?? size;
        const width = dims[dims.length - 1] ?? size;
        const normalized = normalizeWithSmoothedBounds(raw, width * height);
        return { normalized, width, height, effectiveModelSize: size };
      } finally {
        for (const tensor of Object.values(results)) {
          tensor.dispose();
        }
      }
    } finally {
      inputTensor.dispose();
    }
  };

  try {
    const actualSize: DepthModelSize = forcedModelSize ?? requestedSize;
    const canCloseImmediately =
      forcedModelSize !== null || actualSize === DEPTH_MODEL_SIZE || dynamicSizeVerified;

    let output: {
      normalized: Float32Array<ArrayBuffer>;
      width: number;
      height: number;
      effectiveModelSize: DepthModelSize;
    };

    try {
      output = await executeAtSize(actualSize, canCloseImmediately);
      if (actualSize !== DEPTH_MODEL_SIZE) {
        dynamicSizeVerified = true;
      }
      closeBitmap();
    } catch (err) {
      if (forcedModelSize === null && actualSize !== DEPTH_MODEL_SIZE && isShapeMismatchError(err)) {
        forcedModelSize = DEPTH_MODEL_SIZE;
        console.warn(
          `[Kinoform Worker] ONNX model rejected ${actualSize}x${actualSize}; locking resolution to ${DEPTH_MODEL_SIZE}x${DEPTH_MODEL_SIZE}.`,
        );
        output = await executeAtSize(DEPTH_MODEL_SIZE, true);
      } else {
        throw err;
      }
    }

    const inferenceMs = performance.now() - t0;
    workerSelf.postMessage(
      {
        type: 'result',
        seqId,
        normalizedDepth: output.normalized,
        width: output.width,
        height: output.height,
        inferenceMs,
        effectiveModelSize: output.effectiveModelSize,
        forcedModelSize,
      },
      [output.normalized.buffer],
    );
  } catch (err) {
    workerSelf.postMessage({
      type: 'infer-error',
      seqId,
      message: err instanceof Error ? err.message : String(err),
      forcedModelSize,
    });
  } finally {
    closeBitmap();
    inferBusy = false;
  }
}

if (!isPthreadWorker) {
  workerSelf.onmessage = (ev: MessageEvent<WorkerInMessage>): void => {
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
              await createSessionFromBytes(bytes, gen, true);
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
            await createSessionFromBytes(bytes, gen, false);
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
          await runInference(msg.frameBitmap, msg.modelSize, msg.seqId);
        });
        break;
      }

      case 'dispose': {
        loadGeneration += 1;
        activeAbort?.abort();
        activeAbort = null;
        forcedModelSize = null;
        dynamicSizeVerified = false;
        resetSmoothBounds();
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
