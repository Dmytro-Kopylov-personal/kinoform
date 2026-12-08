import * as ort from 'onnxruntime-web/webgpu';
import type { MaskModelSize } from './maskWorkerClient';

export type MaskWorkerInMessage =
  | { type: 'load-url'; url: string }
  | { type: 'load-bytes'; bytes: ArrayBuffer }
  | { type: 'infer'; frameBitmap: ImageBitmap; size: MaskModelSize; seqId: number }
  | { type: 'dispose' };

export type MaskWorkerOutMessage =
  | { type: 'status'; message: string }
  | {
      type: 'ready';
      inputName: string;
      outputName: string;
      forcedSize: MaskModelSize | null;
      executionProvider: 'webgpu' | 'wasm';
    }
  | { type: 'load-error'; message: string }
  | {
      type: 'result';
      seqId: number;
      maskData: Float32Array;
      width: number;
      height: number;
      inferenceMs: number;
      effectiveSize: MaskModelSize;
      forcedSize: MaskModelSize | null;
    }
  | {
      type: 'infer-error';
      seqId: number;
      message: string;
      forcedSize: MaskModelSize | null;
    };

interface DedicatedWorkerScopeLike {
  onmessage: ((ev: MessageEvent<MaskWorkerInMessage>) => void) | null;
  postMessage(message: MaskWorkerOutMessage, transfer?: Transferable[]): void;
  close(): void;
}

type ExecutionProvider = 'webgpu' | 'wasm';

const isPthreadWorker =
  typeof self !== 'undefined' && typeof self.name === 'string' && self.name.startsWith('em-pthread');

const workerSelf = self as unknown as DedicatedWorkerScopeLike;

const VALID_MASK_SIZES_LIST: readonly MaskModelSize[] = [256, 320, 384, 512];
const DEFAULT_MASK_SIZE_PX: MaskModelSize = 256;
const MAX_MASK_SIZE_PX: MaskModelSize = 512;

let epInitPromise: Promise<ExecutionProvider> | null = null;
let session: ort.InferenceSession | null = null;
let inputName = 'input';
let outputName = 'output';
let forcedSize: MaskModelSize | null = null;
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

// Persistent canvas & input tensor buffer (sized for max 512x512 capacity)
let offscreenCanvas: OffscreenCanvas | null = null;
let offscreenCtx: OffscreenCanvasRenderingContext2D | null = null;
const inputBuffer = new Float32Array(3 * MAX_MASK_SIZE_PX * MAX_MASK_SIZE_PX);

function postStatus(message: string): void {
  workerSelf.postMessage({ type: 'status', message });
}

function isValidMaskSize(value: number): value is MaskModelSize {
  return (VALID_MASK_SIZES_LIST as readonly number[]).includes(value);
}

/**
 * Inspects ONNX session input metadata to detect if the export has a fixed square spatial shape
 * (e.g. [1, 3, 512, 512]). Returns null when spatial dimensions are dynamic/symbolic or unknown.
 */
function detectFixedMaskSize(
  targetSession: ort.InferenceSession,
  targetInputName: string,
): MaskModelSize | null {
  try {
    const metadata = targetSession.inputMetadata;
    if (!Array.isArray(metadata) || metadata.length === 0) return null;
    const entry = metadata.find((m) => m.name === targetInputName) ?? metadata[0];
    if (!entry || !entry.isTensor) return null;
    const shape = entry.shape;
    if (!Array.isArray(shape) || shape.length < 4) return null;

    const h = shape[shape.length - 2];
    const w = shape[shape.length - 1];
    if (typeof h === 'number' && typeof w === 'number' && h > 0 && w > 0 && h === w) {
      if (isValidMaskSize(h)) {
        return h;
      }
    }
  } catch {
    // Metadata inspection is best-effort; runtime fallback handles fixed shapes too.
  }
  return null;
}

/**
 * Heuristic check for ONNX Runtime shape/dimension mismatch errors caused by running
 * a fixed-size matting export with a different requested input resolution.
 */
function isShapeMismatchError(err: unknown): boolean {
  const msg = (err instanceof Error ? err.message : String(err)).toLowerCase();
  return (
    msg.includes('invalid dimensions') ||
    msg.includes('dimension') ||
    msg.includes('shape') ||
    msg.includes('mismatch') ||
    msg.includes('reshape') ||
    msg.includes('broadcast') ||
    msg.includes('expected: 512') ||
    msg.includes('expected 512') ||
    msg.includes('divisible')
  );
}

/**
 * Downloads an ONNX model binary with streaming progress reporting.
 */
async function downloadModelBytes(
  url: string,
  onStatus: (msg: string) => void,
  signal?: AbortSignal,
): Promise<Uint8Array> {
  onStatus('Downloading matting ONNX model...');
  const res = await fetch(url, { signal });
  if (!res.ok) {
    throw new Error(
      `Matting model download failed (${res.status} ${res.statusText}). Try local .onnx or another URL.`,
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
        onStatus(`Downloading matting model... ${pct}% (${(loaded / 1_048_576).toFixed(1)} MB)`);
      }
    } catch (err) {
      await reader.cancel().catch(() => undefined);
      throw err;
    }
    const buffer = new Uint8Array(loaded);
    let offset = 0;
    for (const c of chunks) {
      buffer.set(c, offset);
      offset += c.byteLength;
    }
    return buffer;
  }

  return new Uint8Array(await res.arrayBuffer());
}

/**
 * Packs RGBA image pixels into MODNet NCHW float32 layout:
 * mean = [0.5, 0.5, 0.5], std = [0.5, 0.5, 0.5] -> (px / 255.0 - 0.5) * 2.0.
 */
function packRgbaToModnetChw(
  rgba: Uint8ClampedArray,
  out: Float32Array,
  size: number,
): void {
  const plane = size * size;
  const inv255 = 1 / 255;

  for (let i = 0; i < plane; i++) {
    const p = i * 4;
    out[i] = (rgba[p] * inv255 - 0.5) * 2.0;
    out[plane + i] = (rgba[p + 1] * inv255 - 0.5) * 2.0;
    out[2 * plane + i] = (rgba[p + 2] * inv255 - 0.5) * 2.0;
  }
}

/**
 * Converts raw matting output tensor into clean [0, 1] alpha matte values.
 * Detects logit outputs (values outside [-0.2, 1.2]) and applies sigmoid; otherwise clamps to [0, 1].
 */
function postprocessMask(
  raw: Float32Array,
  width: number,
  height: number,
): Float32Array<ArrayBuffer> {
  const total = width * height;
  const count = Math.min(total, raw.length);
  let isLogits = false;

  for (let i = 0; i < count; i++) {
    const v = raw[i];
    if (v === v && (v < -0.2 || v > 1.2)) {
      isLogits = true;
      break;
    }
  }

  const out = new Float32Array(total);
  if (isLogits) {
    for (let i = 0; i < count; i++) {
      const v = raw[i];
      if (v !== v) {
        out[i] = 0;
      } else if (v >= 20) {
        out[i] = 1;
      } else if (v <= -20) {
        out[i] = 0;
      } else {
        out[i] = 1 / (1 + Math.exp(-v));
      }
    }
  } else {
    for (let i = 0; i < count; i++) {
      const v = raw[i];
      out[i] = v !== v || v <= 0 ? 0 : v >= 1 ? 1 : v;
    }
  }

  return out;
}

function ensureOffscreenContext(size: MaskModelSize): OffscreenCanvasRenderingContext2D {
  if (!offscreenCanvas) {
    offscreenCanvas = new OffscreenCanvas(size, size);
    const ctx = offscreenCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('Could not create 2D OffscreenCanvas context in mask worker.');
    }
    offscreenCtx = ctx;
  } else if (offscreenCanvas.width !== size || offscreenCanvas.height !== size) {
    offscreenCanvas.width = size;
    offscreenCanvas.height = size;
  }
  if (!offscreenCtx) {
    throw new Error('OffscreenCanvas 2D context is unavailable in mask worker.');
  }
  return offscreenCtx;
}

/**
 * Initializes the worker's dedicated high-performance WebGPU device (primary),
 * falling back gracefully to WASM EP if WebGPU initialization fails.
 */
async function ensureExecutionProvider(): Promise<ExecutionProvider> {
  if (epInitPromise) return epInitPromise;

  epInitPromise = (async (): Promise<ExecutionProvider> => {
    ort.env.logLevel = 'warning';
    ort.env.wasm.proxy = false;
    // Keep WASM single-threaded inside dedicated workers so COOP/COEP never spawns em-pthread workers.
    ort.env.wasm.numThreads = 1;

    if (typeof navigator === 'undefined' || !navigator.gpu) {
      console.warn('[Kinoform MaskWorker] WebGPU unavailable; falling back to WASM EP.');
      return 'wasm';
    }

    try {
      const adapter = await navigator.gpu.requestAdapter({
        powerPreference: 'high-performance',
      });
      if (!adapter) {
        console.warn('[Kinoform MaskWorker] No WebGPU adapter available; falling back to WASM EP.');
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
        console.error('[Kinoform MaskWorker] WebGPU device lost:', info.reason, info.message);
        epInitPromise = null;
        session = null;
      });

      ort.env.webgpu.device = device;
      return 'webgpu';
    } catch (err) {
      console.warn(
        '[Kinoform MaskWorker] WebGPU init failed; falling back to WASM EP:',
        err,
      );
      return 'wasm';
    }
  })();

  return epInitPromise;
}

async function createSessionFromBytes(
  bytes: Uint8Array,
  generation: number,
): Promise<void> {
  const preferredEp = await ensureExecutionProvider();

  if (generation !== loadGeneration) return;

  if (session) {
    const old = session;
    session = null;
    await old.release();
  }
  forcedSize = null;
  dynamicSizeVerified = false;

  let nextSession: ort.InferenceSession;
  let activeEp: ExecutionProvider = preferredEp;

  if (preferredEp === 'webgpu') {
    try {
      postStatus('Compiling Mask Worker WebGPU ONNX session...');
      nextSession = await ort.InferenceSession.create(bytes, {
        executionProviders: ['webgpu'],
        graphOptimizationLevel: 'all',
      });
    } catch (webgpuErr) {
      if (generation !== loadGeneration) return;
      console.warn(
        '[Kinoform MaskWorker] WebGPU session creation failed; retrying with WASM EP:',
        webgpuErr,
      );
      postStatus('WebGPU unavailable for model; compiling Mask Worker WASM ONNX session...');
      activeEp = 'wasm';
      nextSession = await ort.InferenceSession.create(bytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
    }
  } else {
    postStatus('Compiling Mask Worker WASM ONNX session...');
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
  inputName = nextSession.inputNames[0] ?? 'input';
  outputName = nextSession.outputNames[0] ?? 'output';
  forcedSize = detectFixedMaskSize(nextSession, inputName);

  const epLabel = activeEp === 'webgpu' ? 'Worker WebGPU' : 'Worker WASM';
  const shapeNote = forcedSize !== null ? ` [fixed ${forcedSize}px]` : '';
  postStatus(`Ready (${epLabel}: ${inputName} -> ${outputName})${shapeNote}`);

  workerSelf.postMessage({
    type: 'ready',
    inputName,
    outputName,
    forcedSize,
    executionProvider: activeEp,
  });
}

async function runInference(
  frameBitmap: ImageBitmap,
  requestedSize: MaskModelSize,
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
      message: !session
        ? 'Mask worker model session is not ready.'
        : 'Mask worker inference is already busy.',
      forcedSize,
    });
    return;
  }

  inferBusy = true;
  const t0 = performance.now();

  const executeAtSize = async (
    size: MaskModelSize,
    closeImmediately: boolean,
  ): Promise<{
    maskData: Float32Array<ArrayBuffer>;
    width: number;
    height: number;
    effectiveSize: MaskModelSize;
  }> => {
    const ctx = ensureOffscreenContext(size);
    ctx.drawImage(frameBitmap, 0, 0, size, size);
    if (closeImmediately) {
      closeBitmap();
    }
    const rgba = ctx.getImageData(0, 0, size, size).data;

    const inputSlice = inputBuffer.subarray(0, 3 * size * size);
    packRgbaToModnetChw(rgba, inputSlice, size);

    const inputTensor = new ort.Tensor('float32', inputSlice, [1, 3, size, size]);
    try {
      const results = await session!.run({ [inputName]: inputTensor });
      const outTensor = results[outputName];
      try {
        if (!outTensor) {
          throw new Error(`Expected output tensor "${outputName}" not found.`);
        }
        if (outTensor.type !== 'float32') {
          throw new Error(`Unsupported mask output dtype "${outTensor.type}" (expected float32).`);
        }
        const raw = (await outTensor.getData()) as Float32Array;
        const dims = outTensor.dims;
        const rawH = dims[dims.length - 2];
        const rawW = dims[dims.length - 1];
        const height = typeof rawH === 'number' && rawH > 0 ? rawH : size;
        const width = typeof rawW === 'number' && rawW > 0 ? rawW : size;
        const maskData = postprocessMask(raw, width, height);
        return { maskData, width, height, effectiveSize: size };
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
    const safeRequested: MaskModelSize = isValidMaskSize(requestedSize)
      ? requestedSize
      : DEFAULT_MASK_SIZE_PX;
    const actualSize: MaskModelSize = forcedSize ?? safeRequested;
    const canCloseImmediately =
      forcedSize !== null || actualSize === MAX_MASK_SIZE_PX || dynamicSizeVerified;

    let output: {
      maskData: Float32Array<ArrayBuffer>;
      width: number;
      height: number;
      effectiveSize: MaskModelSize;
    };

    try {
      output = await executeAtSize(actualSize, canCloseImmediately);
      if (actualSize !== MAX_MASK_SIZE_PX) {
        dynamicSizeVerified = true;
      }
      closeBitmap();
    } catch (err) {
      if (forcedSize === null && actualSize !== MAX_MASK_SIZE_PX && isShapeMismatchError(err)) {
        forcedSize = MAX_MASK_SIZE_PX;
        console.warn(
          `[Kinoform MaskWorker] ONNX model rejected ${actualSize}x${actualSize}; locking resolution to ${MAX_MASK_SIZE_PX}x${MAX_MASK_SIZE_PX}.`,
        );
        output = await executeAtSize(MAX_MASK_SIZE_PX, true);
      } else {
        throw err;
      }
    }

    const inferenceMs = performance.now() - t0;
    workerSelf.postMessage(
      {
        type: 'result',
        seqId,
        maskData: output.maskData,
        width: output.width,
        height: output.height,
        inferenceMs,
        effectiveSize: output.effectiveSize,
        forcedSize,
      },
      [output.maskData.buffer],
    );
  } catch (err) {
    workerSelf.postMessage({
      type: 'infer-error',
      seqId,
      message: err instanceof Error ? err.message : String(err),
      forcedSize,
    });
  } finally {
    closeBitmap();
    inferBusy = false;
  }
}

if (!isPthreadWorker) {
  workerSelf.onmessage = (ev: MessageEvent<MaskWorkerInMessage>): void => {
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
              await createSessionFromBytes(bytes, gen);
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
          await runInference(msg.frameBitmap, msg.size, msg.seqId);
        });
        break;
      }

      case 'dispose': {
        loadGeneration += 1;
        activeAbort?.abort();
        activeAbort = null;
        forcedSize = null;
        dynamicSizeVerified = false;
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
