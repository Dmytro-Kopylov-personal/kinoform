import * as ort from 'onnxruntime-web/webgpu';

export const VALID_MODEL_SIZES = [224, 252, 280, 336, 392, 518] as const;
export type DepthModelSize = (typeof VALID_MODEL_SIZES)[number];
export const DEFAULT_MODEL_SIZE: DepthModelSize = 252;
export const DEPTH_MODEL_SIZE = 518; // Max buffer capacity (Depth Anything V2 Small native 518x518 = 37 * 14)

export interface DepthZeroCopyResult {
  gpuBuffer: GPUBuffer;
  width: number;
  height: number;
  inferenceMs: number;
  effectiveModelSize: DepthModelSize;
  dispose: () => void;
}

export interface DepthNaiveResult {
  normalizedDepth: Float32Array;
  width: number;
  height: number;
  inferenceMs: number;
  effectiveModelSize: DepthModelSize;
}

export function isValidModelSize(value: number): value is DepthModelSize {
  return (VALID_MODEL_SIZES as readonly number[]).includes(value);
}

/**
 * Inspects ONNX session input metadata to detect if the export has a fixed square spatial shape
 * (e.g. [1, 3, 518, 518]). Returns null when spatial dimensions are dynamic/symbolic or unknown.
 */
export function detectFixedModelSize(
  session: ort.InferenceSession,
  inputName: string,
): DepthModelSize | null {
  try {
    const metadata = session.inputMetadata;
    if (!Array.isArray(metadata) || metadata.length === 0) return null;
    const entry = metadata.find((m) => m.name === inputName) ?? metadata[0];
    if (!entry || !entry.isTensor) return null;
    const shape = entry.shape;
    if (!Array.isArray(shape) || shape.length < 4) return null;

    const h = shape[shape.length - 2];
    const w = shape[shape.length - 1];
    if (typeof h === 'number' && typeof w === 'number' && h > 0 && w > 0 && h === w) {
      if (isValidModelSize(h)) {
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
 * a fixed-518 ViT export with a smaller dynamic input resolution.
 */
export function isShapeMismatchError(err: unknown): boolean {
  const msg = (err instanceof Error ? err.message : String(err)).toLowerCase();
  return (
    msg.includes('invalid dimensions') ||
    msg.includes('dimension') ||
    msg.includes('shape') ||
    msg.includes('mismatch') ||
    msg.includes('reshape') ||
    msg.includes('broadcast') ||
    msg.includes('expected: 518') ||
    msg.includes('expected 518')
  );
}

/**
 * Downloads an ONNX model binary with streaming progress reporting.
 */
export async function downloadModelBytes(
  url: string,
  onStatus: (msg: string) => void,
  signal?: AbortSignal,
): Promise<Uint8Array> {
  onStatus('Downloading ONNX model...');
  const res = await fetch(url, { signal });
  if (!res.ok) {
    throw new Error(
      `Model download failed (${res.status} ${res.statusText}). Try local .onnx or another variant.`,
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
        onStatus(`Downloading model... ${pct}% (${(loaded / 1_048_576).toFixed(1)} MB)`);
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
 * Packs RGBA image pixels into ImageNet-normalized CHW Float32 tensor layout.
 */
export function packRgbaToChw(
  rgba: Uint8ClampedArray,
  out: Float32Array,
  size: number,
): void {
  const plane = size * size;
  const meanR = 0.485;
  const meanG = 0.456;
  const meanB = 0.406;
  const invR = 1 / 0.229;
  const invG = 1 / 0.224;
  const invB = 1 / 0.225;
  const inv255 = 1 / 255;

  for (let i = 0; i < plane; i++) {
    const p = i * 4;
    out[i] = (rgba[p] * inv255 - meanR) * invR;
    out[plane + i] = (rgba[p + 1] * inv255 - meanG) * invG;
    out[2 * plane + i] = (rgba[p + 2] * inv255 - meanB) * invB;
  }
}

export class DepthEngine {
  private session: ort.InferenceSession | null = null;
  private inputName = 'pixel_values';
  private outputName = 'predicted_depth';
  private busy = false;
  private forcedModelSize: DepthModelSize | null = null;
  private cachedModelBytes: Uint8Array | null = null;
  private naiveCanvas: HTMLCanvasElement;
  private naiveCtx: CanvasRenderingContext2D;
  private naiveInputData: Float32Array;
  private opChain: Promise<void> = Promise.resolve();
  private loadGeneration = 0;
  private activeAbort: AbortController | null = null;

  constructor() {
    this.naiveCanvas = document.createElement('canvas');
    this.naiveCanvas.width = DEFAULT_MODEL_SIZE;
    this.naiveCanvas.height = DEFAULT_MODEL_SIZE;
    const ctx = this.naiveCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Could not create 2D context for naive benchmark comparison.');
    this.naiveCtx = ctx;
    // Pre-allocate for max capacity (518x518) so any modelSize <= 518 uses a zero-copy subarray.
    this.naiveInputData = new Float32Array(3 * DEPTH_MODEL_SIZE * DEPTH_MODEL_SIZE);
  }

  private enqueueOp<T>(fn: () => Promise<T>): Promise<T> {
    const run = this.opChain.then(fn, fn);
    this.opChain = run.then(
      () => undefined,
      () => undefined,
    );
    return run;
  }

  get isReady(): boolean {
    return this.session !== null;
  }

  get isBusy(): boolean {
    return this.busy;
  }

  /**
   * Non-null when the loaded ONNX export is fixed to a specific spatial size (e.g. 518).
   * Null when the model accepts dynamic requested model sizes.
   */
  get effectiveModelSize(): DepthModelSize | null {
    return this.forcedModelSize;
  }

  /**
   * Returns the most recently loaded ONNX model bytes so switching between main-thread
   * zero-copy and Worker mode avoids re-downloading the model.
   */
  getCachedModelBytes(): Uint8Array | null {
    return this.cachedModelBytes;
  }

  async loadFromUrl(url: string, onStatus: (msg: string) => void): Promise<Uint8Array> {
    this.activeAbort?.abort();
    const controller = new AbortController();
    this.activeAbort = controller;
    const gen = ++this.loadGeneration;
    const guardedStatus = (msg: string): void => {
      if (gen === this.loadGeneration) onStatus(msg);
    };
    const buffer = await downloadModelBytes(url, guardedStatus, controller.signal);
    if (gen !== this.loadGeneration) {
      throw new Error('Superseded by a newer model load request.');
    }
    return this.loadFromBytesInternal(buffer, guardedStatus, gen);
  }

  async loadFromBytes(bytes: Uint8Array, onStatus: (msg: string) => void): Promise<Uint8Array> {
    this.activeAbort?.abort();
    this.activeAbort = null;
    const gen = ++this.loadGeneration;
    const guardedStatus = (msg: string): void => {
      if (gen === this.loadGeneration) onStatus(msg);
    };
    return this.loadFromBytesInternal(bytes, guardedStatus, gen);
  }

  private loadFromBytesInternal(
    bytes: Uint8Array,
    onStatus: (msg: string) => void,
    gen: number,
  ): Promise<Uint8Array> {
    return this.enqueueOp(async () => {
      if (gen !== this.loadGeneration) {
        throw new Error('Superseded by a newer model load request.');
      }
      if (this.session) {
        const old = this.session;
        this.session = null;
        await old.release();
      }
      this.forcedModelSize = null;

      onStatus('Compiling WebGPU ONNX session...');
      const session = await ort.InferenceSession.create(bytes, {
        executionProviders: ['webgpu'],
        preferredOutputLocation: 'gpu-buffer',
        graphOptimizationLevel: 'all',
      });

      if (gen !== this.loadGeneration) {
        await session.release();
        throw new Error('Superseded by a newer model load request.');
      }

      this.session = session;
      this.cachedModelBytes = bytes;
      this.inputName = session.inputNames[0] ?? 'pixel_values';
      this.outputName = session.outputNames[0] ?? 'predicted_depth';
      this.forcedModelSize = detectFixedModelSize(session, this.inputName);

      const shapeNote = this.forcedModelSize !== null ? ` [fixed ${this.forcedModelSize}px]` : '';
      onStatus(`Ready (WebGPU IO-binding: ${this.inputName} -> ${this.outputName})${shapeNote}`);
      return bytes;
    });
  }

  async dispose(): Promise<void> {
    this.loadGeneration += 1;
    this.activeAbort?.abort();
    this.activeAbort = null;
    await this.enqueueOp(async () => {
      if (this.session) {
        const old = this.session;
        this.session = null;
        await old.release();
      }
      this.forcedModelSize = null;
      this.busy = false;
    });
  }

  /**
   * Zero-copy GPU IO-binding inference: reads directly from a GPUBuffer written by packDepth.wgsl
   * at `modelSize` (within a pre-allocated buffer of capacity >= 518x518) and returns the output
   * GPUBuffer without any CPU readback.
   */
  async runZeroCopy(
    inputGpuBuffer: GPUBuffer,
    modelSize: DepthModelSize = DEFAULT_MODEL_SIZE,
  ): Promise<DepthZeroCopyResult | null> {
    if (!this.session || this.busy) return null;
    this.busy = true;
    return this.enqueueOp(async () => {
      const activeSession = this.session;
      if (!activeSession) {
        this.busy = false;
        return null;
      }
      const t0 = performance.now();
      const actualSize: DepthModelSize = this.forcedModelSize ?? modelSize;
      const inputTensor = ort.Tensor.fromGpuBuffer(inputGpuBuffer, {
        dataType: 'float32',
        dims: [1, 3, actualSize, actualSize],
      });

      try {
        const results = await activeSession.run({ [this.inputName]: inputTensor });
        const outTensor = results[this.outputName];
        for (const [name, tensor] of Object.entries(results)) {
          if (name !== this.outputName) {
            tensor.dispose();
          }
        }
        if (!outTensor) {
          throw new Error(`Expected output tensor "${this.outputName}" not found.`);
        }
        if (outTensor.type !== 'float32') {
          outTensor.dispose();
          throw new Error(`Unsupported depth output dtype "${outTensor.type}" (expected float32).`);
        }

        const dims = outTensor.dims;
        const height = dims[dims.length - 2] ?? actualSize;
        const width = dims[dims.length - 1] ?? actualSize;
        const inferenceMs = performance.now() - t0;

        // Keep output strictly on GPU (0 mapAsync calls).
        const gpuBuffer = outTensor.gpuBuffer;

        return {
          gpuBuffer,
          width,
          height,
          inferenceMs,
          effectiveModelSize: actualSize,
          dispose: () => {
            outTensor.dispose();
          },
        };
      } catch (err) {
        if (this.forcedModelSize === null && actualSize !== DEPTH_MODEL_SIZE && isShapeMismatchError(err)) {
          this.forcedModelSize = DEPTH_MODEL_SIZE;
          console.warn(
            `[Kinoform] ONNX model rejected ${actualSize}x${actualSize}; locking resolution to ${DEPTH_MODEL_SIZE}x${DEPTH_MODEL_SIZE}.`,
          );
          // Caller will re-pack modelInputBuf at DEPTH_MODEL_SIZE on the next tick.
          return null;
        }
        throw err;
      } finally {
        inputTensor.dispose();
        this.busy = false;
      }
    });
  }

  /**
   * Intentionally naive CPU readback path for apples-to-apples benchmarking:
   * 1) Draws video onto 2D canvas -> getImageData() (CPU readback #1)
   * 2) Normalizes RGB on CPU -> Float32Array
   * 3) Runs ORT -> outTensor.getData() (CPU readback #2)
   * 4) Normalizes depth on CPU so caller uploads back to GPU
   */
  async runNaiveCpu(
    source: CanvasImageSource,
    modelSize: DepthModelSize = DEFAULT_MODEL_SIZE,
  ): Promise<DepthNaiveResult | null> {
    if (!this.session || this.busy) return null;
    this.busy = true;
    return this.enqueueOp(async () => {
      const activeSession = this.session;
      if (!activeSession) {
        this.busy = false;
        return null;
      }
      const t0 = performance.now();

      const runAtSize = async (size: DepthModelSize): Promise<DepthNaiveResult> => {
        if (this.naiveCanvas.width !== size || this.naiveCanvas.height !== size) {
          this.naiveCanvas.width = size;
          this.naiveCanvas.height = size;
        }

        this.naiveCtx.drawImage(source, 0, 0, size, size);
        const img = this.naiveCtx.getImageData(0, 0, size, size).data;

        const inputSlice = this.naiveInputData.subarray(0, 3 * size * size);
        packRgbaToChw(img, inputSlice, size);

        const inputTensor = new ort.Tensor('float32', inputSlice, [1, 3, size, size]);
        try {
          const results = await activeSession.run({ [this.inputName]: inputTensor });
          const outTensor = results[this.outputName];
          try {
            if (!outTensor) {
              throw new Error(`Expected output tensor "${this.outputName}" not found.`);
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
            const count = width * height;

            let min = Infinity;
            let max = -Infinity;
            for (let i = 0; i < count; i++) {
              const v = raw[i];
              if (v === v) {
                if (v < min) min = v;
                if (v > max) max = v;
              }
            }
            if (!Number.isFinite(min) || !Number.isFinite(max)) {
              min = 0;
              max = 1;
            }
            const span = Math.max(max - min, 1e-4);

            const normalized = new Float32Array(count);
            for (let i = 0; i < count; i++) {
              const norm = (raw[i] - min) / span;
              normalized[i] = norm < 0 ? 0 : norm > 1 ? 1 : norm;
            }

            return {
              normalizedDepth: normalized,
              width,
              height,
              inferenceMs: performance.now() - t0,
              effectiveModelSize: size,
            };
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
        const actualSize: DepthModelSize = this.forcedModelSize ?? modelSize;
        try {
          return await runAtSize(actualSize);
        } catch (err) {
          if (this.forcedModelSize === null && actualSize !== DEPTH_MODEL_SIZE && isShapeMismatchError(err)) {
            this.forcedModelSize = DEPTH_MODEL_SIZE;
            console.warn(
              `[Kinoform] ONNX model rejected ${actualSize}x${actualSize}; falling back to ${DEPTH_MODEL_SIZE}x${DEPTH_MODEL_SIZE}.`,
            );
            return await runAtSize(DEPTH_MODEL_SIZE);
          }
          throw err;
        }
      } finally {
        this.busy = false;
      }
    });
  }
}
