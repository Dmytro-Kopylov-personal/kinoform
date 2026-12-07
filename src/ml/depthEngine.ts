import * as ort from 'onnxruntime-web/webgpu';

export const DEPTH_MODEL_SIZE = 518; // Depth Anything V2 Small native 518x518 (37 * 14)

export interface DepthZeroCopyResult {
  gpuBuffer: GPUBuffer;
  width: number;
  height: number;
  inferenceMs: number;
  dispose: () => void;
}

export interface DepthNaiveResult {
  normalizedDepth: Float32Array;
  width: number;
  height: number;
  inferenceMs: number;
}

export class DepthEngine {
  private session: ort.InferenceSession | null = null;
  private inputName = 'pixel_values';
  private outputName = 'predicted_depth';
  private busy = false;
  private naiveCanvas: HTMLCanvasElement;
  private naiveCtx: CanvasRenderingContext2D;
  private naiveInputData: Float32Array;

  constructor() {
    this.naiveCanvas = document.createElement('canvas');
    this.naiveCanvas.width = DEPTH_MODEL_SIZE;
    this.naiveCanvas.height = DEPTH_MODEL_SIZE;
    const ctx = this.naiveCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Could not create 2D context for naive benchmark comparison.');
    this.naiveCtx = ctx;
    this.naiveInputData = new Float32Array(3 * DEPTH_MODEL_SIZE * DEPTH_MODEL_SIZE);
  }

  get isReady(): boolean {
    return this.session !== null;
  }

  get isBusy(): boolean {
    return this.busy;
  }

  async loadFromUrl(url: string, onStatus: (msg: string) => void): Promise<void> {
    onStatus('Downloading ONNX model...');
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`Model download failed (${res.status} ${res.statusText}). Try local .onnx or another variant.`);
    }

    const total = Number(res.headers.get('content-length') ?? '0');
    const reader = res.body?.getReader();
    let buffer: Uint8Array;

    if (reader && total > 0) {
      const chunks: Uint8Array[] = [];
      let loaded = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        loaded += value.byteLength;
        const pct = Math.min(100, Math.round((loaded / total) * 100));
        onStatus(`Downloading model... ${pct}% (${(loaded / 1_048_576).toFixed(1)} MB)`);
      }
      buffer = new Uint8Array(loaded);
      let offset = 0;
      for (const c of chunks) {
        buffer.set(c, offset);
        offset += c.byteLength;
      }
    } else {
      buffer = new Uint8Array(await res.arrayBuffer());
    }

    await this.loadFromBytes(buffer, onStatus);
  }

  async loadFromBytes(bytes: Uint8Array, onStatus: (msg: string) => void): Promise<void> {
    if (this.session) {
      await this.session.release();
      this.session = null;
    }

    onStatus('Compiling WebGPU ONNX session...');
    const session = await ort.InferenceSession.create(bytes, {
      executionProviders: ['webgpu'],
      preferredOutputLocation: 'gpu-buffer',
      graphOptimizationLevel: 'all',
    });

    this.session = session;
    this.inputName = session.inputNames[0] ?? 'pixel_values';
    this.outputName = session.outputNames[0] ?? 'predicted_depth';
    onStatus(`Ready (WebGPU IO-binding: ${this.inputName} -> ${this.outputName})`);
  }

  /**
   * Zero-copy GPU IO-binding inference: reads directly from a GPUBuffer written by packDepth.wgsl
   * and returns the output GPUBuffer without any CPU readback.
   */
  async runZeroCopy(inputGpuBuffer: GPUBuffer): Promise<DepthZeroCopyResult | null> {
    if (!this.session || this.busy) return null;
    this.busy = true;
    const t0 = performance.now();

    const inputTensor = ort.Tensor.fromGpuBuffer(inputGpuBuffer, {
      dataType: 'float32',
      dims: [1, 3, DEPTH_MODEL_SIZE, DEPTH_MODEL_SIZE],
    });

    try {
      const results = await this.session.run({ [this.inputName]: inputTensor });
      const outTensor = results[this.outputName];
      if (!outTensor) {
        throw new Error(`Expected output tensor "${this.outputName}" not found.`);
      }

      const dims = outTensor.dims;
      const height = dims[dims.length - 2] ?? DEPTH_MODEL_SIZE;
      const width = dims[dims.length - 1] ?? DEPTH_MODEL_SIZE;
      const inferenceMs = performance.now() - t0;

      // Keep output strictly on GPU (0 mapAsync calls).
      const gpuBuffer = outTensor.gpuBuffer;

      return {
        gpuBuffer,
        width,
        height,
        inferenceMs,
        dispose: () => {
          outTensor.dispose();
        },
      };
    } finally {
      inputTensor.dispose();
      this.busy = false;
    }
  }

  /**
   * Intentionally naive CPU readback path for apples-to-apples benchmarking:
   * 1) Draws video onto 2D canvas -> getImageData() (CPU readback #1)
   * 2) Normalizes RGB on CPU -> Float32Array
   * 3) Runs ORT -> outTensor.getData() (CPU readback #2)
   * 4) Normalizes depth on CPU so caller uploads back to GPU
   */
  async runNaiveCpu(source: HTMLVideoElement | HTMLCanvasElement): Promise<DepthNaiveResult | null> {
    if (!this.session || this.busy) return null;
    this.busy = true;
    const t0 = performance.now();

    try {
      const size = DEPTH_MODEL_SIZE;
      this.naiveCtx.drawImage(source, 0, 0, size, size);
      const img = this.naiveCtx.getImageData(0, 0, size, size).data;

      const plane = size * size;
      const buf = this.naiveInputData;
      const meanR = 0.485;
      const meanG = 0.456;
      const meanB = 0.406;
      const invR = 1 / 0.229;
      const invG = 1 / 0.224;
      const invB = 1 / 0.225;

      for (let i = 0; i < plane; i++) {
        const p = i * 4;
        buf[i] = (img[p] / 255 - meanR) * invR;
        buf[plane + i] = (img[p + 1] / 255 - meanG) * invG;
        buf[2 * plane + i] = (img[p + 2] / 255 - meanB) * invB;
      }

      const inputTensor = new ort.Tensor('float32', buf, [1, 3, size, size]);
      const results = await this.session.run({ [this.inputName]: inputTensor });
      const outTensor = results[this.outputName];
      const raw = (await outTensor.getData()) as Float32Array;
      const dims = outTensor.dims;
      const height = dims[dims.length - 2] ?? size;
      const width = dims[dims.length - 1] ?? size;

      let min = Infinity;
      let max = -Infinity;
      for (let i = 0; i < raw.length; i++) {
        const v = raw[i];
        if (v < min) min = v;
        if (v > max) max = v;
      }
      const span = Math.max(max - min, 1e-4);

      const normalized = new Float32Array(width * height);
      for (let i = 0; i < width * height; i++) {
        normalized[i] = (raw[i] - min) / span;
      }

      outTensor.dispose();
      inputTensor.dispose();

      return {
        normalizedDepth: normalized,
        width,
        height,
        inferenceMs: performance.now() - t0,
      };
    } finally {
      this.busy = false;
    }
  }
}
