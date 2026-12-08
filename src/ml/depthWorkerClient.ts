import type { DepthModelSize } from './depthEngine';
import type { WorkerInMessage, WorkerOutMessage } from './depthWorker';

export interface WorkerDepthResult {
  seqId: number;
  normalizedDepth: Float32Array;
  width: number;
  height: number;
  inferenceMs: number;
  effectiveModelSize: DepthModelSize;
}

interface PendingLoad {
  resolve: () => void;
  reject: (err: Error) => void;
  onStatus: (msg: string) => void;
}

interface PendingInfer {
  seqId: number;
  resolve: (result: WorkerDepthResult | null) => void;
  reject: (err: Error) => void;
}

export class DepthWorkerClient {
  private readonly worker: Worker;
  private ready = false;
  private busy = false;
  private disposed = false;
  private forcedModelSize: DepthModelSize | null = null;
  private cachedModelBytes: Uint8Array | null = null;
  private pendingLoad: PendingLoad | null = null;
  private pendingInfer: PendingInfer | null = null;

  constructor() {
    this.worker = new Worker(new URL('./depthWorker.ts', import.meta.url), {
      type: 'module',
    });
    this.worker.onmessage = (ev: MessageEvent<WorkerOutMessage>) => {
      this.handleMessage(ev.data);
    };
    this.worker.onerror = (ev: ErrorEvent) => {
      const err = new Error(ev.message || 'Depth inference Web Worker crashed.');
      this.busy = false;
      this.ready = false;
      if (this.pendingLoad) {
        const load = this.pendingLoad;
        this.pendingLoad = null;
        load.reject(err);
      }
      if (this.pendingInfer) {
        const infer = this.pendingInfer;
        this.pendingInfer = null;
        infer.reject(err);
      }
    };
  }

  get isReady(): boolean {
    return this.ready && !this.disposed;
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
   * Returns the most recently loaded ONNX model bytes so switching back to main-thread
   * zero-copy mode avoids re-downloading the model.
   */
  getCachedModelBytes(): Uint8Array | null {
    return this.cachedModelBytes;
  }

  loadFromUrl(url: string, onStatus: (msg: string) => void): Promise<void> {
    if (this.disposed) {
      return Promise.reject(new Error('DepthWorkerClient has been disposed.'));
    }
    this.supersedePendingLoad();
    this.ready = false;
    this.forcedModelSize = null;

    return new Promise<void>((resolve, reject) => {
      this.pendingLoad = { resolve, reject, onStatus };
      const msg: WorkerInMessage = { type: 'load-url', url };
      try {
        this.worker.postMessage(msg);
      } catch (err) {
        this.pendingLoad = null;
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  loadFromBytes(bytes: Uint8Array, onStatus: (msg: string) => void): Promise<void> {
    if (this.disposed) {
      return Promise.reject(new Error('DepthWorkerClient has been disposed.'));
    }
    this.supersedePendingLoad();
    this.ready = false;
    this.forcedModelSize = null;
    this.cachedModelBytes = bytes;

    // Clone before transferring so the caller's cached Uint8Array is never detached.
    const transferCopy = bytes.slice();

    return new Promise<void>((resolve, reject) => {
      this.pendingLoad = { resolve, reject, onStatus };
      const msg: WorkerInMessage = { type: 'load-bytes', bytes: transferCopy.buffer };
      try {
        this.worker.postMessage(msg, [transferCopy.buffer]);
      } catch (err) {
        this.pendingLoad = null;
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  /**
   * Transfers ownership of `bitmap` to the inference worker and resolves with the
   * smoothed [0, 1] normalized depth map (transferred back zero-copy).
   * If the worker is not ready, busy, or disposed, `bitmap` is closed immediately and null is returned.
   */
  inferFromBitmap(
    bitmap: ImageBitmap,
    modelSize: DepthModelSize,
    seqId: number,
  ): Promise<WorkerDepthResult | null> {
    if (this.disposed || !this.ready || this.busy) {
      bitmap.close();
      return Promise.resolve(null);
    }

    this.busy = true;
    return new Promise<WorkerDepthResult | null>((resolve, reject) => {
      this.pendingInfer = { seqId, resolve, reject };
      const msg: WorkerInMessage = {
        type: 'infer',
        frameBitmap: bitmap,
        modelSize,
        seqId,
      };
      try {
        this.worker.postMessage(msg, [bitmap]);
      } catch (err) {
        this.busy = false;
        this.pendingInfer = null;
        try {
          bitmap.close();
        } catch {
          // Ignore if bitmap was already detached/closed.
        }
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.ready = false;
    this.busy = false;

    if (this.pendingLoad) {
      const load = this.pendingLoad;
      this.pendingLoad = null;
      load.reject(new Error('DepthWorkerClient disposed.'));
    }
    if (this.pendingInfer) {
      const infer = this.pendingInfer;
      this.pendingInfer = null;
      infer.resolve(null);
    }

    try {
      const msg: WorkerInMessage = { type: 'dispose' };
      this.worker.postMessage(msg);
    } catch {
      // Ignore errors if worker is already terminating.
    }
    setTimeout(() => {
      this.worker.terminate();
    }, 200);
  }

  private supersedePendingLoad(): void {
    if (this.pendingLoad) {
      const prev = this.pendingLoad;
      this.pendingLoad = null;
      prev.reject(new Error('Superseded by a newer model load request.'));
    }
  }

  private handleMessage(msg: WorkerOutMessage): void {
    switch (msg.type) {
      case 'status': {
        this.pendingLoad?.onStatus(msg.message);
        break;
      }

      case 'ready': {
        this.ready = true;
        this.forcedModelSize = msg.forcedModelSize;
        if (msg.bytes) {
          this.cachedModelBytes = new Uint8Array(msg.bytes);
        }
        if (this.pendingLoad) {
          const load = this.pendingLoad;
          this.pendingLoad = null;
          load.resolve();
        }
        break;
      }

      case 'load-error': {
        this.ready = false;
        if (this.pendingLoad) {
          const load = this.pendingLoad;
          this.pendingLoad = null;
          load.reject(new Error(msg.message));
        }
        break;
      }

      case 'result': {
        this.busy = false;
        this.forcedModelSize = msg.forcedModelSize;
        if (this.pendingInfer && this.pendingInfer.seqId === msg.seqId) {
          const infer = this.pendingInfer;
          this.pendingInfer = null;
          infer.resolve({
            seqId: msg.seqId,
            normalizedDepth: msg.normalizedDepth,
            width: msg.width,
            height: msg.height,
            inferenceMs: msg.inferenceMs,
            effectiveModelSize: msg.effectiveModelSize,
          });
        }
        break;
      }

      case 'infer-error': {
        this.busy = false;
        this.forcedModelSize = msg.forcedModelSize;
        if (this.pendingInfer && this.pendingInfer.seqId === msg.seqId) {
          const infer = this.pendingInfer;
          this.pendingInfer = null;
          infer.reject(new Error(msg.message));
        }
        break;
      }
    }
  }
}
