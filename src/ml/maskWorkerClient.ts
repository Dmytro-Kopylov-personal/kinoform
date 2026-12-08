import type { MaskWorkerInMessage, MaskWorkerOutMessage } from './maskWorker';

export const VALID_MASK_SIZES = [256, 320, 384, 512] as const;
export type MaskModelSize = (typeof VALID_MASK_SIZES)[number];
export const DEFAULT_MASK_SIZE: MaskModelSize = 256;
export const MAX_MASK_SIZE = 512;

export interface MaskWorkerResult {
  seqId: number;
  maskData: Float32Array;
  width: number;
  height: number;
  inferenceMs: number;
  effectiveSize: MaskModelSize;
}

interface PendingLoad {
  resolve: () => void;
  reject: (err: Error) => void;
  onStatus: (msg: string) => void;
}

interface PendingInfer {
  seqId: number;
  resolve: (result: MaskWorkerResult | null) => void;
  reject: (err: Error) => void;
}

export class MaskWorkerClient {
  private readonly worker: Worker;
  private ready = false;
  private busy = false;
  private disposed = false;
  private forcedSize: MaskModelSize | null = null;
  private pendingLoad: PendingLoad | null = null;
  private pendingInfer: PendingInfer | null = null;

  constructor() {
    this.worker = new Worker(new URL('./maskWorker.ts', import.meta.url), {
      type: 'module',
    });
    this.worker.onmessage = (ev: MessageEvent<MaskWorkerOutMessage>) => {
      this.handleMessage(ev.data);
    };
    this.worker.onerror = (ev: ErrorEvent) => {
      const err = new Error(ev.message || 'Matting inference Web Worker crashed.');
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
   * Non-null when the loaded ONNX export is fixed to a specific spatial size (e.g. 512).
   * Null when the model accepts dynamic requested spatial sizes.
   */
  get effectiveSize(): MaskModelSize | null {
    return this.forcedSize;
  }

  loadFromUrl(url: string, onStatus: (msg: string) => void): Promise<void> {
    if (this.disposed) {
      return Promise.reject(new Error('MaskWorkerClient has been disposed.'));
    }
    this.supersedePendingLoad();
    this.ready = false;
    this.forcedSize = null;

    return new Promise<void>((resolve, reject) => {
      this.pendingLoad = { resolve, reject, onStatus };
      const msg: MaskWorkerInMessage = { type: 'load-url', url };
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
      return Promise.reject(new Error('MaskWorkerClient has been disposed.'));
    }
    this.supersedePendingLoad();
    this.ready = false;
    this.forcedSize = null;

    // Clone before transferring so the caller's Uint8Array is never detached.
    const transferCopy = bytes.slice();

    return new Promise<void>((resolve, reject) => {
      this.pendingLoad = { resolve, reject, onStatus };
      const msg: MaskWorkerInMessage = { type: 'load-bytes', bytes: transferCopy.buffer };
      try {
        this.worker.postMessage(msg, [transferCopy.buffer]);
      } catch (err) {
        this.pendingLoad = null;
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  /**
   * Transfers ownership of `bitmap` to the matting worker and resolves with the [0, 1]
   * foreground alpha matte (transferred back zero-copy).
   * If the worker is not ready, busy, or disposed, `bitmap` is closed immediately and null is returned.
   */
  inferFromBitmap(
    bitmap: ImageBitmap,
    size: MaskModelSize,
    seqId: number,
  ): Promise<MaskWorkerResult | null> {
    if (this.disposed || !this.ready || this.busy) {
      bitmap.close();
      return Promise.resolve(null);
    }

    this.busy = true;
    return new Promise<MaskWorkerResult | null>((resolve, reject) => {
      this.pendingInfer = { seqId, resolve, reject };
      const msg: MaskWorkerInMessage = {
        type: 'infer',
        frameBitmap: bitmap,
        size,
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
      load.reject(new Error('MaskWorkerClient disposed.'));
    }
    if (this.pendingInfer) {
      const infer = this.pendingInfer;
      this.pendingInfer = null;
      infer.resolve(null);
    }

    try {
      const msg: MaskWorkerInMessage = { type: 'dispose' };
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
      prev.reject(new Error('Superseded by a newer matting model load request.'));
    }
  }

  private handleMessage(msg: MaskWorkerOutMessage): void {
    switch (msg.type) {
      case 'status': {
        this.pendingLoad?.onStatus(msg.message);
        break;
      }

      case 'ready': {
        this.ready = true;
        this.forcedSize = msg.forcedSize;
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
        this.forcedSize = msg.forcedSize;
        if (this.pendingInfer && this.pendingInfer.seqId === msg.seqId) {
          const infer = this.pendingInfer;
          this.pendingInfer = null;
          infer.resolve({
            seqId: msg.seqId,
            maskData: msg.maskData,
            width: msg.width,
            height: msg.height,
            inferenceMs: msg.inferenceMs,
            effectiveSize: msg.effectiveSize,
          });
        }
        break;
      }

      case 'infer-error': {
        this.busy = false;
        this.forcedSize = msg.forcedSize;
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
