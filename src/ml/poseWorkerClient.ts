import type { PoseWorkerInMessage, PoseWorkerOutMessage } from './poseWorker';

export const POSE_KEYPOINT_COUNT = 17;

export interface PoseWorkerResult {
  seqId: number;
  points: Float32Array;
  inferenceMs: number;
  inputSize: number;
  activeKeypoints: number;
}

interface PendingLoad {
  resolve: () => void;
  reject: (err: Error) => void;
  onStatus: (msg: string) => void;
}

interface PendingInfer {
  seqId: number;
  resolve: (result: PoseWorkerResult | null) => void;
  reject: (err: Error) => void;
}

export class PoseWorkerClient {
  private readonly worker: Worker;
  private ready = false;
  private busy = false;
  private disposed = false;
  private modelInputSize = 192;
  private cachedModelBytes: Uint8Array | null = null;
  private pendingLoad: PendingLoad | null = null;
  private pendingInfer: PendingInfer | null = null;

  constructor() {
    this.worker = new Worker(new URL('./poseWorker.ts', import.meta.url), {
      type: 'module',
    });
    this.worker.onmessage = (ev: MessageEvent<PoseWorkerOutMessage>) => {
      this.handleMessage(ev.data);
    };
    this.worker.onerror = (ev: ErrorEvent) => {
      const err = new Error(ev.message || 'Pose inference Web Worker crashed.');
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

  get inputSize(): number {
    return this.modelInputSize;
  }

  getCachedModelBytes(): Uint8Array | null {
    return this.cachedModelBytes;
  }

  loadFromUrl(url: string, onStatus: (msg: string) => void): Promise<void> {
    if (this.disposed) {
      return Promise.reject(new Error('PoseWorkerClient has been disposed.'));
    }
    this.supersedePendingLoad();
    this.ready = false;

    return new Promise<void>((resolve, reject) => {
      this.pendingLoad = { resolve, reject, onStatus };
      const msg: PoseWorkerInMessage = { type: 'load-url', url };
      this.worker.postMessage(msg);
    });
  }

  loadFromBytes(bytes: Uint8Array, onStatus: (msg: string) => void): Promise<void> {
    if (this.disposed) {
      return Promise.reject(new Error('PoseWorkerClient has been disposed.'));
    }
    this.supersedePendingLoad();
    this.ready = false;
    this.cachedModelBytes = bytes;

    // Clone before transferring so the caller's Uint8Array is never detached.
    const transferCopy = bytes.slice();

    return new Promise<void>((resolve, reject) => {
      this.pendingLoad = { resolve, reject, onStatus };
      const msg: PoseWorkerInMessage = { type: 'load-bytes', bytes: transferCopy.buffer };
      this.worker.postMessage(msg, [transferCopy.buffer]);
    });
  }

  /**
   * Transfers ownership of `bitmap` to the pose worker and resolves with a
   * smooth, velocity-tracked 17-keypoint PointBuffer (`Float32Array(17 * 4)`).
   * If the worker is not ready, busy, or disposed, `bitmap` is closed immediately and null is returned.
   */
  inferFromBitmap(bitmap: ImageBitmap, seqId: number): Promise<PoseWorkerResult | null> {
    if (this.disposed || !this.ready || this.busy) {
      bitmap.close();
      return Promise.resolve(null);
    }

    this.busy = true;
    return new Promise<PoseWorkerResult | null>((resolve, reject) => {
      this.pendingInfer = { seqId, resolve, reject };
      const msg: PoseWorkerInMessage = {
        type: 'infer',
        frameBitmap: bitmap,
        seqId,
      };
      this.worker.postMessage(msg, [bitmap]);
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
      load.reject(new Error('PoseWorkerClient disposed.'));
    }
    if (this.pendingInfer) {
      const infer = this.pendingInfer;
      this.pendingInfer = null;
      infer.resolve(null);
    }

    try {
      const msg: PoseWorkerInMessage = { type: 'dispose' };
      this.worker.postMessage(msg);
    } catch {
      // Ignore errors if worker is already terminating.
    }
    this.worker.terminate();
  }

  private supersedePendingLoad(): void {
    if (this.pendingLoad) {
      const prev = this.pendingLoad;
      this.pendingLoad = null;
      prev.reject(new Error('Superseded by a newer pose model load request.'));
    }
  }

  private handleMessage(msg: PoseWorkerOutMessage): void {
    switch (msg.type) {
      case 'status': {
        this.pendingLoad?.onStatus(msg.message);
        break;
      }

      case 'ready': {
        this.ready = true;
        this.modelInputSize = msg.inputSize;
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
        this.modelInputSize = msg.inputSize;
        if (this.pendingInfer && this.pendingInfer.seqId === msg.seqId) {
          const infer = this.pendingInfer;
          this.pendingInfer = null;
          infer.resolve({
            seqId: msg.seqId,
            points: msg.points,
            inferenceMs: msg.inferenceMs,
            inputSize: msg.inputSize,
            activeKeypoints: msg.activeKeypoints,
          });
        }
        break;
      }

      case 'infer-error': {
        this.busy = false;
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
