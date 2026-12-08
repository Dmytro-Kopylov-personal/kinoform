import {
  COCO_CLASSES,
  MAX_BOXES,
  type DetectWorkerInMessage,
  type DetectWorkerOutMessage,
} from './detectWorker';

export const YOLOV8N_URL = 'https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx';
export const YOLO11N_URL = 'https://huggingface.co/booknerd/yolov11/resolve/main/yolo11n.onnx';

export { MAX_BOXES, COCO_CLASSES };

export interface DetectedBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  score: number;
  classId: number;
  label: string;
}

export interface DetectWorkerResult {
  seqId: number;
  boxBuffer: Float32Array;
  boxes: DetectedBox[];
  inferenceMs: number;
  inputSize: number;
}

interface PendingLoad {
  resolve: () => void;
  reject: (err: Error) => void;
  onStatus: (msg: string) => void;
}

interface PendingInfer {
  seqId: number;
  resolve: (result: DetectWorkerResult | null) => void;
  reject: (err: Error) => void;
}

export class DetectWorkerClient {
  private readonly worker: Worker;
  private ready = false;
  private busy = false;
  private disposed = false;
  private modelInputSize = 640;
  private pendingLoad: PendingLoad | null = null;
  private pendingInfer: PendingInfer | null = null;

  constructor() {
    this.worker = new Worker(new URL('./detectWorker.ts', import.meta.url), {
      type: 'module',
    });
    this.worker.onmessage = (ev: MessageEvent<DetectWorkerOutMessage>) => {
      this.handleMessage(ev.data);
    };
    this.worker.onerror = (ev: ErrorEvent) => {
      const err = new Error(ev.message || 'YOLO detector Web Worker crashed.');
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

  loadFromUrl(url: string, onStatus: (msg: string) => void): Promise<void> {
    if (this.disposed) {
      return Promise.reject(new Error('DetectWorkerClient has been disposed.'));
    }
    this.supersedePendingLoad();
    this.ready = false;

    return new Promise<void>((resolve, reject) => {
      this.pendingLoad = { resolve, reject, onStatus };
      const msg: DetectWorkerInMessage = { type: 'load-url', url };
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
      return Promise.reject(new Error('DetectWorkerClient has been disposed.'));
    }
    this.supersedePendingLoad();
    this.ready = false;

    // Clone before transferring so the caller's Uint8Array is never detached.
    const transferCopy = bytes.slice();

    return new Promise<void>((resolve, reject) => {
      this.pendingLoad = { resolve, reject, onStatus };
      const msg: DetectWorkerInMessage = { type: 'load-bytes', bytes: transferCopy.buffer };
      try {
        this.worker.postMessage(msg, [transferCopy.buffer]);
      } catch (err) {
        this.pendingLoad = null;
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  /**
   * Transfers ownership of `bitmap` to the YOLO worker and resolves with a GPU-ready
   * BoxBuffer (`Float32Array(MAX_BOXES * 8)`) plus parsed detections.
   * If the worker is not ready, busy, or disposed, `bitmap` is closed immediately and null is returned.
   */
  inferFromBitmap(
    bitmap: ImageBitmap,
    seqId: number,
    confThreshold = 0.35,
    classFilter = -1,
  ): Promise<DetectWorkerResult | null> {
    if (this.disposed || !this.ready || this.busy) {
      bitmap.close();
      return Promise.resolve(null);
    }

    this.busy = true;
    return new Promise<DetectWorkerResult | null>((resolve, reject) => {
      this.pendingInfer = { seqId, resolve, reject };
      const msg: DetectWorkerInMessage = {
        type: 'infer',
        frameBitmap: bitmap,
        seqId,
        confThreshold,
        classFilter,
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
      load.reject(new Error('DetectWorkerClient disposed.'));
    }
    if (this.pendingInfer) {
      const infer = this.pendingInfer;
      this.pendingInfer = null;
      infer.resolve(null);
    }

    try {
      const msg: DetectWorkerInMessage = { type: 'dispose' };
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
      prev.reject(new Error('Superseded by a newer detector model load request.'));
    }
  }

  private handleMessage(msg: DetectWorkerOutMessage): void {
    switch (msg.type) {
      case 'status': {
        this.pendingLoad?.onStatus(msg.message);
        break;
      }

      case 'ready': {
        this.ready = true;
        this.modelInputSize = msg.inputSize;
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
            boxBuffer: msg.boxBuffer,
            boxes: msg.boxes,
            inferenceMs: msg.inferenceMs,
            inputSize: msg.inputSize,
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
