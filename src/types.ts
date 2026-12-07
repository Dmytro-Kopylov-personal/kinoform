import type { DepthModelSize } from './ml/depthEngine';

export type SourceKind = 'synth' | 'webcam' | 'file';

export type ViewMode =
  | 'refract'
  | 'contours'
  | 'kaleido'
  | 'depth'
  | 'flow'
  | 'source'
  | 'split';

export type IoMode = 'worker-isolated' | 'zero-copy' | 'naive-cpu';

export const VIEW_MODE_INDEX: Record<ViewMode, number> = {
  refract: 0,
  contours: 1,
  kaleido: 2,
  depth: 3,
  flow: 4,
  source: 5,
  split: 6,
};

export interface PipelineConfig {
  viewMode: ViewMode;
  ioMode: IoMode;
  modelSize: DepthModelSize;
  cadence: number;
  warpEnabled: boolean;
  intensity: number;
  advectGain: number;
}

export interface TelemetrySnapshot {
  fps: number;
  dtMs: number;
  frameMs: number;
  fastLaneGpuMs: number | null;
  slowLaneMs: number | null;
  readbacksPerFrame: number;
  droppedFrames: number;
  gpuTimersSupported: boolean;
  modelReady: boolean;
  modelBusy: boolean;
  slowTickJustRan: boolean;
  effectiveModelSize: DepthModelSize | null;
}
