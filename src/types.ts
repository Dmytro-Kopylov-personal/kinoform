import type { DepthModelSize } from './ml/depthEngine';
import type { MaskModelSize } from './ml/maskWorkerClient';

export type SourceKind = 'synth' | 'webcam' | 'file';

export type ViewMode =
  | 'refract'
  | 'contours'
  | 'kaleido'
  | 'depth'
  | 'flow'
  | 'source'
  | 'split'
  | 'trails'
  | 'posefield'
  | 'mask';

export type IoMode = 'worker-isolated' | 'zero-copy' | 'naive-cpu';

export const VIEW_MODE_INDEX: Record<ViewMode, number> = {
  refract: 0,
  contours: 1,
  kaleido: 2,
  depth: 3,
  flow: 4,
  source: 5,
  split: 6,
  trails: 7,
  posefield: 8,
  mask: 9,
};

export interface PipelineConfig {
  viewMode: ViewMode;
  ioMode: IoMode;
  modelSize: DepthModelSize;
  maskSize: MaskModelSize;
  cadence: number;
  warpEnabled: boolean;
  intensity: number;
  advectGain: number;
  trailDecay: number;
}

export interface GraphExecutionFlags {
  useFlow: boolean;
  useDepth: boolean;
  useDepthWarp: boolean;
  useMask: boolean;
  useMaskWarp: boolean;
  usePose: boolean;
  useFeedback: boolean;
  depthFromSynth: boolean;
}

export interface TelemetrySnapshot {
  fps: number;
  dtMs: number;
  frameMs: number;
  fastLaneGpuMs: number | null;
  slowLaneMs: number | null;
  maskMs: number | null;
  poseMs: number | null;
  activeKeypoints: number;
  readbacksPerFrame: number;
  droppedFrames: number;
  gpuTimersSupported: boolean;
  modelReady: boolean;
  maskReady: boolean;
  poseReady: boolean;
  modelBusy: boolean;
  slowTickJustRan: boolean;
  effectiveModelSize: DepthModelSize | null;
}
