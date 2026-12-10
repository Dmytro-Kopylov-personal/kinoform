import type { DepthModelSize } from './ml/depthEngine';
import type { MaskModelSize } from './ml/maskWorkerClient';
import type { DetectedBox } from './ml/detectWorkerClient';

export type SourceKind = 'synth' | 'webcam' | 'file';

export type WorkspaceMode = 'story' | 'pipeline' | 'patcher' | 'stage';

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
  | 'mask'
  | 'detect';

export type IoMode = 'worker-isolated' | 'zero-copy' | 'naive-cpu';

export type ShaderEffectMode =
  | 'refract'
  | 'chromatic'
  | 'dof'
  | 'sobel'
  | 'kawase'
  | 'dither'
  | 'normalMap'
  | 'filmGrade';

export type BlendMode =
  | 'over'
  | 'add'
  | 'screen'
  | 'multiply'
  | 'difference'
  | 'depthMerge';

export type SignalSourceKind =
  | 'flowEnergy'
  | 'depthCentroid'
  | 'poseJoint'
  | 'boxTracker'
  | 'audioFft'
  | 'lfo';

export type FluidSimMode = 'fluid' | 'reactionDiffusion';

export interface CustomWgslDiagnostic {
  line: number;
  column: number;
  severity: 'error' | 'warning' | 'info';
  message: string;
}

export interface Mp4RecorderStatus {
  state: 'idle' | 'recording' | 'finalizing' | 'unsupported' | 'error';
  framesEncoded: number;
  durationSec: number;
  estimatedBytes: number;
  codec: string;
  errorMessage?: string;
}

export interface CompiledPassInputRef {
  sourceKind:
    | 'frame'
    | 'roi'
    | 'flow'
    | 'depth'
    | 'mask'
    | 'trails'
    | 'pose'
    | 'boxes'
    | 'pool';
  nodeId: string;
  portId: string;
  poolSlot: number; // >= 0 when sourceKind === 'pool'
}

export interface CompiledPass {
  stepIndex: number;
  nodeId: string;
  kind:
    | 'shaderEffect'
    | 'blendCompositor'
    | 'fieldRemap'
    | 'customWgsl'
    | 'particleSim'
    | 'fluidSim'
    | 'fresnelOptics';
  label: string;
  outputKind: 'Texture2D' | 'DepthField';
  outputPoolSlot: number;
  inputs: Record<string, CompiledPassInputRef>;
  params: Record<string, string | number | boolean>;
  modSourceNodeId: string | null;
  modTarget: string;
}

export interface CompiledSignalExtractor {
  nodeId: string;
  source: SignalSourceKind;
  jointIndex: number;
  audioBand: 'bass' | 'mid' | 'treble';
  minOut: number;
  maxOut: number;
  smoothing: number;
  lfoHz: number;
  depthRef?: CompiledPassInputRef | null;
}

export interface ContactSheetTileSpec {
  label: string;
  sourceKind: 'frame' | 'flow' | 'depth' | 'mask' | 'roi' | 'pool';
  poolSlot: number;
}

export interface CompiledGraphSchedule {
  passes: CompiledPass[];
  signalExtractors: CompiledSignalExtractor[];
  poolSlotCount: number;
  fieldPoolSlotCount: number;
  finalOutputRef: CompiledPassInputRef | null;
  hasComposableChain: boolean;
  outputModSourceNodeId: string | null;
  outputModTarget: string;
  feedbackModSourceNodeId: string | null;
  feedbackModTarget: string;
  contactSheetTiles: ContactSheetTileSpec[];
}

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
  detect: 10,
};

export interface PipelineConfig {
  viewMode: ViewMode;
  ioMode: IoMode;
  modelSize: DepthModelSize;
  maskSize: MaskModelSize;
  cadence: number;
  maskCadence?: number;
  poseCadence?: number;
  detectCadence?: number;
  warpEnabled: boolean;
  intensity: number;
  feedbackIntensity?: number;
  advectGain: number;
  trailDecay: number;
  detectConfThreshold: number;
  detectClassFilter: number;
  roiPadding: number;
  contactSheet?: boolean;
}

export interface GraphExecutionFlags {
  useFlow: boolean;
  useDepth: boolean;
  useDepthWarp: boolean;
  useMask: boolean;
  useMaskWarp: boolean;
  usePose: boolean;
  useDetect: boolean;
  useRoi: boolean;
  useFeedback: boolean;
  depthFromSynth: boolean;
  depthFromRoi?: boolean;
  poseFromRoi?: boolean;
  useMp4Export?: boolean;
  compiledSchedule?: CompiledGraphSchedule | null;
}

export interface TelemetrySnapshot {
  fps: number;
  dtMs: number;
  frameMs: number;
  fastLaneGpuMs: number | null;
  slowLaneMs: number | null;
  maskMs: number | null;
  poseMs: number | null;
  detectMs: number | null;
  activeKeypoints: number;
  detectedBoxes: DetectedBox[];
  readbacksPerFrame: number;
  droppedFrames: number;
  gpuTimersSupported: boolean;
  modelReady: boolean;
  maskReady: boolean;
  poseReady: boolean;
  detectReady: boolean;
  modelBusy: boolean;
  slowTickJustRan: boolean;
  effectiveModelSize: DepthModelSize | null;
  nodeGpuMs: Record<string, number>;
  signalValues: Record<string, number>;
  poolTexturesActive: number;
  poolVramBytes: number;
  customWgslErrors: Record<string, CustomWgslDiagnostic[]>;
  recorderStatus: Mp4RecorderStatus;
}
