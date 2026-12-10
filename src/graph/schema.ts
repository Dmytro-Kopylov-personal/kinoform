import { DEFAULT_CUSTOM_WGSL } from '../shaders/customWgslTemplate';
import { VIEW_MODE_INDEX, type ViewMode } from '../types';

const VALID_DEPTH_SIZES = new Set([224, 252, 280, 336, 392, 518]);
const VALID_MASK_SIZES = new Set([256, 320, 384, 512]);
const VALID_IO_MODES = new Set(['worker-isolated', 'zero-copy', 'naive-cpu']);
const VALID_SOURCE_KINDS = new Set(['synth', 'webcam', 'file']);
const VALID_EFFECT_MODES = new Set([
  'refract',
  'chromatic',
  'dof',
  'sobel',
  'kawase',
  'dither',
  'normalMap',
  'filmGrade',
]);
const VALID_BLEND_MODES = new Set(['over', 'add', 'screen', 'multiply', 'difference', 'depthMerge']);
const VALID_SIGNAL_SOURCES = new Set([
  'flowEnergy',
  'depthCentroid',
  'poseJoint',
  'boxTracker',
  'audioFft',
  'lfo',
]);
const VALID_FLUID_MODES = new Set(['fluid', 'reactionDiffusion']);
const VALID_AUDIO_BANDS = new Set(['bass', 'mid', 'treble']);
const VALID_MP4_CODECS = new Set(['avc1.640028', 'avc1.42001f', 'vp09.00.41.08']);

const VALID_MOD_TARGETS: Partial<Record<NodeKind, ReadonlySet<string>>> = {
  feedbackTrail: new Set(['decay', 'none']),
  shaderEffect: new Set(['strength', 'paramA', 'paramB', 'none']),
  blendCompositor: new Set(['mix', 'depthSplit', 'none']),
  fieldRemap: new Set(['gamma', 'lo', 'hi', 'none']),
  customWgsl: new Set(['u0', 'u1', 'u2', 'u3', 'none']),
  particleSim: new Set(['turbulence', 'flowForce', 'pointSize', 'none']),
  fluidSim: new Set(['forceGain', 'viscosity', 'none']),
  fresnelOptics: new Set(['propagation', 'phaseDepth', 'dispersion', 'none']),
  outputStage: new Set(['intensity', 'none']),
};

const MAX_GRAPH_JSON_CHARS = 131_072;
const MAX_HASH_CHARS = 65_536;
const MAX_NODES = 64;
const MAX_EDGES = 256;
const MAX_ID_LEN = 64;
const MAX_NAME_LEN = 120;
const MAX_URL_LEN = 1024;
const MAX_WGSL_CHARS = 16_384;

export type PortType =
  | 'Texture2D'
  | 'VectorField'
  | 'DepthField'
  | 'MaskField'
  | 'PointBuffer'
  | 'BoxBuffer'
  | 'FeedbackField'
  | 'Scalar';

export const PORT_COLORS: Record<PortType, string> = {
  Texture2D: '#1f5673',
  VectorField: '#246850',
  DepthField: '#96601a',
  MaskField: '#b6382b',
  PointBuffer: '#664478',
  BoxBuffer: '#3d6b7c',
  FeedbackField: '#8c4a5c',
  Scalar: '#b86f1c',
};

export type NodeKind =
  | 'videoSource'
  | 'opticalFlow'
  | 'depthModel'
  | 'maskModel'
  | 'poseModel'
  | 'detectModel'
  | 'roiCrop'
  | 'feedbackTrail'
  | 'shaderEffect'
  | 'blendCompositor'
  | 'fieldRemap'
  | 'customWgsl'
  | 'particleSim'
  | 'fluidSim'
  | 'fresnelOptics'
  | 'signalExtractor'
  | 'mp4Export'
  | 'outputStage';

export interface PortDef {
  id: string;
  label: string;
  type: PortType;
  optional?: boolean;
}

export interface NodeSpec {
  kind: NodeKind;
  title: string;
  lane: 'source' | 'fast' | 'slow' | 'sink';
  description: string;
  inputs: readonly PortDef[];
  outputs: readonly PortDef[];
  defaultParams: Record<string, string | number | boolean>;
  peekView?: ViewMode;
}

export const NODE_CATALOG: Record<NodeKind, NodeSpec> = {
  videoSource: {
    kind: 'videoSource',
    title: 'Video Source',
    lane: 'source',
    description: 'Synthetic scene, webcam, or video file frame source with analytical depth fallback.',
    inputs: [],
    outputs: [
      { id: 'frame', label: 'Frame', type: 'Texture2D' },
      { id: 'synthDepth', label: 'Synth Depth', type: 'DepthField' },
    ],
    defaultParams: {
      sourceKind: 'synth',
    },
    peekView: 'source',
  },
  opticalFlow: {
    kind: 'opticalFlow',
    title: 'Optical Flow',
    lane: 'fast',
    description: '60fps WebGPU dense optical flow compute pass for field warping and advection.',
    inputs: [{ id: 'frame', label: 'Frame', type: 'Texture2D' }],
    outputs: [{ id: 'flow', label: 'Flow', type: 'VectorField' }],
    defaultParams: {
      advectGain: 0.85,
    },
    peekView: 'flow',
  },
  depthModel: {
    kind: 'depthModel',
    title: 'Depth Anything V2',
    lane: 'slow',
    description: 'Async WebGPU ONNX monocular depth estimation with optional optical flow warping.',
    inputs: [
      { id: 'frame', label: 'Frame', type: 'Texture2D' },
      { id: 'flow', label: 'Flow Warp', type: 'VectorField', optional: true },
    ],
    outputs: [{ id: 'depth', label: 'Depth', type: 'DepthField' }],
    defaultParams: {
      ioMode: 'worker-isolated',
      modelSize: 252,
      cadence: 4,
      modelUrl:
        'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_fp16.onnx',
    },
    peekView: 'depth',
  },
  maskModel: {
    kind: 'maskModel',
    title: 'Foreground Matte',
    lane: 'slow',
    description: 'Async Worker neural foreground matting with optional optical flow warping.',
    inputs: [
      { id: 'frame', label: 'Frame', type: 'Texture2D' },
      { id: 'flow', label: 'Flow Warp', type: 'VectorField', optional: true },
    ],
    outputs: [{ id: 'mask', label: 'Mask', type: 'MaskField' }],
    defaultParams: {
      maskSize: 256,
      cadence: 4,
    },
    peekView: 'mask',
  },
  poseModel: {
    kind: 'poseModel',
    title: 'Pose Keypoints',
    lane: 'slow',
    description: 'Async Worker 17-point body pose detector driving interactive dipole fields.',
    inputs: [{ id: 'frame', label: 'Frame', type: 'Texture2D' }],
    outputs: [{ id: 'pose', label: 'Pose', type: 'PointBuffer' }],
    defaultParams: {
      cadence: 2,
    },
    peekView: 'posefield',
  },
  detectModel: {
    kind: 'detectModel',
    title: 'YOLOv8n Detect',
    lane: 'slow',
    description: 'Off-main-thread YOLO object detector emitting GPU BoxBuffer (top 8 NMS detections).',
    inputs: [{ id: 'frame', label: 'Frame', type: 'Texture2D' }],
    outputs: [{ id: 'boxes', label: 'Boxes', type: 'BoxBuffer' }],
    defaultParams: {
      modelUrl: 'https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx',
      confThreshold: 0.35,
      classFilter: -1,
      cadence: 3,
    },
    peekView: 'detect',
  },
  roiCrop: {
    kind: 'roiCrop',
    title: 'WGSL ROI Crop',
    lane: 'fast',
    description: 'Zero-copy GPU affine crop of the primary BoxBuffer region (320×320 rgba8unorm).',
    inputs: [
      { id: 'frame', label: 'Frame', type: 'Texture2D' },
      { id: 'boxes', label: 'Boxes', type: 'BoxBuffer', optional: true },
    ],
    outputs: [{ id: 'roi', label: 'ROI Crop', type: 'Texture2D' }],
    defaultParams: {
      padding: 0.08,
    },
    peekView: 'detect',
  },
  feedbackTrail: {
    kind: 'feedbackTrail',
    title: 'Feedback Trail',
    lane: 'fast',
    description: 'Ping-pong GPU temporal feedback field advected by flow, depth, mask, and pose.',
    inputs: [
      { id: 'frame', label: 'Frame', type: 'Texture2D' },
      { id: 'flow', label: 'Flow', type: 'VectorField', optional: true },
      { id: 'depth', label: 'Depth', type: 'DepthField', optional: true },
      { id: 'mask', label: 'Mask', type: 'MaskField', optional: true },
      { id: 'pose', label: 'Pose', type: 'PointBuffer', optional: true },
      { id: 'mod', label: 'Mod', type: 'Scalar', optional: true },
    ],
    outputs: [{ id: 'trails', label: 'Trails', type: 'FeedbackField' }],
    defaultParams: {
      decay: 0.93,
      intensity: 0.75,
      modTarget: 'decay',
    },
    peekView: 'trails',
  },
  shaderEffect: {
    kind: 'shaderEffect',
    title: 'Shader Layer',
    lane: 'fast',
    description:
      'Stackable WebGPU compute shader layer (Refract, Chromatic, DoF, Sobel, Kawase, Dither, Normals, Film Grade).',
    inputs: [
      { id: 'in', label: 'Image', type: 'Texture2D' },
      { id: 'depth', label: 'Depth', type: 'DepthField', optional: true },
      { id: 'flow', label: 'Flow', type: 'VectorField', optional: true },
      { id: 'mask', label: 'Mask', type: 'MaskField', optional: true },
      { id: 'mod', label: 'Mod', type: 'Scalar', optional: true },
    ],
    outputs: [{ id: 'out', label: 'Out', type: 'Texture2D' }],
    defaultParams: {
      effect: 'refract',
      strength: 0.75,
      paramA: 0.45,
      paramB: 0.35,
      modTarget: 'strength',
    },
  },
  blendCompositor: {
    kind: 'blendCompositor',
    title: 'Blend / Comp',
    lane: 'fast',
    description: 'Two-layer GPU compositor supporting Over, Add, Screen, Multiply, Difference, and Depth Z-Merge.',
    inputs: [
      { id: 'a', label: 'Layer A', type: 'Texture2D' },
      { id: 'b', label: 'Layer B', type: 'Texture2D' },
      { id: 'mask', label: 'Mask', type: 'MaskField', optional: true },
      { id: 'depth', label: 'Depth', type: 'DepthField', optional: true },
      { id: 'mod', label: 'Mod', type: 'Scalar', optional: true },
    ],
    outputs: [{ id: 'out', label: 'Comp', type: 'Texture2D' }],
    defaultParams: {
      blendMode: 'screen',
      mix: 0.7,
      depthSplit: 0.5,
      modTarget: 'mix',
    },
  },
  fieldRemap: {
    kind: 'fieldRemap',
    title: 'Field Remap',
    lane: 'fast',
    description: 'Remaps, feathers, inverts, or posterizes a DepthField in VRAM before downstream shader layers.',
    inputs: [
      { id: 'in', label: 'Depth', type: 'DepthField' },
      { id: 'mod', label: 'Mod', type: 'Scalar', optional: true },
    ],
    outputs: [{ id: 'out', label: 'Depth Out', type: 'DepthField' }],
    defaultParams: {
      lo: 0.08,
      hi: 0.92,
      gamma: 1.0,
      invert: false,
      posterize: 0,
      modTarget: 'gamma',
    },
  },
  customWgsl: {
    kind: 'customWgsl',
    title: 'Custom WGSL',
    lane: 'fast',
    description: 'Live-editable WGSL compute shader hot-compiled on GPU with last-good fallback and line diagnostics.',
    inputs: [
      { id: 'tex0', label: 'Tex 0', type: 'Texture2D' },
      { id: 'tex1', label: 'Tex 1', type: 'Texture2D', optional: true },
      { id: 'depth', label: 'Depth', type: 'DepthField', optional: true },
      { id: 'flow', label: 'Flow', type: 'VectorField', optional: true },
      { id: 'mask', label: 'Mask', type: 'MaskField', optional: true },
      { id: 'mod', label: 'Mod', type: 'Scalar', optional: true },
    ],
    outputs: [{ id: 'out', label: 'Out', type: 'Texture2D' }],
    defaultParams: {
      u0: 0.65,
      u1: 0.45,
      u2: 0.35,
      u3: 0.4,
      modTarget: 'u0',
      code: DEFAULT_CUSTOM_WGSL,
    },
  },
  particleSim: {
    kind: 'particleSim',
    title: 'GPU Particles',
    lane: 'fast',
    description: '65,536-particle WebGPU compute simulation advected by optical flow, depth gradients, and pose dipoles.',
    inputs: [
      { id: 'frame', label: 'Frame', type: 'Texture2D' },
      { id: 'flow', label: 'Flow', type: 'VectorField', optional: true },
      { id: 'depth', label: 'Depth', type: 'DepthField', optional: true },
      { id: 'mask', label: 'Mask', type: 'MaskField', optional: true },
      { id: 'pose', label: 'Pose', type: 'PointBuffer', optional: true },
      { id: 'mod', label: 'Mod', type: 'Scalar', optional: true },
    ],
    outputs: [{ id: 'out', label: 'Particles', type: 'Texture2D' }],
    defaultParams: {
      turbulence: 0.55,
      flowForce: 1.15,
      decay: 0.91,
      pointSize: 1.5,
      modTarget: 'turbulence',
    },
  },
  fluidSim: {
    kind: 'fluidSim',
    title: 'Eulerian Fluid',
    lane: 'fast',
    description: 'Multi-pass 2D Navier-Stokes (advect, divergence, Jacobi pressure, project) & Gray-Scott reaction-diffusion.',
    inputs: [
      { id: 'frame', label: 'Dye', type: 'Texture2D' },
      { id: 'flow', label: 'Force', type: 'VectorField', optional: true },
      { id: 'mask', label: 'Obstacle', type: 'MaskField', optional: true },
      { id: 'mod', label: 'Mod', type: 'Scalar', optional: true },
    ],
    outputs: [{ id: 'out', label: 'Fluid', type: 'Texture2D' }],
    defaultParams: {
      simMode: 'fluid',
      viscosity: 0.985,
      forceGain: 1.4,
      dyeFade: 0.96,
      modTarget: 'forceGain',
    },
  },
  fresnelOptics: {
    kind: 'fresnelOptics',
    title: 'Fresnel Kinoform',
    lane: 'fast',
    description: 'Two-pass separable complex wave-optics Fresnel diffraction plate modulated by phase depth (Lesem 1969).',
    inputs: [
      { id: 'frame', label: 'Wavefront', type: 'Texture2D' },
      { id: 'depth', label: 'Phase', type: 'DepthField', optional: true },
      { id: 'mod', label: 'Mod', type: 'Scalar', optional: true },
    ],
    outputs: [{ id: 'out', label: 'Diffracted', type: 'Texture2D' }],
    defaultParams: {
      propagation: 0.55,
      phaseDepth: 1.1,
      dispersion: 0.45,
      modTarget: 'propagation',
    },
  },
  signalExtractor: {
    kind: 'signalExtractor',
    title: 'Signal Modulator',
    lane: 'fast',
    description: 'Extracts normalized Scalar modulation from GPU Flow Energy, Depth Centroid, Pose Joint, YOLO Box, Audio FFT, or LFO.',
    inputs: [
      { id: 'flow', label: 'Flow', type: 'VectorField', optional: true },
      { id: 'depth', label: 'Depth', type: 'DepthField', optional: true },
      { id: 'pose', label: 'Pose', type: 'PointBuffer', optional: true },
      { id: 'boxes', label: 'Boxes', type: 'BoxBuffer', optional: true },
    ],
    outputs: [{ id: 'value', label: 'Scalar', type: 'Scalar' }],
    defaultParams: {
      signalSource: 'flowEnergy',
      jointIndex: 10,
      audioBand: 'bass',
      minOut: 0.1,
      maxOut: 1.25,
      smoothing: 0.22,
      lfoHz: 0.5,
    },
  },
  mp4Export: {
    kind: 'mp4Export',
    title: 'WebCodecs MP4',
    lane: 'sink',
    description: 'Hardware VideoEncoder + ISO BMFF MP4 muxer capturing the live WebGPU stage directly to downloadable .mp4.',
    inputs: [{ id: 'in', label: 'Stage In', type: 'Texture2D' }],
    outputs: [],
    defaultParams: {
      codec: 'avc1.640028',
      bitrateMbps: 8,
      fps: 60,
    },
  },
  outputStage: {
    kind: 'outputStage',
    title: 'Output Stage',
    lane: 'sink',
    description: 'Final WebGPU composite stage supporting stacked shader graphs, classic debug views, and live Contact Sheet.',
    inputs: [
      { id: 'frame', label: 'Frame', type: 'Texture2D' },
      { id: 'depth', label: 'Depth', type: 'DepthField', optional: true },
      { id: 'flow', label: 'Flow', type: 'VectorField', optional: true },
      { id: 'mask', label: 'Mask', type: 'MaskField', optional: true },
      { id: 'trails', label: 'Trails', type: 'FeedbackField', optional: true },
      { id: 'pose', label: 'Pose', type: 'PointBuffer', optional: true },
      { id: 'boxes', label: 'Boxes', type: 'BoxBuffer', optional: true },
      { id: 'roi', label: 'ROI Crop', type: 'Texture2D', optional: true },
      { id: 'mod', label: 'Mod', type: 'Scalar', optional: true },
    ],
    outputs: [],
    defaultParams: {
      viewMode: 'refract',
      intensity: 0.7,
      contactSheet: false,
      modTarget: 'intensity',
    },
  },
};

export interface PatchNode {
  id: string;
  kind: NodeKind;
  x: number;
  y: number;
  params: Record<string, string | number | boolean>;
  bypassed?: boolean;
}

export interface PatchEdge {
  id: string;
  fromNode: string;
  fromPort: string;
  toNode: string;
  toPort: string;
}

export interface PatchGraph {
  version: 1;
  name: string;
  nodes: PatchNode[];
  edges: PatchEdge[];
}

function isNodeKind(value: unknown): value is NodeKind {
  return typeof value === 'string' && Object.prototype.hasOwnProperty.call(NODE_CATALOG, value);
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function clampNum(n: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, n));
}

function isSafeModelUrl(val: string): boolean {
  const trimmed = val.trim();
  if (trimmed.length === 0 || trimmed.length > MAX_URL_LEN) return false;
  return (
    trimmed.startsWith('https://') ||
    trimmed.startsWith('http://') ||
    trimmed.startsWith('./') ||
    trimmed.startsWith('/')
  );
}

function sanitizeNodeParams(
  kind: NodeKind,
  rawParams: Record<string, unknown>,
  baseParams?: Record<string, string | number | boolean>,
): Record<string, string | number | boolean> {
  const defaults = NODE_CATALOG[kind].defaultParams;
  const result: Record<string, string | number | boolean> = {
    ...(baseParams ?? defaults),
  };

  for (const key of Object.keys(defaults)) {
    if (!Object.prototype.hasOwnProperty.call(rawParams, key)) continue;
    const val = rawParams[key];
    const defaultVal = defaults[key];

    if (key === 'sourceKind' && typeof val === 'string' && VALID_SOURCE_KINDS.has(val)) {
      result[key] = val;
    } else if (key === 'ioMode' && typeof val === 'string' && VALID_IO_MODES.has(val)) {
      result[key] = val;
    } else if (
      key === 'viewMode' &&
      typeof val === 'string' &&
      Object.prototype.hasOwnProperty.call(VIEW_MODE_INDEX, val)
    ) {
      result[key] = val;
    } else if (key === 'modelSize' && typeof val === 'number' && VALID_DEPTH_SIZES.has(val)) {
      result[key] = val;
    } else if (key === 'maskSize' && typeof val === 'number' && VALID_MASK_SIZES.has(val)) {
      result[key] = val;
    } else if (key === 'cadence' && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = Math.round(clampNum(val, 1, 60));
    } else if (key === 'advectGain' && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = clampNum(val, 0, 1);
    } else if (key === 'decay' && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = clampNum(val, 0.5, 0.99);
    } else if (key === 'intensity' && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = clampNum(val, 0, 2);
    } else if (key === 'confThreshold' && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = clampNum(val, 0.05, 0.99);
    } else if (key === 'classFilter' && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = Math.round(clampNum(val, -1, 79));
    } else if (key === 'padding' && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = clampNum(val, 0, 0.4);
    } else if (key === 'modelUrl' && typeof val === 'string' && isSafeModelUrl(val)) {
      result[key] = val.trim();
    } else if (key === 'effect' && typeof val === 'string' && VALID_EFFECT_MODES.has(val)) {
      result[key] = val;
    } else if (key === 'blendMode' && typeof val === 'string' && VALID_BLEND_MODES.has(val)) {
      result[key] = val;
    } else if (key === 'signalSource' && typeof val === 'string' && VALID_SIGNAL_SOURCES.has(val)) {
      result[key] = val;
    } else if (key === 'simMode' && typeof val === 'string' && VALID_FLUID_MODES.has(val)) {
      result[key] = val;
    } else if (key === 'audioBand' && typeof val === 'string' && VALID_AUDIO_BANDS.has(val)) {
      result[key] = val;
    } else if (key === 'codec' && typeof val === 'string' && VALID_MP4_CODECS.has(val)) {
      result[key] = val;
    } else if (key === 'modTarget' && typeof val === 'string') {
      const allowed = VALID_MOD_TARGETS[kind];
      if (allowed && allowed.has(val)) {
        result[key] = val;
      }
    } else if (key === 'code' && typeof val === 'string' && val.length <= MAX_WGSL_CHARS) {
      result[key] = val;
    } else if (key === 'strength' && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = clampNum(val, 0, 2);
    } else if ((key === 'paramA' || key === 'paramB' || key === 'mix' || key === 'depthSplit') && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = clampNum(val, 0, 1);
    } else if ((key === 'lo' || key === 'hi') && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = clampNum(val, 0, 1);
    } else if (key === 'gamma' && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = clampNum(val, 0.2, 3.0);
    } else if (key === 'posterize' && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = Math.round(clampNum(val, 0, 24));
    } else if ((key === 'u0' || key === 'u1' || key === 'u2' || key === 'u3') && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = clampNum(val, 0, 2);
    } else if ((key === 'turbulence' || key === 'flowForce' || key === 'forceGain' || key === 'phaseDepth') && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = clampNum(val, 0, 3);
    } else if (key === 'pointSize' && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = clampNum(val, 0.5, 4);
    } else if ((key === 'viscosity' || key === 'dyeFade') && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = clampNum(val, 0.85, 0.999);
    } else if ((key === 'propagation' || key === 'dispersion') && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = clampNum(val, 0, 2);
    } else if (key === 'jointIndex' && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = Math.round(clampNum(val, 0, 16));
    } else if ((key === 'minOut' || key === 'maxOut') && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = clampNum(val, -2, 4);
    } else if (key === 'smoothing' && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = clampNum(val, 0.02, 1);
    } else if (key === 'lfoHz' && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = clampNum(val, 0.05, 8);
    } else if (key === 'bitrateMbps' && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = clampNum(val, 1, 40);
    } else if (key === 'fps' && typeof val === 'number' && Number.isFinite(val)) {
      result[key] = Math.round(clampNum(val, 15, 60));
    } else if (typeof val === typeof defaultVal) {
      if (typeof val === 'number' && Number.isFinite(val)) {
        result[key] = val;
      } else if (typeof val === 'boolean') {
        result[key] = val;
      } else if (typeof val === 'string' && val.length <= MAX_URL_LEN) {
        result[key] = val;
      }
    }
  }

  if (kind === 'fieldRemap') {
    const lo = typeof result.lo === 'number' ? result.lo : 0.08;
    const hi = typeof result.hi === 'number' ? result.hi : 0.92;
    if (lo >= hi - 0.02) {
      result.lo = Math.min(0.95, lo);
      result.hi = Math.min(1.0, Math.max(result.lo + 0.02, hi));
      if ((result.hi as number) - (result.lo as number) < 0.02) {
        result.lo = Math.max(0, (result.hi as number) - 0.02);
      }
    }
  }

  return result;
}

function isReachable(
  edges: readonly PatchEdge[],
  startNode: string,
  targetNode: string,
  ignoredTarget?: { toNode: string; toPort: string },
): boolean {
  const visited = new Set<string>();
  const stack: string[] = [startNode];

  while (stack.length > 0) {
    const current = stack.pop()!;
    if (current === targetNode) {
      return true;
    }
    if (visited.has(current)) {
      continue;
    }
    visited.add(current);

    for (const edge of edges) {
      if (
        ignoredTarget &&
        edge.toNode === ignoredTarget.toNode &&
        edge.toPort === ignoredTarget.toPort
      ) {
        continue;
      }
      if (edge.fromNode === current && !visited.has(edge.toNode)) {
        stack.push(edge.toNode);
      }
    }
  }

  return false;
}

function makeEdgeId(
  edges: readonly PatchEdge[],
  fromNode: string,
  fromPort: string,
  toNode: string,
  toPort: string,
): string {
  const base = `e:${fromNode}.${fromPort}->${toNode}.${toPort}`;
  if (!edges.some((e) => e.id === base)) {
    return base;
  }
  let suffix = 2;
  while (edges.some((e) => e.id === `${base}#${suffix}`)) {
    suffix += 1;
  }
  return `${base}#${suffix}`;
}

export function canConnect(
  graph: PatchGraph,
  fromNode: string,
  fromPort: string,
  toNode: string,
  toPort: string,
): boolean {
  if (fromNode === toNode) {
    return false;
  }

  const src = graph.nodes.find((n) => n.id === fromNode);
  const dst = graph.nodes.find((n) => n.id === toNode);
  if (!src || !dst) {
    return false;
  }

  const outDef = NODE_CATALOG[src.kind].outputs.find((p) => p.id === fromPort);
  const inDef = NODE_CATALOG[dst.kind].inputs.find((p) => p.id === toPort);
  if (!outDef || !inDef) {
    return false;
  }

  if (outDef.type !== inDef.type) {
    return false;
  }

  // Adding fromNode -> toNode introduces a cycle iff fromNode is reachable from toNode.
  if (isReachable(graph.edges, toNode, fromNode, { toNode, toPort })) {
    return false;
  }

  return true;
}

export function connectPorts(
  graph: PatchGraph,
  fromNode: string,
  fromPort: string,
  toNode: string,
  toPort: string,
): PatchGraph {
  if (!canConnect(graph, fromNode, fromPort, toNode, toPort)) {
    return graph;
  }

  const existingSame = graph.edges.find(
    (e) =>
      e.fromNode === fromNode &&
      e.fromPort === fromPort &&
      e.toNode === toNode &&
      e.toPort === toPort,
  );
  if (existingSame) {
    return graph;
  }

  const remaining = graph.edges.filter((e) => !(e.toNode === toNode && e.toPort === toPort));
  const edge: PatchEdge = {
    id: makeEdgeId(remaining, fromNode, fromPort, toNode, toPort),
    fromNode,
    fromPort,
    toNode,
    toPort,
  };

  return {
    ...graph,
    edges: [...remaining, edge],
  };
}

export function disconnectEdge(graph: PatchGraph, edgeId: string): PatchGraph {
  const nextEdges = graph.edges.filter((e) => e.id !== edgeId);
  if (nextEdges.length === graph.edges.length) {
    return graph;
  }
  return {
    ...graph,
    edges: nextEdges,
  };
}

export function addNode(
  graph: PatchGraph,
  kind: NodeKind,
  x: number,
  y: number,
): { graph: PatchGraph; node: PatchNode } {
  const existingIds = new Set(graph.nodes.map((n) => n.id));
  let idx = 1;
  let id = `${kind}-${idx}`;
  while (existingIds.has(id)) {
    idx += 1;
    id = `${kind}-${idx}`;
  }

  const node: PatchNode = {
    id,
    kind,
    x,
    y,
    params: { ...NODE_CATALOG[kind].defaultParams },
  };

  return {
    graph: {
      ...graph,
      nodes: [...graph.nodes, node],
    },
    node,
  };
}

export function removeNode(graph: PatchGraph, nodeId: string): PatchGraph {
  const target = graph.nodes.find((n) => n.id === nodeId);
  if (!target) {
    return graph;
  }

  if (target.kind === 'outputStage' || target.kind === 'videoSource') {
    const countOfKind = graph.nodes.filter((n) => n.kind === target.kind).length;
    if (countOfKind <= 1) {
      return graph;
    }
  }

  return {
    ...graph,
    nodes: graph.nodes.filter((n) => n.id !== nodeId),
    edges: graph.edges.filter((e) => e.fromNode !== nodeId && e.toNode !== nodeId),
  };
}

export function updateNodeParams(
  graph: PatchGraph,
  nodeId: string,
  patch: Record<string, string | number | boolean>,
): PatchGraph {
  let changed = false;
  const nextNodes = graph.nodes.map((node) => {
    if (node.id !== nodeId) {
      return node;
    }
    changed = true;
    return {
      ...node,
      params: sanitizeNodeParams(node.kind, patch, node.params),
    };
  });

  if (!changed) {
    return graph;
  }

  return {
    ...graph,
    nodes: nextNodes,
  };
}

export function moveNode(
  graph: PatchGraph,
  nodeId: string,
  x: number,
  y: number,
): PatchGraph {
  let changed = false;
  const nextNodes = graph.nodes.map((node) => {
    if (node.id !== nodeId) {
      return node;
    }
    changed = true;
    return {
      ...node,
      x,
      y,
    };
  });

  if (!changed) {
    return graph;
  }

  return {
    ...graph,
    nodes: nextNodes,
  };
}

export function toggleNodeBypass(graph: PatchGraph, nodeId: string): PatchGraph {
  let changed = false;
  const nextNodes = graph.nodes.map((node) => {
    if (node.id !== nodeId) return node;
    if (node.kind === 'videoSource' || node.kind === 'outputStage' || node.kind === 'mp4Export') {
      return node;
    }
    changed = true;
    return { ...node, bypassed: !node.bypassed };
  });
  return changed ? { ...graph, nodes: nextNodes } : graph;
}

export function serializeGraph(graph: PatchGraph): string {
  return JSON.stringify(graph, null, 2);
}

export function deserializeGraph(json: string): PatchGraph {
  if (json.length > MAX_GRAPH_JSON_CHARS) {
    throw new Error(`Invalid patch graph: payload exceeds ${MAX_GRAPH_JSON_CHARS} characters.`);
  }
  const parsed: unknown = JSON.parse(json);
  if (!isPlainRecord(parsed)) {
    throw new Error('Invalid patch graph: expected a JSON object.');
  }
  if (parsed.version !== 1) {
    throw new Error(`Unsupported patch graph version: ${String(parsed.version)}.`);
  }
  if (typeof parsed.name !== 'string' || parsed.name.trim().length === 0) {
    throw new Error('Invalid patch graph: "name" must be a non-empty string.');
  }
  if (!Array.isArray(parsed.nodes)) {
    throw new Error('Invalid patch graph: "nodes" must be an array.');
  }
  if (!Array.isArray(parsed.edges)) {
    throw new Error('Invalid patch graph: "edges" must be an array.');
  }
  if (parsed.nodes.length > MAX_NODES) {
    throw new Error(`Invalid patch graph: too many nodes (max ${MAX_NODES}).`);
  }
  if (parsed.edges.length > MAX_EDGES) {
    throw new Error(`Invalid patch graph: too many edges (max ${MAX_EDGES}).`);
  }

  const seenNodeIds = new Set<string>();
  const nodes: PatchNode[] = [];
  let hasSource = false;
  let hasOutput = false;

  for (const rawNode of parsed.nodes) {
    if (!isPlainRecord(rawNode)) {
      throw new Error('Invalid patch graph: every node must be an object.');
    }
    const { id, kind, x, y, params } = rawNode;
    if (typeof id !== 'string' || id.trim().length === 0 || id.length > MAX_ID_LEN) {
      throw new Error(`Invalid patch graph: node "id" must be 1..${MAX_ID_LEN} characters.`);
    }
    if (seenNodeIds.has(id)) {
      throw new Error(`Invalid patch graph: duplicate node id "${id}".`);
    }
    if (!isNodeKind(kind)) {
      throw new Error(`Invalid patch graph: unknown node kind "${String(kind)}".`);
    }
    if (typeof x !== 'number' || !Number.isFinite(x) || typeof y !== 'number' || !Number.isFinite(y)) {
      throw new Error(`Invalid patch graph: node "${id}" must have finite numeric x and y.`);
    }
    if (!isPlainRecord(params)) {
      throw new Error(`Invalid patch graph: node "${id}" params must be an object.`);
    }

    const validatedParams = sanitizeNodeParams(kind, params);

    if (kind === 'videoSource') hasSource = true;
    if (kind === 'outputStage') hasOutput = true;

    seenNodeIds.add(id);
    nodes.push({
      id,
      kind,
      x: clampNum(x, -10000, 10000),
      y: clampNum(y, -10000, 10000),
      params: validatedParams,
      ...(rawNode.bypassed === true ? { bypassed: true } : {}),
    });
  }

  if (!hasSource || !hasOutput) {
    throw new Error(
      'Invalid patch graph: graph must contain at least one Video Source and one Output Stage node.',
    );
  }

  const graph: PatchGraph = {
    version: 1,
    name: parsed.name.trim().slice(0, MAX_NAME_LEN),
    nodes,
    edges: [],
  };

  const seenEdgeIds = new Set<string>();
  const seenTargets = new Set<string>();

  for (const rawEdge of parsed.edges) {
    if (!isPlainRecord(rawEdge)) {
      throw new Error('Invalid patch graph: every edge must be an object.');
    }
    const { id, fromNode, fromPort, toNode, toPort } = rawEdge;
    if (
      typeof id !== 'string' ||
      id.trim().length === 0 ||
      id.length > MAX_ID_LEN * 3 ||
      typeof fromNode !== 'string' ||
      typeof fromPort !== 'string' ||
      typeof toNode !== 'string' ||
      typeof toPort !== 'string'
    ) {
      throw new Error('Invalid patch graph: edge fields must be non-empty strings.');
    }
    if (seenEdgeIds.has(id)) {
      throw new Error(`Invalid patch graph: duplicate edge id "${id}".`);
    }
    const targetKey = `${toNode}::${toPort}`;
    if (seenTargets.has(targetKey)) {
      throw new Error(`Invalid patch graph: multiple edges feed input port "${toNode}.${toPort}".`);
    }
    if (!canConnect(graph, fromNode, fromPort, toNode, toPort)) {
      throw new Error(
        `Invalid patch graph: illegal edge "${id}" (${fromNode}.${fromPort} -> ${toNode}.${toPort}).`,
      );
    }

    seenEdgeIds.add(id);
    seenTargets.add(targetKey);
    graph.edges.push({ id, fromNode, fromPort, toNode, toPort });
  }

  return graph;
}

function bytesToBase64Url(bytes: Uint8Array): string {
  let binary = '';
  for (let i = 0; i < bytes.length; i += 1) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function base64UrlToBytes(encoded: string): Uint8Array {
  const normalized = encoded.replace(/-/g, '+').replace(/_/g, '/');
  const padLength = (4 - (normalized.length % 4)) % 4;
  const padded = normalized + '='.repeat(padLength);
  const binary = atob(padded);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

export function encodeGraphToHash(graph: PatchGraph): string {
  const compactJson = JSON.stringify(graph);
  const bytes = new TextEncoder().encode(compactJson);
  return `#patch=${bytesToBase64Url(bytes)}`;
}

export function decodeGraphFromHash(hash: string): PatchGraph | null {
  try {
    if (hash.length > MAX_HASH_CHARS) {
      return null;
    }
    const stripped = hash.trim().replace(/^#/, '');
    if (stripped.length === 0) {
      return null;
    }

    const segments = stripped.split('&');
    const patchSegment = segments.find((seg) => seg.startsWith('patch='));
    if (!patchSegment) {
      return null;
    }

    const payload = decodeURIComponent(patchSegment.slice('patch='.length)).trim();
    if (payload.length === 0) {
      return null;
    }

    const bytes = base64UrlToBytes(payload);
    const json = new TextDecoder().decode(bytes);
    return deserializeGraph(json);
  } catch {
    return null;
  }
}
