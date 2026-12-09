import { NODE_CATALOG, type PatchEdge, type PatchGraph, type PatchNode } from './schema';

export interface PatchPreset {
  id: string;
  label: string;
  description: string;
  create: () => PatchGraph;
}

function makeNode(
  id: string,
  kind: PatchNode['kind'],
  x: number,
  y: number,
  paramOverrides?: Record<string, string | number | boolean>,
): PatchNode {
  return {
    id,
    kind,
    x,
    y,
    params: {
      ...NODE_CATALOG[kind].defaultParams,
      ...(paramOverrides ?? {}),
    },
  };
}

function makeEdge(
  fromNode: string,
  fromPort: string,
  toNode: string,
  toPort: string,
): PatchEdge {
  return {
    id: `e:${fromNode}.${fromPort}->${toNode}.${toPort}`,
    fromNode,
    fromPort,
    toNode,
    toPort,
  };
}

function createOpticalGlassPreset(): PatchGraph {
  return {
    version: 1,
    name: 'Optical Glass',
    nodes: [
      makeNode('src-1', 'videoSource', 28, 180, { sourceKind: 'synth' }),
      makeNode('flow-1', 'opticalFlow', 260, 62, { advectGain: 0.85 }),
      makeNode('depth-1', 'depthModel', 488, 224),
      makeNode('out-1', 'outputStage', 724, 152, { viewMode: 'refract', intensity: 0.7 }),
    ],
    edges: [
      makeEdge('src-1', 'frame', 'flow-1', 'frame'),
      makeEdge('src-1', 'frame', 'depth-1', 'frame'),
      makeEdge('flow-1', 'flow', 'depth-1', 'flow'),
      makeEdge('src-1', 'frame', 'out-1', 'frame'),
      makeEdge('flow-1', 'flow', 'out-1', 'flow'),
      makeEdge('depth-1', 'depth', 'out-1', 'depth'),
    ],
  };
}

function createGhostTrailsPreset(): PatchGraph {
  return {
    version: 1,
    name: 'Ghost Trails',
    nodes: [
      makeNode('src-1', 'videoSource', 24, 184, { sourceKind: 'synth' }),
      makeNode('flow-1', 'opticalFlow', 236, 52, { advectGain: 0.9 }),
      makeNode('mask-1', 'maskModel', 332, 272, { maskSize: 256, cadence: 4 }),
      makeNode('trail-1', 'feedbackTrail', 536, 156, { decay: 0.94, intensity: 0.8 }),
      makeNode('out-1', 'outputStage', 752, 156, { viewMode: 'trails', intensity: 0.8 }),
    ],
    edges: [
      makeEdge('src-1', 'frame', 'flow-1', 'frame'),
      makeEdge('src-1', 'frame', 'mask-1', 'frame'),
      makeEdge('flow-1', 'flow', 'mask-1', 'flow'),
      makeEdge('src-1', 'frame', 'trail-1', 'frame'),
      makeEdge('flow-1', 'flow', 'trail-1', 'flow'),
      makeEdge('mask-1', 'mask', 'trail-1', 'mask'),
      makeEdge('src-1', 'frame', 'out-1', 'frame'),
      makeEdge('flow-1', 'flow', 'out-1', 'flow'),
      makeEdge('mask-1', 'mask', 'out-1', 'mask'),
      makeEdge('trail-1', 'trails', 'out-1', 'trails'),
    ],
  };
}

function createPoseDipolePreset(): PatchGraph {
  return {
    version: 1,
    name: 'Pose Dipole',
    nodes: [
      makeNode('src-1', 'videoSource', 28, 180, { sourceKind: 'synth' }),
      makeNode('flow-1', 'opticalFlow', 260, 68, { advectGain: 0.85 }),
      makeNode('pose-1', 'poseModel', 260, 284, { cadence: 2 }),
      makeNode('trail-1', 'feedbackTrail', 504, 170, { decay: 0.93, intensity: 0.78 }),
      makeNode('out-1', 'outputStage', 738, 170, { viewMode: 'posefield', intensity: 0.78 }),
    ],
    edges: [
      makeEdge('src-1', 'frame', 'flow-1', 'frame'),
      makeEdge('src-1', 'frame', 'pose-1', 'frame'),
      makeEdge('src-1', 'frame', 'trail-1', 'frame'),
      makeEdge('flow-1', 'flow', 'trail-1', 'flow'),
      makeEdge('pose-1', 'pose', 'trail-1', 'pose'),
      makeEdge('src-1', 'frame', 'out-1', 'frame'),
      makeEdge('flow-1', 'flow', 'out-1', 'flow'),
      makeEdge('pose-1', 'pose', 'out-1', 'pose'),
      makeEdge('trail-1', 'trails', 'out-1', 'trails'),
    ],
  };
}

function createFullStudioPreset(): PatchGraph {
  return {
    version: 1,
    name: 'Full 3-Model Studio',
    nodes: [
      makeNode('src-1', 'videoSource', 20, 196, { sourceKind: 'synth' }),
      makeNode('flow-1', 'opticalFlow', 240, 20, { advectGain: 0.85 }),
      makeNode('depth-1', 'depthModel', 240, 148),
      makeNode('mask-1', 'maskModel', 240, 282, { maskSize: 256, cadence: 4 }),
      makeNode('pose-1', 'poseModel', 240, 416, { cadence: 2 }),
      makeNode('trail-1', 'feedbackTrail', 478, 260, { decay: 0.93, intensity: 0.75 }),
      makeNode('out-1', 'outputStage', 708, 136, { viewMode: 'refract', intensity: 0.7 }),
    ],
    edges: [
      makeEdge('src-1', 'frame', 'flow-1', 'frame'),
      makeEdge('src-1', 'frame', 'depth-1', 'frame'),
      makeEdge('src-1', 'frame', 'mask-1', 'frame'),
      makeEdge('src-1', 'frame', 'pose-1', 'frame'),
      makeEdge('flow-1', 'flow', 'depth-1', 'flow'),
      makeEdge('flow-1', 'flow', 'mask-1', 'flow'),
      makeEdge('src-1', 'frame', 'trail-1', 'frame'),
      makeEdge('flow-1', 'flow', 'trail-1', 'flow'),
      makeEdge('depth-1', 'depth', 'trail-1', 'depth'),
      makeEdge('mask-1', 'mask', 'trail-1', 'mask'),
      makeEdge('pose-1', 'pose', 'trail-1', 'pose'),
      makeEdge('src-1', 'frame', 'out-1', 'frame'),
      makeEdge('depth-1', 'depth', 'out-1', 'depth'),
      makeEdge('flow-1', 'flow', 'out-1', 'flow'),
      makeEdge('mask-1', 'mask', 'out-1', 'mask'),
      makeEdge('trail-1', 'trails', 'out-1', 'trails'),
      makeEdge('pose-1', 'pose', 'out-1', 'pose'),
    ],
  };
}

export const PATCH_PRESETS: readonly PatchPreset[] = [
  {
    id: 'optical-glass',
    label: 'Optical Glass',
    description: 'Flow-warped Depth Anything V2 driving 60fps refractive glass distortion.',
    create: createOpticalGlassPreset,
  },
  {
    id: 'ghost-trails',
    label: 'Ghost Trails',
    description: 'Flow-warped foreground matte advected through ping-pong GPU feedback trails.',
    create: createGhostTrailsPreset,
  },
  {
    id: 'pose-dipole',
    label: 'Pose Dipole',
    description: '17-keypoint body pose dipoles coupled with dense optical flow and trails.',
    create: createPoseDipolePreset,
  },
  {
    id: 'yolo-cascade',
    label: 'Cascade ROI (Lab 04)',
    description: '2-stage vision DAG: YOLOv8n BoxBuffer drives a zero-copy WGSL GPU ROI crop + selective refraction.',
    create: () => ({
      version: 1,
      name: 'Cascade ROI',
      nodes: [
        makeNode('src-1', 'videoSource', 40, 185, { sourceKind: 'synth' }),
        makeNode('flow-1', 'opticalFlow', 310, 80, { advectGain: 0.85 }),
        makeNode('detect-1', 'detectModel', 310, 265, {
          modelUrl: 'https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx',
          confThreshold: 0.35,
          classFilter: -1,
          cadence: 3,
        }),
        makeNode('roi-1', 'roiCrop', 595, 185, { padding: 0.08 }),
        makeNode('out-1', 'outputStage', 855, 155, { viewMode: 'detect', intensity: 0.72 }),
      ],
      edges: [
        makeEdge('src-1', 'frame', 'flow-1', 'frame'),
        makeEdge('src-1', 'frame', 'detect-1', 'frame'),
        makeEdge('src-1', 'frame', 'roi-1', 'frame'),
        makeEdge('detect-1', 'boxes', 'roi-1', 'boxes'),
        makeEdge('src-1', 'frame', 'out-1', 'frame'),
        makeEdge('flow-1', 'flow', 'out-1', 'flow'),
        makeEdge('detect-1', 'boxes', 'out-1', 'boxes'),
        makeEdge('roi-1', 'roi', 'out-1', 'roi'),
      ],
    }),
  },
  {
    id: 'full-studio',
    label: 'Full 3-Model Studio',
    description: 'All 7 GPU & neural stages wired concurrently: flow, depth, matte, pose, and feedback.',
    create: createFullStudioPreset,
  },
  {
    id: 'layered-optics',
    label: 'Layered Optical Stack (Lab 06)',
    description: 'Branching shader stack: Refract + DoF merged with Sobel Ink via Screen Blend + Flow Energy modulation.',
    create: () => ({
      version: 1,
      name: 'Layered Optical Stack',
      nodes: [
        makeNode('src-1', 'videoSource', 20, 175, { sourceKind: 'synth' }),
        makeNode('flow-1', 'opticalFlow', 240, 28, { advectGain: 0.85 }),
        makeNode('sig-1', 'signalExtractor', 465, 22, {
          signalSource: 'flowEnergy',
          minOut: 0.35,
          maxOut: 1.45,
          smoothing: 0.22,
        }),
        makeNode('fx-refract', 'shaderEffect', 260, 175, {
          effect: 'refract',
          strength: 0.85,
          paramA: 0.5,
          paramB: 0.4,
          modTarget: 'strength',
        }),
        makeNode('fx-sobel', 'shaderEffect', 260, 350, {
          effect: 'sobel',
          strength: 1.0,
          paramA: 0.4,
          paramB: 0.25,
          modTarget: 'strength',
        }),
        makeNode('fx-dof', 'shaderEffect', 500, 175, {
          effect: 'dof',
          strength: 0.72,
          paramA: 0.62,
          paramB: 0.45,
          modTarget: 'strength',
        }),
        makeNode('comp-1', 'blendCompositor', 735, 225, {
          blendMode: 'screen',
          mix: 0.52,
          modTarget: 'mix',
        }),
        makeNode('fx-grade', 'shaderEffect', 960, 225, {
          effect: 'filmGrade',
          strength: 0.65,
          paramA: 0.55,
          paramB: 0.35,
        }),
        makeNode('out-1', 'outputStage', 1185, 215, { intensity: 0.78, contactSheet: false }),
      ],
      edges: [
        makeEdge('src-1', 'frame', 'flow-1', 'frame'),
        makeEdge('flow-1', 'flow', 'sig-1', 'flow'),
        makeEdge('src-1', 'frame', 'fx-refract', 'in'),
        makeEdge('src-1', 'synthDepth', 'fx-refract', 'depth'),
        makeEdge('flow-1', 'flow', 'fx-refract', 'flow'),
        makeEdge('sig-1', 'value', 'fx-refract', 'mod'),
        makeEdge('src-1', 'frame', 'fx-sobel', 'in'),
        makeEdge('src-1', 'synthDepth', 'fx-sobel', 'depth'),
        makeEdge('fx-refract', 'out', 'fx-dof', 'in'),
        makeEdge('src-1', 'synthDepth', 'fx-dof', 'depth'),
        makeEdge('fx-dof', 'out', 'comp-1', 'a'),
        makeEdge('fx-sobel', 'out', 'comp-1', 'b'),
        makeEdge('comp-1', 'out', 'fx-grade', 'in'),
        makeEdge('fx-grade', 'out', 'out-1', 'frame'),
      ],
    }),
  },
  {
    id: 'particle-wake',
    label: 'GPU Particle Wake (65k)',
    description: '65,536 WebGPU compute particles advected by optical flow, depth tangents, and pose dipoles.',
    create: () => ({
      version: 1,
      name: 'GPU Particle Wake',
      nodes: [
        makeNode('src-1', 'videoSource', 20, 170, { sourceKind: 'synth' }),
        makeNode('flow-1', 'opticalFlow', 250, 48, { advectGain: 0.9 }),
        makeNode('sig-1', 'signalExtractor', 485, 40, {
          signalSource: 'flowEnergy',
          minOut: 0.3,
          maxOut: 1.8,
          smoothing: 0.25,
        }),
        makeNode('part-1', 'particleSim', 485, 200, {
          turbulence: 0.65,
          flowForce: 1.35,
          decay: 0.92,
          pointSize: 1.6,
          modTarget: 'turbulence',
        }),
        makeNode('fx-ca', 'shaderEffect', 735, 200, {
          effect: 'chromatic',
          strength: 0.6,
          paramA: 0.55,
        }),
        makeNode('out-1', 'outputStage', 975, 195, { intensity: 0.8 }),
      ],
      edges: [
        makeEdge('src-1', 'frame', 'flow-1', 'frame'),
        makeEdge('flow-1', 'flow', 'sig-1', 'flow'),
        makeEdge('src-1', 'frame', 'part-1', 'frame'),
        makeEdge('flow-1', 'flow', 'part-1', 'flow'),
        makeEdge('src-1', 'synthDepth', 'part-1', 'depth'),
        makeEdge('sig-1', 'value', 'part-1', 'mod'),
        makeEdge('part-1', 'out', 'fx-ca', 'in'),
        makeEdge('flow-1', 'flow', 'fx-ca', 'flow'),
        makeEdge('fx-ca', 'out', 'out-1', 'frame'),
      ],
    }),
  },
  {
    id: 'navier-stokes-fluid',
    label: 'Eulerian Fluid / Gray-Scott',
    description: '2D incompressible Navier-Stokes solver (8 Jacobi pressure iterations) & Gray-Scott RD driven by flow.',
    create: () => ({
      version: 1,
      name: 'Eulerian Fluid',
      nodes: [
        makeNode('src-1', 'videoSource', 24, 175, { sourceKind: 'synth' }),
        makeNode('flow-1', 'opticalFlow', 260, 56, { advectGain: 0.9 }),
        makeNode('sig-1', 'signalExtractor', 495, 48, {
          signalSource: 'flowEnergy',
          minOut: 0.8,
          maxOut: 2.4,
          smoothing: 0.25,
        }),
        makeNode('fluid-1', 'fluidSim', 495, 205, {
          simMode: 'fluid',
          viscosity: 0.985,
          forceGain: 1.45,
          dyeFade: 0.96,
          modTarget: 'forceGain',
        }),
        makeNode('fx-grade', 'shaderEffect', 745, 205, {
          effect: 'filmGrade',
          strength: 0.55,
          paramA: 0.45,
          paramB: 0.25,
        }),
        makeNode('out-1', 'outputStage', 980, 195, { intensity: 0.82 }),
      ],
      edges: [
        makeEdge('src-1', 'frame', 'flow-1', 'frame'),
        makeEdge('flow-1', 'flow', 'sig-1', 'flow'),
        makeEdge('src-1', 'frame', 'fluid-1', 'frame'),
        makeEdge('flow-1', 'flow', 'fluid-1', 'flow'),
        makeEdge('sig-1', 'value', 'fluid-1', 'mod'),
        makeEdge('fluid-1', 'out', 'fx-grade', 'in'),
        makeEdge('fx-grade', 'out', 'out-1', 'frame'),
      ],
    }),
  },
  {
    id: 'fresnel-kinoform',
    label: 'Fresnel Kinoform (Lab 07)',
    description: '2-pass separable wave-optics Fresnel phase diffraction (Lesem 1969) with Field Remap + LFO sweep.',
    create: () => ({
      version: 1,
      name: 'Fresnel Kinoform',
      nodes: [
        makeNode('src-1', 'videoSource', 20, 170, { sourceKind: 'synth' }),
        makeNode('remap-1', 'fieldRemap', 255, 250, {
          lo: 0.05,
          hi: 0.95,
          gamma: 1.15,
          invert: false,
          posterize: 0,
        }),
        makeNode('sig-lfo', 'signalExtractor', 255, 46, {
          signalSource: 'lfo',
          minOut: 0.25,
          maxOut: 1.15,
          lfoHz: 0.25,
          smoothing: 0.35,
        }),
        makeNode('fresnel-1', 'fresnelOptics', 510, 165, {
          propagation: 0.65,
          phaseDepth: 1.25,
          dispersion: 0.65,
          modTarget: 'propagation',
        }),
        makeNode('comp-1', 'blendCompositor', 755, 165, {
          blendMode: 'screen',
          mix: 0.72,
        }),
        makeNode('out-1', 'outputStage', 990, 165, { intensity: 0.8 }),
      ],
      edges: [
        makeEdge('src-1', 'synthDepth', 'remap-1', 'in'),
        makeEdge('src-1', 'frame', 'fresnel-1', 'frame'),
        makeEdge('remap-1', 'out', 'fresnel-1', 'depth'),
        makeEdge('sig-lfo', 'value', 'fresnel-1', 'mod'),
        makeEdge('src-1', 'frame', 'comp-1', 'a'),
        makeEdge('fresnel-1', 'out', 'comp-1', 'b'),
        makeEdge('comp-1', 'out', 'out-1', 'frame'),
      ],
    }),
  },
  {
    id: 'custom-wgsl-lab',
    label: 'Live Custom WGSL Lab',
    description: 'Hot-compiled user WGSL compute node bound to live optical flow, depth, and LFO modulation.',
    create: () => ({
      version: 1,
      name: 'Live Custom WGSL',
      nodes: [
        makeNode('src-1', 'videoSource', 24, 175, { sourceKind: 'synth' }),
        makeNode('flow-1', 'opticalFlow', 255, 52, { advectGain: 0.85 }),
        makeNode('sig-1', 'signalExtractor', 255, 295, {
          signalSource: 'lfo',
          minOut: 0.15,
          maxOut: 0.95,
          lfoHz: 0.35,
          smoothing: 0.3,
        }),
        makeNode('wgsl-1', 'customWgsl', 520, 155, {
          u0: 0.75,
          u1: 0.55,
          u2: 0.35,
          u3: 0.45,
          modTarget: 'u3',
        }),
        makeNode('out-1', 'outputStage', 785, 155, { intensity: 0.8 }),
      ],
      edges: [
        makeEdge('src-1', 'frame', 'flow-1', 'frame'),
        makeEdge('src-1', 'frame', 'wgsl-1', 'tex0'),
        makeEdge('src-1', 'synthDepth', 'wgsl-1', 'depth'),
        makeEdge('flow-1', 'flow', 'wgsl-1', 'flow'),
        makeEdge('sig-1', 'value', 'wgsl-1', 'mod'),
        makeEdge('wgsl-1', 'out', 'out-1', 'frame'),
      ],
    }),
  },
  {
    id: 'roi-depth-mp4',
    label: '2-Stage ROI→Depth + MP4 Export',
    description: 'True 2-stage neural cascade (YOLO -> GPU ROI -> Depth) + Depth Normal Relief + WebCodecs MP4 sink.',
    create: () => ({
      version: 1,
      name: 'ROI Cascade + MP4',
      nodes: [
        makeNode('src-1', 'videoSource', 20, 175, { sourceKind: 'synth' }),
        makeNode('detect-1', 'detectModel', 245, 56, {
          modelUrl: 'https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx',
          confThreshold: 0.35,
          classFilter: -1,
          cadence: 3,
        }),
        makeNode('roi-1', 'roiCrop', 485, 115, { padding: 0.08 }),
        makeNode('depth-1', 'depthModel', 710, 115, {
          ioMode: 'worker-isolated',
          modelSize: 252,
          cadence: 4,
        }),
        makeNode('fx-norm', 'shaderEffect', 945, 175, {
          effect: 'normalMap',
          strength: 0.9,
          paramA: 0.35,
          paramB: 0.25,
        }),
        makeNode('out-1', 'outputStage', 1175, 125, { intensity: 0.78 }),
        makeNode('mp4-1', 'mp4Export', 1175, 295, { codec: 'avc1.640028', bitrateMbps: 8, fps: 60 }),
      ],
      edges: [
        makeEdge('src-1', 'frame', 'detect-1', 'frame'),
        makeEdge('src-1', 'frame', 'roi-1', 'frame'),
        makeEdge('detect-1', 'boxes', 'roi-1', 'boxes'),
        makeEdge('roi-1', 'roi', 'depth-1', 'frame'),
        makeEdge('roi-1', 'roi', 'fx-norm', 'in'),
        makeEdge('depth-1', 'depth', 'fx-norm', 'depth'),
        makeEdge('fx-norm', 'out', 'out-1', 'frame'),
        makeEdge('fx-norm', 'out', 'mp4-1', 'in'),
      ],
    }),
  },
];

export function getPresetById(id: string): PatchPreset | undefined {
  return PATCH_PRESETS.find((preset) => preset.id === id);
}
