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
];

export function getPresetById(id: string): PatchPreset | undefined {
  return PATCH_PRESETS.find((preset) => preset.id === id);
}
