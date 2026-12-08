import {
  DEFAULT_MODEL_SIZE,
  VALID_MODEL_SIZES,
  type DepthModelSize,
} from '../ml/depthEngine';
import {
  DEFAULT_MASK_SIZE,
  VALID_MASK_SIZES,
  type MaskModelSize,
} from '../ml/maskWorkerClient';
import { YOLOV8N_URL } from '../ml/detectWorkerClient';
import { VIEW_MODE_INDEX, type IoMode, type PipelineConfig, type ViewMode } from '../types';
import { NODE_CATALOG, type PatchEdge, type PatchGraph, type PatchNode } from './schema';

const DEFAULT_DEPTH_MODEL_URL = String(NODE_CATALOG.depthModel.defaultParams.modelUrl);

export interface CompiledPatchPlan {
  config: PipelineConfig;
  depthModelUrl: string;
  detectModelUrl: string;
  activeNodeIds: Set<string>;
  activeEdgeIds: Set<string>;
  readbackEdgeIds: Set<string>;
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
}

function asNumber(val: unknown, fallback: number): number {
  return typeof val === 'number' && Number.isFinite(val) ? val : fallback;
}

function asString(val: unknown, fallback: string): string {
  return typeof val === 'string' && val.length > 0 ? val : fallback;
}

function asViewMode(val: unknown, fallback: ViewMode): ViewMode {
  return typeof val === 'string' && Object.prototype.hasOwnProperty.call(VIEW_MODE_INDEX, val)
    ? (val as ViewMode)
    : fallback;
}

function asIoMode(val: unknown, fallback: IoMode): IoMode {
  return val === 'worker-isolated' || val === 'zero-copy' || val === 'naive-cpu' ? val : fallback;
}

function asDepthModelSize(val: unknown, fallback: DepthModelSize): DepthModelSize {
  return typeof val === 'number' && (VALID_MODEL_SIZES as readonly number[]).includes(val)
    ? (val as DepthModelSize)
    : fallback;
}

function asMaskModelSize(val: unknown, fallback: MaskModelSize): MaskModelSize {
  return typeof val === 'number' && (VALID_MASK_SIZES as readonly number[]).includes(val)
    ? (val as MaskModelSize)
    : fallback;
}

function clamp(n: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, n));
}

export function compilePatchGraph(
  graph: PatchGraph,
  peekOverride?: ViewMode | null,
): CompiledPatchPlan {
  const nodeMap = new Map<string, PatchNode>();
  for (const node of graph.nodes) {
    nodeMap.set(node.id, node);
  }

  const incomingByNode = new Map<string, PatchEdge[]>();
  for (const edge of graph.edges) {
    if (!nodeMap.has(edge.fromNode) || !nodeMap.has(edge.toNode)) continue;
    let list = incomingByNode.get(edge.toNode);
    if (!list) {
      list = [];
      incomingByNode.set(edge.toNode, list);
    }
    list.push(edge);
  }

  const outputNode = graph.nodes.find((n) => n.kind === 'outputStage') ?? null;
  const activeNodeIds = new Set<string>();
  const activeEdgeIds = new Set<string>();

  if (outputNode) {
    const stack: string[] = [outputNode.id];
    activeNodeIds.add(outputNode.id);
    while (stack.length > 0) {
      const currId = stack.pop()!;
      const incoming = incomingByNode.get(currId);
      if (!incoming) continue;
      for (const edge of incoming) {
        activeEdgeIds.add(edge.id);
        if (!activeNodeIds.has(edge.fromNode)) {
          activeNodeIds.add(edge.fromNode);
          stack.push(edge.fromNode);
        }
      }
    }
  }

  // Only active nodes reachable from OutputStage influence live pipeline execution.
  const findPreferredNode = (kind: PatchNode['kind']): PatchNode | null =>
    graph.nodes.find((n) => n.kind === kind && activeNodeIds.has(n.id)) ?? null;

  const flowNode = findPreferredNode('opticalFlow');
  const depthNode = findPreferredNode('depthModel');
  const maskNode = findPreferredNode('maskModel');
  const poseNode = findPreferredNode('poseModel');
  const detectNode = findPreferredNode('detectModel');
  const roiNode = findPreferredNode('roiCrop');
  const feedbackNode = findPreferredNode('feedbackTrail');

  const isActiveKind = (node: PatchNode | null): boolean =>
    node !== null && activeNodeIds.has(node.id);

  const hasActiveIncomingPort = (node: PatchNode | null, portId: string): boolean => {
    if (!node || !activeNodeIds.has(node.id)) return false;
    const incoming = incomingByNode.get(node.id);
    if (!incoming) return false;
    return incoming.some((e) => e.toPort === portId && activeEdgeIds.has(e.id));
  };

  const depthFromSynth = (() => {
    for (const edge of graph.edges) {
      if (!activeEdgeIds.has(edge.id)) continue;
      const src = nodeMap.get(edge.fromNode);
      if (src?.kind === 'videoSource' && edge.fromPort === 'synthDepth') {
        return true;
      }
    }
    return false;
  })();

  const useFlow = isActiveKind(flowNode);
  const useDepth = isActiveKind(depthNode) || depthFromSynth;
  const useDepthWarp = useFlow && hasActiveIncomingPort(depthNode, 'flow');
  const useMask = isActiveKind(maskNode);
  const useMaskWarp = useFlow && hasActiveIncomingPort(maskNode, 'flow');
  const usePose = isActiveKind(poseNode);
  const useDetect = isActiveKind(detectNode);
  const useRoi = isActiveKind(roiNode);
  const useFeedback = isActiveKind(feedbackNode);

  // Mark both incoming Frame -> DepthModel (getImageData readback #1) and outgoing
  // DepthModel -> consumer (getData readback #2 + writeBuffer upload) wires crimson in naive-cpu mode.
  const readbackEdgeIds = new Set<string>();
  if (depthNode && depthNode.params.ioMode === 'naive-cpu') {
    for (const edge of graph.edges) {
      if (!activeEdgeIds.has(edge.id)) continue;
      if (
        (edge.toNode === depthNode.id && edge.toPort === 'frame') ||
        edge.fromNode === depthNode.id
      ) {
        readbackEdgeIds.add(edge.id);
      }
    }
  }

  const stageViewMode = asViewMode(outputNode?.params.viewMode, 'refract');
  const viewMode: ViewMode = peekOverride ?? stageViewMode;

  const ioMode = asIoMode(depthNode?.params.ioMode, 'worker-isolated');
  const modelSize = asDepthModelSize(depthNode?.params.modelSize, DEFAULT_MODEL_SIZE);
  const maskSize = asMaskModelSize(maskNode?.params.maskSize, DEFAULT_MASK_SIZE);

  const depthCadence = Math.round(clamp(asNumber(depthNode?.params.cadence, 4), 1, 12));
  const maskCadence = Math.round(clamp(asNumber(maskNode?.params.cadence, 4), 1, 12));
  const poseCadence = Math.round(clamp(asNumber(poseNode?.params.cadence, 2), 1, 12));
  const detectCadence = Math.round(clamp(asNumber(detectNode?.params.cadence, 3), 1, 12));
  const cadence = depthNode
    ? depthCadence
    : detectNode
      ? detectCadence
      : maskNode
        ? maskCadence
        : poseNode
          ? poseCadence
          : 4;

  const intensity = clamp(
    asNumber(outputNode?.params.intensity, asNumber(feedbackNode?.params.intensity, 0.7)),
    0,
    1.5,
  );
  const advectGain = clamp(asNumber(flowNode?.params.advectGain, 0.85), 0, 1);
  const trailDecay = clamp(asNumber(feedbackNode?.params.decay, 0.93), 0.75, 0.98);
  const detectConfThreshold = clamp(asNumber(detectNode?.params.confThreshold, 0.35), 0.1, 0.9);
  const detectClassFilter = Math.round(asNumber(detectNode?.params.classFilter, -1));
  const roiPadding = clamp(asNumber(roiNode?.params.padding, 0.08), 0, 0.35);

  const config: PipelineConfig = {
    viewMode,
    ioMode,
    modelSize,
    maskSize,
    cadence,
    maskCadence,
    poseCadence,
    detectCadence,
    warpEnabled: useDepthWarp || useMaskWarp,
    intensity,
    advectGain,
    trailDecay,
    detectConfThreshold,
    detectClassFilter,
    roiPadding,
  };

  return {
    config,
    depthModelUrl: asString(depthNode?.params.modelUrl, DEFAULT_DEPTH_MODEL_URL),
    detectModelUrl: asString(detectNode?.params.modelUrl, YOLOV8N_URL),
    activeNodeIds,
    activeEdgeIds,
    readbackEdgeIds,
    useFlow,
    useDepth,
    useDepthWarp,
    useMask,
    useMaskWarp,
    usePose,
    useDetect,
    useRoi,
    useFeedback,
    depthFromSynth,
  };
}
