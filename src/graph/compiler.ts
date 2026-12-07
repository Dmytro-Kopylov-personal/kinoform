import type { DepthModelSize } from '../ml/depthEngine';
import type { MaskModelSize } from '../ml/maskWorkerClient';
import {
  VIEW_MODE_INDEX,
  type IoMode,
  type PipelineConfig,
  type ViewMode,
} from '../types';
import {
  NODE_CATALOG,
  type NodeKind,
  type PatchEdge,
  type PatchGraph,
  type PatchNode,
} from './schema';

export interface CompiledPatchPlan {
  config: PipelineConfig;
  depthModelUrl: string;
  activeNodeIds: Set<string>;
  activeEdgeIds: Set<string>;
  readbackEdgeIds: Set<string>; // edges leaving a node configured with ioMode === 'naive-cpu'
  useFlow: boolean;
  useDepth: boolean;
  useDepthWarp: boolean;
  useMask: boolean;
  useMaskWarp: boolean;
  usePose: boolean;
  useFeedback: boolean;
  depthFromSynth: boolean; // true if outputStage.depth is wired directly to videoSource.synthDepth
}

const VALID_DEPTH_SIZES: readonly DepthModelSize[] = [224, 252, 280, 336, 392, 518];
const VALID_MASK_SIZES: readonly MaskModelSize[] = [256, 320, 384, 512];
const VALID_IO_MODES: readonly IoMode[] = ['worker-isolated', 'zero-copy', 'naive-cpu'];

const DEFAULT_DEPTH_URL = String(NODE_CATALOG.depthModel.defaultParams.modelUrl);

function readViewMode(value: unknown, fallback: ViewMode): ViewMode {
  if (typeof value === 'string' && Object.prototype.hasOwnProperty.call(VIEW_MODE_INDEX, value)) {
    return value as ViewMode;
  }
  return fallback;
}

function readIoMode(value: unknown, fallback: IoMode): IoMode {
  if (typeof value === 'string' && (VALID_IO_MODES as readonly string[]).includes(value)) {
    return value as IoMode;
  }
  return fallback;
}

function readDepthModelSize(value: unknown, fallback: DepthModelSize): DepthModelSize {
  if (typeof value === 'number' && (VALID_DEPTH_SIZES as readonly number[]).includes(value)) {
    return value as DepthModelSize;
  }
  return fallback;
}

function readMaskModelSize(value: unknown, fallback: MaskModelSize): MaskModelSize {
  if (typeof value === 'number' && (VALID_MASK_SIZES as readonly number[]).includes(value)) {
    return value as MaskModelSize;
  }
  return fallback;
}

function readFiniteNumber(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function readPositiveInt(value: unknown, fallback: number): number {
  if (typeof value === 'number' && Number.isFinite(value)) {
    return Math.max(1, Math.round(value));
  }
  return fallback;
}

function pickNode(
  graph: PatchGraph,
  activeNodeIds: ReadonlySet<string>,
  kind: NodeKind,
): PatchNode | undefined {
  return (
    graph.nodes.find((n) => n.kind === kind && activeNodeIds.has(n.id)) ??
    graph.nodes.find((n) => n.kind === kind)
  );
}

export function compilePatchGraph(
  graph: PatchGraph,
  peekOverride?: ViewMode | null,
): CompiledPatchPlan {
  const nodeById = new Map<string, PatchNode>();
  for (const node of graph.nodes) {
    nodeById.set(node.id, node);
  }

  const incomingByNode = new Map<string, PatchEdge[]>();
  for (const edge of graph.edges) {
    const list = incomingByNode.get(edge.toNode);
    if (list) {
      list.push(edge);
    } else {
      incomingByNode.set(edge.toNode, [edge]);
    }
  }

  const outputNode = graph.nodes.find((n) => n.kind === 'outputStage');
  const activeNodeIds = new Set<string>();
  const activeEdgeIds = new Set<string>();

  // Walk backwards from outputStage along edges to collect active subgraph.
  if (outputNode) {
    const queue: string[] = [outputNode.id];
    activeNodeIds.add(outputNode.id);

    while (queue.length > 0) {
      const currentId = queue.shift()!;
      const incoming = incomingByNode.get(currentId);
      if (!incoming) {
        continue;
      }
      for (const edge of incoming) {
        if (!nodeById.has(edge.fromNode)) {
          continue;
        }
        activeEdgeIds.add(edge.id);
        if (!activeNodeIds.has(edge.fromNode)) {
          activeNodeIds.add(edge.fromNode);
          queue.push(edge.fromNode);
        }
      }
    }
  }

  // Flag edges leaving any depthModel configured for naive CPU readback.
  const readbackEdgeIds = new Set<string>();
  for (const edge of graph.edges) {
    if (!activeEdgeIds.has(edge.id)) {
      continue;
    }
    const srcNode = nodeById.get(edge.fromNode);
    if (srcNode && srcNode.kind === 'depthModel' && srcNode.params.ioMode === 'naive-cpu') {
      readbackEdgeIds.add(edge.id);
    }
  }

  const findActiveInputEdge = (nodeId: string, portId: string): PatchEdge | undefined => {
    const incoming = incomingByNode.get(nodeId);
    if (!incoming) {
      return undefined;
    }
    return incoming.find((edge) => activeEdgeIds.has(edge.id) && edge.toPort === portId);
  };

  const hasFrameInput = (node: PatchNode): boolean => {
    const frameEdge = findActiveInputEdge(node.id, 'frame');
    if (!frameEdge) {
      return false;
    }
    return nodeById.get(frameEdge.fromNode)?.kind === 'videoSource';
  };

  const activeFlowNodes = graph.nodes.filter(
    (n) => n.kind === 'opticalFlow' && activeNodeIds.has(n.id) && hasFrameInput(n),
  );
  const activeFlowIds = new Set(activeFlowNodes.map((n) => n.id));

  const activeDepthNodes = graph.nodes.filter(
    (n) => n.kind === 'depthModel' && activeNodeIds.has(n.id) && hasFrameInput(n),
  );
  const activeMaskNodes = graph.nodes.filter(
    (n) => n.kind === 'maskModel' && activeNodeIds.has(n.id) && hasFrameInput(n),
  );
  const activePoseNodes = graph.nodes.filter(
    (n) => n.kind === 'poseModel' && activeNodeIds.has(n.id) && hasFrameInput(n),
  );
  const activeFeedbackNodes = graph.nodes.filter(
    (n) => n.kind === 'feedbackTrail' && activeNodeIds.has(n.id) && hasFrameInput(n),
  );

  const hasFlowWarp = (node: PatchNode): boolean => {
    const flowEdge = findActiveInputEdge(node.id, 'flow');
    return flowEdge !== undefined && activeFlowIds.has(flowEdge.fromNode);
  };

  const useFlow = activeFlowNodes.length > 0;
  const useDepth = activeDepthNodes.length > 0;
  const useDepthWarp = useDepth && useFlow && activeDepthNodes.some(hasFlowWarp);
  const useMask = activeMaskNodes.length > 0;
  const useMaskWarp = useMask && useFlow && activeMaskNodes.some(hasFlowWarp);
  const usePose = activePoseNodes.length > 0;
  const useFeedback = activeFeedbackNodes.length > 0;

  let depthFromSynth = false;
  if (outputNode) {
    const depthEdge = findActiveInputEdge(outputNode.id, 'depth');
    if (depthEdge && depthEdge.fromPort === 'synthDepth') {
      const srcNode = nodeById.get(depthEdge.fromNode);
      depthFromSynth = srcNode?.kind === 'videoSource';
    }
  }

  const flowNode = pickNode(graph, activeNodeIds, 'opticalFlow');
  const depthNode = pickNode(graph, activeNodeIds, 'depthModel');
  const maskNode = pickNode(graph, activeNodeIds, 'maskModel');
  const poseNode = pickNode(graph, activeNodeIds, 'poseModel');
  const feedbackNode = pickNode(graph, activeNodeIds, 'feedbackTrail');

  const viewMode: ViewMode =
    peekOverride ?? readViewMode(outputNode?.params.viewMode, 'refract');
  const ioMode = readIoMode(depthNode?.params.ioMode, 'worker-isolated');
  const modelSize = readDepthModelSize(depthNode?.params.modelSize, 252);
  const maskSize = readMaskModelSize(maskNode?.params.maskSize, 256);

  const cadenceSource =
    activeDepthNodes[0] ??
    activeMaskNodes[0] ??
    activePoseNodes[0] ??
    depthNode ??
    maskNode ??
    poseNode;
  const cadence = readPositiveInt(cadenceSource?.params.cadence, 4);

  const intensity = readFiniteNumber(
    outputNode?.params.intensity,
    readFiniteNumber(feedbackNode?.params.intensity, 0.7),
  );
  const advectGain = readFiniteNumber(flowNode?.params.advectGain, 0.85);
  const trailDecay = readFiniteNumber(feedbackNode?.params.decay, 0.93);

  const rawModelUrl = depthNode?.params.modelUrl;
  const depthModelUrl =
    typeof rawModelUrl === 'string' && rawModelUrl.trim().length > 0
      ? rawModelUrl.trim()
      : DEFAULT_DEPTH_URL;

  const config: PipelineConfig = {
    viewMode,
    ioMode,
    modelSize,
    maskSize,
    cadence,
    warpEnabled: useDepthWarp || useMaskWarp,
    intensity,
    advectGain,
    trailDecay,
  };

  return {
    config,
    depthModelUrl,
    activeNodeIds,
    activeEdgeIds,
    readbackEdgeIds,
    useFlow,
    useDepth,
    useDepthWarp,
    useMask,
    useMaskWarp,
    usePose,
    useFeedback,
    depthFromSynth,
  };
}
