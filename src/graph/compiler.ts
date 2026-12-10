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
import {
  VIEW_MODE_INDEX,
  type CompiledGraphSchedule,
  type CompiledPass,
  type CompiledPassInputRef,
  type CompiledSignalExtractor,
  type ContactSheetTileSpec,
  type IoMode,
  type PipelineConfig,
  type SignalSourceKind,
  type ViewMode,
} from '../types';
import { NODE_CATALOG, type NodeKind, type PatchEdge, type PatchGraph, type PatchNode } from './schema';

const DEFAULT_DEPTH_MODEL_URL = String(NODE_CATALOG.depthModel.defaultParams.modelUrl);

const COMPOSABLE_PASS_KINDS = new Set<NodeKind>([
  'shaderEffect',
  'blendCompositor',
  'fieldRemap',
  'customWgsl',
  'particleSim',
  'fluidSim',
  'fresnelOptics',
]);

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
  depthFromRoi: boolean;
  poseFromRoi: boolean;
  useMp4Export: boolean;
  schedule: CompiledGraphSchedule;
}

function asNumber(val: unknown, fallback: number): number {
  return typeof val === 'number' && Number.isFinite(val) ? val : fallback;
}

function asString(val: unknown, fallback: string): string {
  return typeof val === 'string' && val.length > 0 ? val : fallback;
}

function asBool(val: unknown, fallback: boolean): boolean {
  return typeof val === 'boolean' ? val : fallback;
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

function asSignalSource(val: unknown, fallback: SignalSourceKind): SignalSourceKind {
  if (
    val === 'flowEnergy' ||
    val === 'depthCentroid' ||
    val === 'poseJoint' ||
    val === 'boxTracker' ||
    val === 'audioFft' ||
    val === 'lfo'
  ) {
    return val;
  }
  return fallback;
}

function asAudioBand(val: unknown, fallback: 'bass' | 'mid' | 'treble'): 'bass' | 'mid' | 'treble' {
  return val === 'bass' || val === 'mid' || val === 'treble' ? val : fallback;
}

function clamp(n: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, n));
}

function isComposableKind(kind: NodeKind): kind is CompiledPass['kind'] {
  return COMPOSABLE_PASS_KINDS.has(kind);
}

/**
 * Compiles a visual PatchGraph into:
 * 1. Fast/Slow lane resource activation flags (for backwards compatibility with core KinoformPipeline).
 * 2. A topologically sorted CompiledGraphSchedule (Kahn's algorithm) with lifetime-aliased
 *    transient GPUTexture pool slots for stackable shader layers, compositors, CustomWGSL,
 *    stateful simulations, and Scalar signal modulation bindings.
 */
export function compilePatchGraph(
  graph: PatchGraph,
  peekOverride?: ViewMode | null,
): CompiledPatchPlan {
  const nodeMap = new Map<string, PatchNode>();
  for (const node of graph.nodes) {
    nodeMap.set(node.id, node);
  }

  const incomingByNode = new Map<string, PatchEdge[]>();
  const outgoingByNode = new Map<string, PatchEdge[]>();
  for (const edge of graph.edges) {
    if (!nodeMap.has(edge.fromNode) || !nodeMap.has(edge.toNode)) continue;
    let inList = incomingByNode.get(edge.toNode);
    if (!inList) {
      inList = [];
      incomingByNode.set(edge.toNode, inList);
    }
    inList.push(edge);

    let outList = outgoingByNode.get(edge.fromNode);
    if (!outList) {
      outList = [];
      outgoingByNode.set(edge.fromNode, outList);
    }
    outList.push(edge);
  }

  // Reachability walk backwards from all sink nodes (outputStage + mp4Export)
  const outputNode = graph.nodes.find((n) => n.kind === 'outputStage') ?? null;
  const mp4Node = graph.nodes.find((n) => n.kind === 'mp4Export') ?? null;
  const activeNodeIds = new Set<string>();
  const activeEdgeIds = new Set<string>();

  const seedSinks: PatchNode[] = [];
  if (outputNode) seedSinks.push(outputNode);
  if (mp4Node && (incomingByNode.get(mp4Node.id)?.some((e) => e.toPort === 'in') ?? false)) {
    seedSinks.push(mp4Node);
  }

  for (const sink of seedSinks) {
    const stack: string[] = [sink.id];
    activeNodeIds.add(sink.id);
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

  const getIncomingEdge = (nodeId: string, portId: string): PatchEdge | null => {
    const incoming = incomingByNode.get(nodeId);
    if (!incoming) return null;
    return incoming.find((e) => e.toPort === portId && activeEdgeIds.has(e.id)) ?? null;
  };

  const hasActiveIncomingPort = (node: PatchNode | null, portId: string): boolean =>
    node !== null && getIncomingEdge(node.id, portId) !== null;

  const depthFromSynth = (() => {
    // Only use analytical synthDepth when no neural depthModel is active in the graph
    if (isActiveKind(depthNode)) return false;
    for (const edge of graph.edges) {
      if (!activeEdgeIds.has(edge.id)) continue;
      const src = nodeMap.get(edge.fromNode);
      if (src?.kind === 'videoSource' && edge.fromPort === 'synthDepth') {
        return true;
      }
    }
    return false;
  })();

  // True 2-stage ROI neural cascade: Depth or Pose fed directly by roiCrop.roi
  const depthFromRoi = (() => {
    if (!depthNode) return false;
    const frameEdge = getIncomingEdge(depthNode.id, 'frame');
    if (!frameEdge) return false;
    const src = nodeMap.get(frameEdge.fromNode);
    return src?.kind === 'roiCrop' && frameEdge.fromPort === 'roi';
  })();

  const poseFromRoi = (() => {
    if (!poseNode) return false;
    const frameEdge = getIncomingEdge(poseNode.id, 'frame');
    if (!frameEdge) return false;
    const src = nodeMap.get(frameEdge.fromNode);
    return src?.kind === 'roiCrop' && frameEdge.fromPort === 'roi';
  })();

  // Identify active signal extractors
  const signalExtractors: CompiledSignalExtractor[] = [];
  for (const node of graph.nodes) {
    if (node.kind === 'signalExtractor' && activeNodeIds.has(node.id)) {
      signalExtractors.push({
        nodeId: node.id,
        source: asSignalSource(node.params.signalSource, 'flowEnergy'),
        jointIndex: Math.round(clamp(asNumber(node.params.jointIndex, 10), 0, 16)),
        audioBand: asAudioBand(node.params.audioBand, 'bass'),
        minOut: clamp(asNumber(node.params.minOut, 0.1), -2, 4),
        maxOut: clamp(asNumber(node.params.maxOut, 1.25), -2, 4),
        smoothing: clamp(asNumber(node.params.smoothing, 0.22), 0.02, 1),
        lfoHz: clamp(asNumber(node.params.lfoHz, 0.5), 0.05, 8),
      });
    }
  }

  // Kahn's algorithm topological sort across all active, non-bypassed composable shader/simulation passes
  const primaryPassInputPort = (kind: NodeKind): string | null => {
    switch (kind) {
      case 'shaderEffect':
      case 'fieldRemap':
        return 'in';
      case 'blendCompositor':
        return 'a';
      case 'customWgsl':
        return 'tex0';
      case 'particleSim':
      case 'fluidSim':
      case 'fresnelOptics':
        return 'frame';
      default:
        return null;
    }
  };

  // Helper: trace backwards through any bypassed composable nodes to the effective upstream edge
  const traceThroughBypass = (edge: PatchEdge | null): PatchEdge | null => {
    let curr = edge;
    const visited = new Set<string>();
    while (curr) {
      const src = nodeMap.get(curr.fromNode);
      if (!src || !src.bypassed || !isComposableKind(src.kind)) break;
      if (visited.has(src.id)) return null;
      visited.add(src.id);
      const primaryPort = primaryPassInputPort(src.kind);
      if (!primaryPort) return null;
      curr = getIncomingEdge(src.id, primaryPort);
    }
    return curr;
  };

  const composableNodes = graph.nodes.filter(
    (n) => activeNodeIds.has(n.id) && isComposableKind(n.kind) && !n.bypassed,
  );
  const composableIdSet = new Set(composableNodes.map((n) => n.id));
  const inDegree = new Map<string, number>();
  const adj = new Map<string, string[]>();

  for (const n of composableNodes) {
    inDegree.set(n.id, 0);
    adj.set(n.id, []);
  }

  for (const node of composableNodes) {
    const incoming = incomingByNode.get(node.id) ?? [];
    for (const rawEdge of incoming) {
      if (!activeEdgeIds.has(rawEdge.id) || rawEdge.toPort === 'mod') continue;
      const effectiveEdge = traceThroughBypass(rawEdge);
      if (effectiveEdge && composableIdSet.has(effectiveEdge.fromNode)) {
        adj.get(effectiveEdge.fromNode)!.push(node.id);
        inDegree.set(node.id, (inDegree.get(node.id) ?? 0) + 1);
      }
    }
  }

  // Deterministic tie-breaking by node horizontal X position then ID
  const readyQueue: string[] = composableNodes
    .filter((n) => (inDegree.get(n.id) ?? 0) === 0)
    .sort((a, b) => a.x - b.x || a.id.localeCompare(b.id))
    .map((n) => n.id);

  const topoOrder: PatchNode[] = [];
  while (readyQueue.length > 0) {
    const id = readyQueue.shift()!;
    const node = nodeMap.get(id);
    if (!node) continue;
    topoOrder.push(node);
    const nexts = adj.get(id) ?? [];
    for (const nextId of nexts) {
      const deg = (inDegree.get(nextId) ?? 1) - 1;
      inDegree.set(nextId, deg);
      if (deg === 0) {
        readyQueue.push(nextId);
        readyQueue.sort((a, b) => {
          const na = nodeMap.get(a);
          const nb = nodeMap.get(b);
          return (na?.x ?? 0) - (nb?.x ?? 0) || a.localeCompare(b);
        });
      }
    }
  }

  const contactSheetEnabled = asBool(outputNode?.params.contactSheet, false);

  // Map each composable pass to its stepIndex & compute last-consumer step for slot aliasing.
  // When Contact Sheet is active, we disable slot aliasing so every intermediate pass retains
  // its own texture slot for simultaneous tiled inspection!
  const stepByNodeId = new Map<string, number>();
  topoOrder.forEach((n, idx) => stepByNodeId.set(n.id, idx));

  const lastConsumerStep = new Map<string, number>();
  for (let i = 0; i < topoOrder.length; i++) {
    lastConsumerStep.set(topoOrder[i].id, i);
  }
  const finalSinkStep = topoOrder.length;
  for (const node of graph.nodes) {
    if (!activeNodeIds.has(node.id)) continue;
    if (isComposableKind(node.kind) && node.bypassed) continue;
    const consumerStep = stepByNodeId.has(node.id) ? stepByNodeId.get(node.id)! : finalSinkStep;
    const incoming = incomingByNode.get(node.id) ?? [];
    for (const rawEdge of incoming) {
      if (!activeEdgeIds.has(rawEdge.id) || rawEdge.toPort === 'mod') continue;
      const eff = traceThroughBypass(rawEdge);
      if (!eff || !stepByNodeId.has(eff.fromNode)) continue;
      const prev = lastConsumerStep.get(eff.fromNode) ?? 0;
      if (consumerStep > prev) {
        lastConsumerStep.set(eff.fromNode, consumerStep);
      }
    }
  }

  // Linear-scan interval slot allocator (separate transient pools for Texture2D vs DepthField)
  const texSlotFreeAt: number[] = [];
  const fieldSlotFreeAt: number[] = [];
  const assignedPoolSlot = new Map<string, number>();

  const allocateSlot = (
    freeAtArr: number[],
    startStep: number,
    endStep: number,
    allowAlias: boolean,
  ): number => {
    if (allowAlias) {
      for (let s = 0; s < freeAtArr.length; s++) {
        if (freeAtArr[s] < startStep) {
          freeAtArr[s] = endStep;
          return s;
        }
      }
    }
    const nextSlot = freeAtArr.length;
    freeAtArr.push(endStep);
    return nextSlot;
  };

  for (let i = 0; i < topoOrder.length; i++) {
    const node = topoOrder[i];
    const isFieldPass = node.kind === 'fieldRemap';
    const endStep = lastConsumerStep.get(node.id) ?? i;
    const slot = allocateSlot(
      isFieldPass ? fieldSlotFreeAt : texSlotFreeAt,
      i,
      endStep,
      !contactSheetEnabled,
    );
    assignedPoolSlot.set(node.id, slot);
  }

  const resolveInputRef = (rawEdge: PatchEdge | null): CompiledPassInputRef | null => {
    const edge = traceThroughBypass(rawEdge);
    if (!edge) return null;
    const src = nodeMap.get(edge.fromNode);
    if (!src) return null;

    if (assignedPoolSlot.has(src.id)) {
      return {
        sourceKind: 'pool',
        nodeId: src.id,
        portId: edge.fromPort,
        poolSlot: assignedPoolSlot.get(src.id)!,
      };
    }

    switch (src.kind) {
      case 'videoSource':
        return {
          sourceKind: edge.fromPort === 'synthDepth' ? 'depth' : 'frame',
          nodeId: src.id,
          portId: edge.fromPort,
          poolSlot: -1,
        };
      case 'roiCrop':
        return { sourceKind: 'roi', nodeId: src.id, portId: edge.fromPort, poolSlot: -1 };
      case 'opticalFlow':
        return { sourceKind: 'flow', nodeId: src.id, portId: edge.fromPort, poolSlot: -1 };
      case 'depthModel':
        return { sourceKind: 'depth', nodeId: src.id, portId: edge.fromPort, poolSlot: -1 };
      case 'maskModel':
        return { sourceKind: 'mask', nodeId: src.id, portId: edge.fromPort, poolSlot: -1 };
      case 'feedbackTrail':
        return { sourceKind: 'trails', nodeId: src.id, portId: edge.fromPort, poolSlot: -1 };
      case 'poseModel':
        return { sourceKind: 'pose', nodeId: src.id, portId: edge.fromPort, poolSlot: -1 };
      case 'detectModel':
        return { sourceKind: 'boxes', nodeId: src.id, portId: edge.fromPort, poolSlot: -1 };
      default:
        return null;
    }
  };

  const makePassLabel = (node: PatchNode): string => {
    if (node.kind === 'shaderEffect') {
      return `FX:${asString(node.params.effect, 'refract')}`;
    }
    if (node.kind === 'blendCompositor') {
      return `COMP:${asString(node.params.blendMode, 'screen')}`;
    }
    if (node.kind === 'fluidSim') {
      return asString(node.params.simMode, 'fluid') === 'reactionDiffusion' ? 'GRAY-SCOTT' : 'FLUID';
    }
    return NODE_CATALOG[node.kind].title.toUpperCase();
  };

  const passes: CompiledPass[] = topoOrder.map((node, stepIndex) => {
    const inputs: Record<string, CompiledPassInputRef> = {};
    const incoming = incomingByNode.get(node.id) ?? [];
    let modSourceNodeId: string | null = null;

    for (const edge of incoming) {
      if (!activeEdgeIds.has(edge.id)) continue;
      if (edge.toPort === 'mod') {
        modSourceNodeId = edge.fromNode;
        continue;
      }
      const ref = resolveInputRef(edge);
      if (ref) {
        inputs[edge.toPort] = ref;
      }
    }

    return {
      stepIndex,
      nodeId: node.id,
      kind: node.kind as CompiledPass['kind'],
      label: makePassLabel(node),
      outputKind: node.kind === 'fieldRemap' ? 'DepthField' : 'Texture2D',
      outputPoolSlot: assignedPoolSlot.get(node.id) ?? 0,
      inputs,
      params: { ...node.params },
      modSourceNodeId,
      modTarget: asString(node.params.modTarget, ''),
    };
  });

  const outputFrameEdge = outputNode ? getIncomingEdge(outputNode.id, 'frame') : null;
  const finalOutputRef = resolveInputRef(outputFrameEdge);
  const hasComposableChain =
    !peekOverride &&
    finalOutputRef !== null &&
    (finalOutputRef.sourceKind === 'pool' || finalOutputRef.sourceKind === 'roi');

  // Attach resolved DepthField ref (including fieldRemap outputs) to active signalExtractors
  for (const ex of signalExtractors) {
    ex.depthRef = resolveInputRef(getIncomingEdge(ex.nodeId, 'depth'));
  }

  const outputModEdge = outputNode ? getIncomingEdge(outputNode.id, 'mod') : null;
  const feedbackModEdge = feedbackNode ? getIncomingEdge(feedbackNode.id, 'mod') : null;

  const useFlow = isActiveKind(flowNode) || signalExtractors.some((s) => s.source === 'flowEnergy');
  const useDepth =
    isActiveKind(depthNode) ||
    depthFromSynth ||
    signalExtractors.some((s) => s.source === 'depthCentroid');
  const useDepthWarp = isActiveKind(depthNode) && hasActiveIncomingPort(depthNode, 'flow');
  const useMask = isActiveKind(maskNode);
  const useMaskWarp = isActiveKind(maskNode) && hasActiveIncomingPort(maskNode, 'flow');
  const usePose = isActiveKind(poseNode);
  const useDetect = isActiveKind(detectNode);
  const useRoi = isActiveKind(roiNode);
  const useFeedback = isActiveKind(feedbackNode);
  const useMp4Export = isActiveKind(mp4Node) && hasActiveIncomingPort(mp4Node, 'in');

  // Build live Contact Sheet tiles (up to 6 tiles), always reserving the final tile for finalOutputRef
  // when a composable chain is active so the final composite pass is never truncated.
  const contactSheetTiles: ContactSheetTileSpec[] = [
    { label: '01 SOURCE', sourceKind: 'frame', poolSlot: -1 },
  ];
  const maxPreFinalTiles = hasComposableChain ? 5 : 6;
  const pushTile = (tile: ContactSheetTileSpec) => {
    if (contactSheetTiles.length < maxPreFinalTiles) {
      contactSheetTiles.push(tile);
    }
  };
  if (useFlow) pushTile({ label: '02 FLOW', sourceKind: 'flow', poolSlot: -1 });
  if (useDepth) pushTile({ label: '03 DEPTH', sourceKind: 'depth', poolSlot: -1 });
  if (useMask) pushTile({ label: '04 MASK', sourceKind: 'mask', poolSlot: -1 });
  if (useRoi && finalOutputRef?.sourceKind !== 'roi') {
    pushTile({ label: 'ROI 320px', sourceKind: 'roi', poolSlot: -1 });
  }
  for (const pass of passes) {
    const isFinal =
      hasComposableChain &&
      finalOutputRef?.sourceKind === 'pool' &&
      finalOutputRef.poolSlot === pass.outputPoolSlot &&
      finalOutputRef.nodeId === pass.nodeId;
    if (pass.outputKind === 'Texture2D' && !isFinal) {
      pushTile({
        label: pass.label,
        sourceKind: 'pool',
        poolSlot: pass.outputPoolSlot,
      });
    }
  }
  if (hasComposableChain && finalOutputRef) {
    const finalPass = passes.find((p) => p.nodeId === finalOutputRef.nodeId);
    contactSheetTiles.push({
      label: finalPass ? `FINAL ${finalPass.label}` : 'FINAL OUT',
      sourceKind: finalOutputRef.sourceKind === 'roi' ? 'roi' : 'pool',
      poolSlot: finalOutputRef.poolSlot,
    });
  }

  const ioMode = asIoMode(depthNode?.params.ioMode, 'worker-isolated');
  const readbackEdgeIds = new Set<string>();
  if (depthNode && ioMode === 'naive-cpu') {
    for (const edge of graph.edges) {
      if (!activeEdgeIds.has(edge.id)) continue;
      if (
        (edge.toNode === depthNode.id && edge.toPort === 'frame') ||
        (edge.fromNode === depthNode.id && edge.fromPort === 'depth')
      ) {
        readbackEdgeIds.add(edge.id);
      }
    }
  }

  const baseViewMode = asViewMode(outputNode?.params.viewMode, 'refract');
  const viewMode = peekOverride ?? baseViewMode;

  const config: PipelineConfig = {
    viewMode,
    ioMode,
    modelSize: asDepthModelSize(depthNode?.params.modelSize, DEFAULT_MODEL_SIZE),
    maskSize: asMaskModelSize(maskNode?.params.maskSize, DEFAULT_MASK_SIZE),
    cadence: Math.round(clamp(asNumber(depthNode?.params.cadence, 4), 1, 60)),
    maskCadence: Math.round(clamp(asNumber(maskNode?.params.cadence, 4), 1, 60)),
    poseCadence: Math.round(clamp(asNumber(poseNode?.params.cadence, 2), 1, 60)),
    detectCadence: Math.round(clamp(asNumber(detectNode?.params.cadence, 3), 1, 60)),
    warpEnabled: useDepthWarp || useMaskWarp,
    intensity: clamp(asNumber(outputNode?.params.intensity, 0.7), 0, 2),
    feedbackIntensity: clamp(asNumber(feedbackNode?.params.intensity, 0.75), 0, 2),
    advectGain: clamp(asNumber(flowNode?.params.advectGain, 0.85), 0, 1),
    trailDecay: clamp(asNumber(feedbackNode?.params.decay, 0.93), 0.5, 0.99),
    detectConfThreshold: clamp(asNumber(detectNode?.params.confThreshold, 0.35), 0.05, 0.99),
    detectClassFilter: Math.round(clamp(asNumber(detectNode?.params.classFilter, -1), -1, 79)),
    roiPadding: clamp(asNumber(roiNode?.params.padding, 0.08), 0, 0.4),
    contactSheet: !peekOverride && contactSheetEnabled,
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
    depthFromRoi,
    poseFromRoi,
    useMp4Export,
    schedule: {
      passes,
      signalExtractors,
      poolSlotCount: texSlotFreeAt.length,
      fieldPoolSlotCount: fieldSlotFreeAt.length,
      finalOutputRef,
      hasComposableChain,
      outputModSourceNodeId: outputModEdge?.fromNode ?? null,
      outputModTarget: asString(outputNode?.params.modTarget, 'intensity'),
      feedbackModSourceNodeId: feedbackModEdge?.fromNode ?? null,
      feedbackModTarget: asString(feedbackNode?.params.modTarget, 'decay'),
      contactSheetTiles,
    },
  };
}
