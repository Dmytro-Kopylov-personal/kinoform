import { VIEW_MODE_INDEX, type ViewMode } from '../types';

const VALID_DEPTH_SIZES = new Set([224, 252, 280, 336, 392, 518]);
const VALID_MASK_SIZES = new Set([256, 320, 384, 512]);
const VALID_IO_MODES = new Set(['worker-isolated', 'zero-copy', 'naive-cpu']);
const VALID_SOURCE_KINDS = new Set(['synth', 'webcam', 'file']);

const MAX_GRAPH_JSON_CHARS = 131_072;
const MAX_HASH_CHARS = 65_536;
const MAX_NODES = 64;
const MAX_EDGES = 256;
const MAX_ID_LEN = 64;
const MAX_NAME_LEN = 120;
const MAX_URL_LEN = 1024;

export type PortType =
  | 'Texture2D'
  | 'VectorField'
  | 'DepthField'
  | 'MaskField'
  | 'PointBuffer'
  | 'BoxBuffer'
  | 'FeedbackField';

export const PORT_COLORS: Record<PortType, string> = {
  Texture2D: '#38bdf8',
  VectorField: '#34d399',
  DepthField: '#f59e0b',
  MaskField: '#fb7185',
  PointBuffer: '#a78bfa',
  BoxBuffer: '#22d3ee',
  FeedbackField: '#e879f9',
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
    ],
    outputs: [{ id: 'trails', label: 'Trails', type: 'FeedbackField' }],
    defaultParams: {
      decay: 0.93,
      intensity: 0.75,
    },
    peekView: 'trails',
  },
  outputStage: {
    kind: 'outputStage',
    title: 'Output Stage',
    lane: 'sink',
    description: 'Final WebGPU composite shader rendering optical refraction, trails, and debug views.',
    inputs: [
      { id: 'frame', label: 'Frame', type: 'Texture2D' },
      { id: 'depth', label: 'Depth', type: 'DepthField', optional: true },
      { id: 'flow', label: 'Flow', type: 'VectorField', optional: true },
      { id: 'mask', label: 'Mask', type: 'MaskField', optional: true },
      { id: 'trails', label: 'Trails', type: 'FeedbackField', optional: true },
      { id: 'pose', label: 'Pose', type: 'PointBuffer', optional: true },
      { id: 'boxes', label: 'Boxes', type: 'BoxBuffer', optional: true },
      { id: 'roi', label: 'ROI Crop', type: 'Texture2D', optional: true },
    ],
    outputs: [],
    defaultParams: {
      viewMode: 'refract',
      intensity: 0.7,
    },
  },
};

export interface PatchNode {
  id: string;
  kind: NodeKind;
  x: number;
  y: number;
  params: Record<string, string | number | boolean>;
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
