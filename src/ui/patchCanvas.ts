import {
  NODE_CATALOG,
  PORT_COLORS,
  canConnect,
  type NodeKind,
  type NodeSpec,
  type PatchEdge,
  type PatchGraph,
  type PatchNode,
  type PortDef,
  type PortType,
} from '../graph/schema';
import type { CompiledPatchPlan } from '../graph/compiler';

export interface NodeRuntimeBadge {
  text: string;
  state: 'idle' | 'live' | 'fast' | 'warn';
}

export interface PatchCanvasCallbacks {
  onSelectNode: (nodeId: string | null) => void;
  onSelectEdge: (edgeId: string | null) => void;
  onMoveNode: (nodeId: string, x: number, y: number) => void;
  onConnect: (fromNode: string, fromPort: string, toNode: string, toPort: string) => void;
  onDisconnect: (edgeId: string) => void;
  onAddNode: (kind: NodeKind, x: number, y: number) => void;
  onRemoveNode: (nodeId: string) => void;
  onPeekNode: (nodeId: string | null) => void;
}

interface Point {
  x: number;
  y: number;
}

interface EdgeVisual {
  edge: PatchEdge;
  group: SVGGElement;
  hitPath: SVGPathElement;
  visiblePath: SVGPathElement;
  readbackBadge: SVGGElement | null;
}

interface InputPortRef {
  el: HTMLButtonElement;
  nodeId: string;
  portId: string;
}

interface PanSession {
  pointerId: number;
  startClientX: number;
  startClientY: number;
  startPanX: number;
  startPanY: number;
  moved: boolean;
}

interface NodeDragSession {
  pointerId: number;
  nodeId: string;
  nodeEl: HTMLElement;
  startClientX: number;
  startClientY: number;
  origX: number;
  origY: number;
  lastX: number;
  lastY: number;
  moved: boolean;
  connectedEdges: EdgeVisual[];
}

interface WireSession {
  pointerId: number | null;
  fromNode: string;
  fromPort: string;
  startX: number;
  startY: number;
  startClientX: number;
  startClientY: number;
  isDragging: boolean;
  clickMode: boolean;
  hoveredTarget: HTMLButtonElement | null;
}

const SVG_NS = 'http://www.w3.org/2000/svg';
const MIN_SCALE = 0.55;
const MAX_SCALE = 1.5;
const DEFAULT_NODE_W = 206;
const DEFAULT_NODE_H = 132;

const LANE_COLORS: Record<NodeSpec['lane'], string> = {
  source: '#1f5673',
  fast: '#246850',
  slow: '#96601a',
  sink: '#171614',
};

const PALETTE_ITEMS: ReadonlyArray<{ kind: NodeKind; label: string; lane: NodeSpec['lane'] }> = [
  { kind: 'opticalFlow', label: '+ Flow', lane: 'fast' },
  { kind: 'depthModel', label: '+ Depth', lane: 'slow' },
  { kind: 'detectModel', label: '+ YOLO', lane: 'slow' },
  { kind: 'roiCrop', label: '+ ROI', lane: 'fast' },
  { kind: 'maskModel', label: '+ Mask', lane: 'slow' },
  { kind: 'poseModel', label: '+ Pose', lane: 'slow' },
  { kind: 'feedbackTrail', label: '+ Trails', lane: 'fast' },
  { kind: 'shaderEffect', label: '+ FX Layer', lane: 'fast' },
  { kind: 'blendCompositor', label: '+ Blend', lane: 'fast' },
  { kind: 'fieldRemap', label: '+ Remap', lane: 'fast' },
  { kind: 'customWgsl', label: '+ WGSL', lane: 'fast' },
  { kind: 'particleSim', label: '+ Particles', lane: 'fast' },
  { kind: 'fluidSim', label: '+ Fluid', lane: 'fast' },
  { kind: 'fresnelOptics', label: '+ Fresnel', lane: 'fast' },
  { kind: 'signalExtractor', label: '+ Signal', lane: 'fast' },
  { kind: 'mp4Export', label: '+ MP4', lane: 'sink' },
];

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function portKey(nodeId: string, dir: 'in' | 'out', portId: string): string {
  return `${nodeId}:${dir}:${portId}`;
}

function computeWirePath(x1: number, y1: number, x2: number, y2: number): { d: string; midX: number; midY: number } {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const ctrl =
    dx >= 0
      ? Math.max(48, Math.min(180, dx * 0.5))
      : Math.max(72, Math.min(200, Math.abs(dx) * 0.45 + Math.min(80, Math.abs(dy) * 0.25)));

  const cx1 = x1 + ctrl;
  const cy1 = y1;
  const cx2 = x2 - ctrl;
  const cy2 = y2;

  const midX = 0.125 * x1 + 0.375 * cx1 + 0.375 * cx2 + 0.125 * x2;
  const midY = 0.125 * y1 + 0.375 * cy1 + 0.375 * cy2 + 0.125 * y2;
  const d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${cx1.toFixed(1)} ${cy1.toFixed(1)}, ${cx2.toFixed(1)} ${cy2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;
  return { d, midX, midY };
}

function createEyeSvg(): SVGSVGElement {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', '0 0 16 16');
  svg.setAttribute('width', '13');
  svg.setAttribute('height', '13');
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', '1.5');
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-linejoin', 'round');
  svg.setAttribute('aria-hidden', 'true');

  const outline = document.createElementNS(SVG_NS, 'path');
  outline.setAttribute('d', 'M1.5 8s2.4-4.2 6.5-4.2S14.5 8 14.5 8s-2.4 4.2-6.5 4.2S1.5 8 1.5 8Z');
  const pupil = document.createElementNS(SVG_NS, 'circle');
  pupil.setAttribute('cx', '8');
  pupil.setAttribute('cy', '8');
  pupil.setAttribute('r', '2');

  svg.append(outline, pupil);
  return svg;
}

export class PatchCanvas {
  private readonly callbacks: PatchCanvasCallbacks;
  private readonly viewportEl: HTMLDivElement;
  private readonly worldEl: HTMLDivElement;
  private readonly wiresSvg: SVGSVGElement;
  private readonly wiresGroup: SVGGElement;
  private readonly previewPath: SVGPathElement;
  private readonly nodesLayer: HTMLDivElement;
  private readonly paletteEl: HTMLDivElement;

  private graph: PatchGraph | null = null;
  private selectedNodeId: string | null = null;
  private selectedEdgeId: string | null = null;
  private peekNodeId: string | null = null;
  private visible = true;

  private panX = 48;
  private panY = 56;
  private scale = 1;
  private addCounter = 0;

  private readonly nodeEls = new Map<string, HTMLElement>();
  private readonly nodePositions = new Map<string, Point>();
  private readonly badgeEls = new Map<string, HTMLElement>();
  private readonly lastBadges = new Map<string, NodeRuntimeBadge>();
  private readonly portDotEls = new Map<string, HTMLButtonElement>();
  private readonly portOffsets = new Map<string, Point>();
  private readonly edgeVisuals = new Map<string, EdgeVisual>();
  private inputPortRefs: InputPortRef[] = [];

  private panSession: PanSession | null = null;
  private dragSession: NodeDragSession | null = null;
  private wireSession: WireSession | null = null;
  private measureRafId: number | null = null;

  constructor(container: HTMLElement, callbacks: PatchCanvasCallbacks) {
    this.callbacks = callbacks;

    this.viewportEl = document.createElement('div');
    this.viewportEl.className = 'patch-viewport';

    this.worldEl = document.createElement('div');
    this.worldEl.className = 'patch-world';
    this.worldEl.style.transformOrigin = '0 0';

    this.wiresSvg = document.createElementNS(SVG_NS, 'svg');
    this.wiresSvg.setAttribute('class', 'patch-wires');
    this.wiresSvg.setAttribute('overflow', 'visible');
    this.wiresSvg.setAttribute('aria-label', 'Patch connections');
    this.wiresSvg.style.pointerEvents = 'none';

    this.wiresGroup = document.createElementNS(SVG_NS, 'g');
    this.wiresGroup.setAttribute('class', 'patch-wires-group');

    this.previewPath = document.createElementNS(SVG_NS, 'path');
    this.previewPath.setAttribute('class', 'patch-wire wire-preview');
    this.previewPath.setAttribute('fill', 'none');
    this.previewPath.setAttribute('stroke-dasharray', '6 5');
    this.previewPath.style.display = 'none';

    this.wiresSvg.append(this.wiresGroup, this.previewPath);

    this.nodesLayer = document.createElement('div');
    this.nodesLayer.className = 'patch-nodes';

    this.worldEl.append(this.wiresSvg, this.nodesLayer);

    this.paletteEl = this.buildPalette();
    this.viewportEl.append(this.worldEl, this.paletteEl);

    container.replaceChildren(this.viewportEl);
    this.applyWorldTransform();

    this.viewportEl.addEventListener('pointerdown', this.handleViewportPointerDown);
    this.viewportEl.addEventListener('wheel', this.handleWheel, { passive: false });
    this.viewportEl.addEventListener('click', this.handleViewportClick);
    this.viewportEl.addEventListener('dblclick', this.handleViewportDblClick);
    window.addEventListener('pointermove', this.handleWindowPointerMove);
    window.addEventListener('pointerup', this.handleWindowPointerUp);
    window.addEventListener('pointercancel', this.handleWindowPointerCancel);
    window.addEventListener('blur', this.handleWindowBlur);
    window.addEventListener('keydown', this.handleKeyDown);
  }

  render(
    graph: PatchGraph,
    plan: CompiledPatchPlan,
    selectedNodeId: string | null,
    peekNodeId: string | null,
    selectedEdgeId: string | null = null,
  ): void {
    this.cancelInteractions();

    const prevGraphName = this.graph?.name ?? null;
    this.graph = graph;
    this.selectedNodeId = selectedNodeId;
    this.selectedEdgeId = selectedEdgeId;
    this.peekNodeId = peekNodeId;

    const activeIds = new Set(graph.nodes.map((n) => n.id));
    if (prevGraphName !== null && prevGraphName !== graph.name) {
      this.lastBadges.clear();
    } else {
      for (const id of this.lastBadges.keys()) {
        if (!activeIds.has(id)) this.lastBadges.delete(id);
      }
    }

    this.nodeEls.clear();
    this.nodePositions.clear();
    this.badgeEls.clear();
    this.portDotEls.clear();
    this.portOffsets.clear();
    this.edgeVisuals.clear();
    this.inputPortRefs = [];

    const nodesFrag = document.createDocumentFragment();
    for (const node of graph.nodes) {
      this.nodePositions.set(node.id, { x: node.x, y: node.y });
      const nodeEl = this.createNodeElement(node, plan);
      this.nodeEls.set(node.id, nodeEl);
      nodesFrag.appendChild(nodeEl);
    }
    this.nodesLayer.replaceChildren(nodesFrag);

    this.measurePortOffsets();

    const wiresFrag = document.createDocumentFragment();
    for (const edge of graph.edges) {
      const visual = this.createEdgeVisual(edge, graph, plan);
      if (!visual) continue;
      this.edgeVisuals.set(edge.id, visual);
      wiresFrag.appendChild(visual.group);
    }
    this.wiresGroup.replaceChildren(wiresFrag);

    this.schedulePostLayoutWireSync();
  }

  updateBadges(badges: Record<string, NodeRuntimeBadge>): void {
    for (const nodeId in badges) {
      const next = badges[nodeId];
      if (!next) continue;
      const prev = this.lastBadges.get(nodeId);
      if (prev && prev.text === next.text && prev.state === next.state) {
        continue;
      }
      this.lastBadges.set(nodeId, { text: next.text, state: next.state });

      const el = this.badgeEls.get(nodeId);
      if (!el) continue;
      if (!prev || prev.text !== next.text) {
        el.textContent = next.text;
      }
      if (!prev || prev.state !== next.state) {
        el.className = `node-badge badge-${next.state}`;
        el.dataset.state = next.state;
      }
    }
  }

  fitView(graph: PatchGraph): void {
    if (graph.nodes.length === 0) {
      this.panX = 48;
      this.panY = 56;
      this.scale = 1;
      this.applyWorldTransform();
      return;
    }

    const vpW = this.viewportEl.clientWidth;
    const vpH = this.viewportEl.clientHeight;
    if (vpW <= 0 || vpH <= 0) return;

    let minX = Number.POSITIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;

    for (const node of graph.nodes) {
      const pos = this.nodePositions.get(node.id) ?? { x: node.x, y: node.y };
      const el = this.nodeEls.get(node.id);
      const w = el && el.offsetWidth > 0 ? el.offsetWidth : DEFAULT_NODE_W;
      const h = el && el.offsetHeight > 0 ? el.offsetHeight : DEFAULT_NODE_H;

      if (pos.x < minX) minX = pos.x;
      if (pos.y < minY) minY = pos.y;
      if (pos.x + w > maxX) maxX = pos.x + w;
      if (pos.y + h > maxY) maxY = pos.y + h;
    }

    const contentW = Math.max(1, maxX - minX);
    const contentH = Math.max(1, maxY - minY);

    const padX = 64;
    const padTop = 56;
    const padBottom = 84;
    const availW = Math.max(160, vpW - padX * 2);
    const availH = Math.max(120, vpH - padTop - padBottom);

    const nextScale = clamp(Math.min(availW / contentW, availH / contentH), MIN_SCALE, 1.15);
    this.scale = nextScale;
    this.panX = padX + (availW - contentW * nextScale) * 0.5 - minX * nextScale;
    this.panY = padTop + (availH - contentH * nextScale) * 0.5 - minY * nextScale;
    this.applyWorldTransform();
  }

  setVisible(visible: boolean): void {
    if (this.visible === visible) return;
    this.visible = visible;
    this.viewportEl.hidden = !visible;
    this.viewportEl.classList.toggle('hidden', !visible);

    if (!visible) {
      this.cancelInteractions();
    } else {
      this.schedulePostLayoutWireSync();
    }
  }

  destroy(): void {
    this.cancelInteractions();
    if (this.measureRafId !== null) {
      cancelAnimationFrame(this.measureRafId);
      this.measureRafId = null;
    }

    this.viewportEl.removeEventListener('pointerdown', this.handleViewportPointerDown);
    this.viewportEl.removeEventListener('wheel', this.handleWheel);
    this.viewportEl.removeEventListener('click', this.handleViewportClick);
    this.viewportEl.removeEventListener('dblclick', this.handleViewportDblClick);
    window.removeEventListener('pointermove', this.handleWindowPointerMove);
    window.removeEventListener('pointerup', this.handleWindowPointerUp);
    window.removeEventListener('pointercancel', this.handleWindowPointerCancel);
    window.removeEventListener('blur', this.handleWindowBlur);
    window.removeEventListener('keydown', this.handleKeyDown);

    this.nodeEls.clear();
    this.nodePositions.clear();
    this.badgeEls.clear();
    this.lastBadges.clear();
    this.portDotEls.clear();
    this.portOffsets.clear();
    this.edgeVisuals.clear();
    this.inputPortRefs = [];
    this.graph = null;

    this.viewportEl.remove();
  }

  private buildPalette(): HTMLDivElement {
    const palette = document.createElement('div');
    palette.className = 'patch-palette';
    palette.setAttribute('role', 'toolbar');
    palette.setAttribute('aria-label', 'Add patch nodes');

    for (const item of PALETTE_ITEMS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'patch-palette-btn';
      btn.dataset.addKind = item.kind;
      btn.dataset.lane = item.lane;
      btn.style.setProperty('--lane-color', LANE_COLORS[item.lane]);
      btn.textContent = item.label;
      btn.title = NODE_CATALOG[item.kind].description;
      palette.appendChild(btn);
    }

    const sep = document.createElement('span');
    sep.className = 'patch-palette-sep';
    sep.setAttribute('aria-hidden', 'true');
    palette.appendChild(sep);

    const fitBtn = document.createElement('button');
    fitBtn.type = 'button';
    fitBtn.className = 'patch-palette-btn patch-fit-btn';
    fitBtn.dataset.action = 'fit';
    fitBtn.textContent = 'Fit View';
    fitBtn.title = 'Center and fit all nodes in view';
    palette.appendChild(fitBtn);

    return palette;
  }

  private createNodeElement(node: PatchNode, plan: CompiledPatchPlan): HTMLElement {
    const spec = NODE_CATALOG[node.kind];
    const laneColor = LANE_COLORS[spec.lane];
    const isActive = plan.activeNodeIds.has(node.id);
    const isSelected = this.selectedNodeId === node.id;
    const isPeeking = this.peekNodeId === node.id;

    const card = document.createElement('div');
    card.className = 'patch-node';
    if (isSelected) card.classList.add('selected');
    if (!isActive) card.classList.add('inactive');
    if (node.bypassed) card.classList.add('bypassed');
    if (isPeeking) card.classList.add('peeking');

    card.dataset.nodeId = node.id;
    card.dataset.nodeKind = node.kind;
    card.dataset.lane = spec.lane;
    card.style.setProperty('--lane-color', laneColor);
    card.style.left = '0px';
    card.style.top = '0px';
    card.style.transform = `translate3d(${node.x}px, ${node.y}px, 0)`;

    const accent = document.createElement('div');
    accent.className = 'node-accent';
    accent.dataset.lane = spec.lane;
    accent.style.backgroundColor = laneColor;

    const header = document.createElement('div');
    header.className = 'node-header';

    const titleEl = document.createElement('span');
    titleEl.className = 'node-title';
    titleEl.textContent = spec.title;
    titleEl.title = spec.description;

    const cachedBadge = this.lastBadges.get(node.id);
    const badgeState = cachedBadge?.state ?? 'idle';
    const badgeEl = document.createElement('span');
    badgeEl.className = `node-badge badge-${badgeState}`;
    badgeEl.dataset.badgeFor = node.id;
    badgeEl.dataset.state = badgeState;
    badgeEl.textContent = cachedBadge?.text ?? (isActive ? 'READY' : 'OFF');
    this.badgeEls.set(node.id, badgeEl);

    const actions = document.createElement('div');
    actions.className = 'node-actions';

    if (spec.peekView) {
      const peekBtn = document.createElement('button');
      peekBtn.type = 'button';
      peekBtn.className = isPeeking ? 'node-peek-btn active' : 'node-peek-btn';
      peekBtn.dataset.action = 'peek';
      peekBtn.dataset.nodeId = node.id;
      peekBtn.setAttribute('aria-pressed', String(isPeeking));
      peekBtn.title = isPeeking ? `Stop peeking ${spec.title}` : `Peek ${spec.title} signal`;
      peekBtn.appendChild(createEyeSvg());
      actions.appendChild(peekBtn);
    }

    if (node.kind !== 'outputStage' && node.kind !== 'videoSource') {
      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'node-delete-btn';
      delBtn.dataset.action = 'delete';
      delBtn.dataset.nodeId = node.id;
      delBtn.title = `Remove ${spec.title}`;
      delBtn.setAttribute('aria-label', `Remove ${spec.title}`);
      delBtn.textContent = '×';
      actions.appendChild(delBtn);
    }

    header.append(titleEl, badgeEl, actions);

    const portsEl = document.createElement('div');
    portsEl.className = 'node-ports';

    const inputsCol = document.createElement('div');
    inputsCol.className = 'node-ports-in';
    for (const port of spec.inputs) {
      inputsCol.appendChild(this.createPortRow(node.id, port, 'in'));
    }

    const outputsCol = document.createElement('div');
    outputsCol.className = 'node-ports-out';
    for (const port of spec.outputs) {
      outputsCol.appendChild(this.createPortRow(node.id, port, 'out'));
    }

    portsEl.append(inputsCol, outputsCol);
    card.append(accent, header, portsEl);
    return card;
  }

  private createPortRow(nodeId: string, port: PortDef, dir: 'in' | 'out'): HTMLDivElement {
    const color = PORT_COLORS[port.type];
    const row = document.createElement('div');
    row.className = dir === 'in' ? 'port-row port-in' : 'port-row port-out';
    if (port.optional) row.classList.add('port-optional');
    row.dataset.portId = port.id;
    row.dataset.portType = port.type;

    const dot = document.createElement('button');
    dot.type = 'button';
    dot.className = 'port-dot';
    dot.dataset.nodeId = nodeId;
    dot.dataset.portId = port.id;
    dot.dataset.portDir = dir;
    dot.dataset.portType = port.type;
    dot.style.setProperty('--port-color', color);
    dot.style.backgroundColor = color;
    dot.title = `${port.label} (${port.type}${port.optional ? ', optional' : ''})`;
    dot.setAttribute('aria-label', `${dir === 'in' ? 'Input' : 'Output'} ${port.label} (${port.type})`);

    this.portDotEls.set(portKey(nodeId, dir, port.id), dot);
    if (dir === 'in') {
      this.inputPortRefs.push({ el: dot, nodeId, portId: port.id });
    }

    const label = document.createElement('span');
    label.className = 'port-label';
    label.textContent = port.label;

    if (dir === 'in') {
      row.append(dot, label);
    } else {
      row.append(label, dot);
    }
    return row;
  }

  private createEdgeVisual(edge: PatchEdge, graph: PatchGraph, plan: CompiledPatchPlan): EdgeVisual | null {
    const fromPos = this.getPortWorldPosition(edge.fromNode, 'out', edge.fromPort);
    const toPos = this.getPortWorldPosition(edge.toNode, 'in', edge.toPort);
    if (!fromPos || !toPos) return null;

    const portType = this.findOutputPortType(graph, edge.fromNode, edge.fromPort);
    const baseColor = portType ? PORT_COLORS[portType] : '#94a3b8';
    const isActive = plan.activeEdgeIds.has(edge.id);
    const isReadback = plan.readbackEdgeIds.has(edge.id);
    const strokeColor = isReadback ? '#b6382b' : baseColor;

    const { d, midX, midY } = computeWirePath(fromPos.x, fromPos.y, toPos.x, toPos.y);

    const group = document.createElementNS(SVG_NS, 'g');
    group.setAttribute('class', isReadback ? 'patch-wire-group wire-group-readback' : 'patch-wire-group');
    group.dataset.edgeId = edge.id;

    const hitPath = document.createElementNS(SVG_NS, 'path');
    hitPath.setAttribute('class', 'patch-wire-hit');
    hitPath.setAttribute('d', d);
    hitPath.setAttribute('fill', 'none');
    hitPath.setAttribute('stroke', 'transparent');
    hitPath.setAttribute('stroke-width', '14');
    hitPath.setAttribute('pointer-events', 'stroke');
    hitPath.dataset.edgeId = edge.id;

    const title = document.createElementNS(SVG_NS, 'title');
    title.textContent = isReadback
      ? 'CPU READBACK — Click to X-Ray · Double-click or Del to disconnect'
      : 'Click to X-Ray · Double-click or Del to disconnect';
    hitPath.appendChild(title);

    const visiblePath = document.createElementNS(SVG_NS, 'path');
    const wireClasses = ['patch-wire'];
    if (isActive) wireClasses.push('wire-active');
    if (isReadback) wireClasses.push('wire-readback');
    if (this.selectedEdgeId === edge.id) wireClasses.push('wire-selected');
    visiblePath.setAttribute('class', wireClasses.join(' '));
    visiblePath.setAttribute('d', d);
    visiblePath.setAttribute('fill', 'none');
    visiblePath.setAttribute('stroke', strokeColor);
    visiblePath.setAttribute('pointer-events', 'none');
    visiblePath.style.setProperty('--wire-color', strokeColor);

    group.append(hitPath, visiblePath);

    let readbackBadge: SVGGElement | null = null;
    if (isReadback) {
      readbackBadge = document.createElementNS(SVG_NS, 'g');
      readbackBadge.setAttribute('class', 'wire-readback-badge');
      readbackBadge.setAttribute('pointer-events', 'none');
      readbackBadge.setAttribute('transform', `translate(${midX.toFixed(1)}, ${midY.toFixed(1)})`);

      const bg = document.createElementNS(SVG_NS, 'rect');
      bg.setAttribute('class', 'wire-readback-bg');
      bg.setAttribute('x', '-48');
      bg.setAttribute('y', '-10');
      bg.setAttribute('width', '96');
      bg.setAttribute('height', '20');
      bg.setAttribute('rx', '2');
      bg.setAttribute('fill', '#f8eae6');
      bg.setAttribute('stroke', '#b6382b');
      bg.setAttribute('stroke-width', '1');

      const label = document.createElementNS(SVG_NS, 'text');
      label.setAttribute('class', 'wire-readback-label');
      label.setAttribute('x', '0');
      label.setAttribute('y', '3.5');
      label.setAttribute('text-anchor', 'middle');
      label.setAttribute('fill', '#b6382b');
      label.setAttribute('font-size', '9');
      label.setAttribute('font-weight', '700');
      label.textContent = 'CPU READBACK';

      readbackBadge.append(bg, label);
      group.appendChild(readbackBadge);
    }

    return { edge, group, hitPath, visiblePath, readbackBadge };
  }

  private findOutputPortType(graph: PatchGraph, nodeId: string, portId: string): PortType | null {
    const node = graph.nodes.find((n) => n.id === nodeId);
    if (!node) return null;
    const port = NODE_CATALOG[node.kind].outputs.find((p) => p.id === portId);
    return port ? port.type : null;
  }

  private measurePortOffsets(): void {
    const worldRect = this.worldEl.getBoundingClientRect();
    const canMeasureDom = this.visible && this.scale > 0 && this.viewportEl.clientWidth > 0;

    if (canMeasureDom) {
      for (const [key, dotEl] of this.portDotEls) {
        const nodeId = dotEl.dataset.nodeId;
        if (!nodeId) continue;
        const nodePos = this.nodePositions.get(nodeId);
        if (!nodePos) continue;
        const dotRect = dotEl.getBoundingClientRect();
        if (dotRect.width <= 0 || dotRect.height <= 0) continue;

        const worldX = (dotRect.left + dotRect.width * 0.5 - worldRect.left) / this.scale;
        const worldY = (dotRect.top + dotRect.height * 0.5 - worldRect.top) / this.scale;
        this.portOffsets.set(key, { x: worldX - nodePos.x, y: worldY - nodePos.y });
      }
    }

    if (!this.graph) return;
    for (const node of this.graph.nodes) {
      const spec = NODE_CATALOG[node.kind];
      spec.inputs.forEach((port, idx) => {
        const key = portKey(node.id, 'in', port.id);
        if (!this.portOffsets.has(key)) {
          this.portOffsets.set(key, { x: 0, y: 48 + idx * 24 });
        }
      });
      spec.outputs.forEach((port, idx) => {
        const key = portKey(node.id, 'out', port.id);
        if (!this.portOffsets.has(key)) {
          this.portOffsets.set(key, { x: DEFAULT_NODE_W, y: 48 + idx * 24 });
        }
      });
    }
  }

  private getPortWorldPosition(nodeId: string, dir: 'in' | 'out', portId: string): Point | null {
    const nodePos = this.nodePositions.get(nodeId);
    if (!nodePos) return null;
    const offset = this.portOffsets.get(portKey(nodeId, dir, portId));
    if (!offset) return null;
    return { x: nodePos.x + offset.x, y: nodePos.y + offset.y };
  }

  private updateEdgeVisual(visual: EdgeVisual): void {
    const fromPos = this.getPortWorldPosition(visual.edge.fromNode, 'out', visual.edge.fromPort);
    const toPos = this.getPortWorldPosition(visual.edge.toNode, 'in', visual.edge.toPort);
    if (!fromPos || !toPos) return;

    const { d, midX, midY } = computeWirePath(fromPos.x, fromPos.y, toPos.x, toPos.y);
    visual.hitPath.setAttribute('d', d);
    visual.visiblePath.setAttribute('d', d);
    if (visual.readbackBadge) {
      visual.readbackBadge.setAttribute('transform', `translate(${midX.toFixed(1)}, ${midY.toFixed(1)})`);
    }
  }

  private updateAllWirePaths(): void {
    for (const visual of this.edgeVisuals.values()) {
      this.updateEdgeVisual(visual);
    }
  }

  private schedulePostLayoutWireSync(): void {
    if (this.measureRafId !== null) {
      cancelAnimationFrame(this.measureRafId);
    }
    this.measureRafId = requestAnimationFrame(() => {
      this.measureRafId = null;
      if (!this.visible || !this.graph) return;
      this.measurePortOffsets();
      this.updateAllWirePaths();
    });
  }

  private applyWorldTransform(): void {
    this.worldEl.style.transform = `translate3d(${this.panX.toFixed(2)}px, ${this.panY.toFixed(2)}px, 0) scale(${this.scale.toFixed(4)})`;
  }

  private clientToWorld(clientX: number, clientY: number): Point {
    const vpRect = this.viewportEl.getBoundingClientRect();
    return {
      x: (clientX - vpRect.left - this.panX) / this.scale,
      y: (clientY - vpRect.top - this.panY) / this.scale,
    };
  }

  private beginWireSession(
    fromNode: string,
    fromPort: string,
    pointerId: number | null,
    clientX: number,
    clientY: number,
    clickMode: boolean,
  ): void {
    if (!this.graph) return;
    this.endWireSession();
    this.measurePortOffsets();

    const startPos = this.getPortWorldPosition(fromNode, 'out', fromPort);
    if (!startPos) return;

    const portType = this.findOutputPortType(this.graph, fromNode, fromPort);
    const color = portType ? PORT_COLORS[portType] : '#1f5673';

    this.wireSession = {
      pointerId,
      fromNode,
      fromPort,
      startX: startPos.x,
      startY: startPos.y,
      startClientX: clientX,
      startClientY: clientY,
      isDragging: false,
      clickMode,
      hoveredTarget: null,
    };

    const sourceDot = this.portDotEls.get(portKey(fromNode, 'out', fromPort));
    sourceDot?.classList.add('wiring-source');
    this.viewportEl.classList.add('wiring');

    for (const ref of this.inputPortRefs) {
      const ok = canConnect(this.graph, fromNode, fromPort, ref.nodeId, ref.portId);
      ref.el.classList.toggle('compatible', ok);
      ref.el.classList.toggle('dimmed', !ok);
    }

    this.previewPath.setAttribute('stroke', color);
    this.previewPath.style.display = '';
    const endPos = clickMode ? startPos : this.clientToWorld(clientX, clientY);
    this.previewPath.setAttribute('d', computeWirePath(startPos.x, startPos.y, endPos.x, endPos.y).d);
  }

  private updateWirePreview(clientX: number, clientY: number): void {
    const session = this.wireSession;
    if (!session) return;

    let endPoint = this.clientToWorld(clientX, clientY);
    const hitEl = document.elementFromPoint(clientX, clientY);
    const targetDot = hitEl instanceof Element ? hitEl.closest<HTMLButtonElement>('.port-dot[data-port-dir="in"]') : null;

    let snappedTarget: HTMLButtonElement | null = null;
    if (targetDot && targetDot.classList.contains('compatible')) {
      const tNode = targetDot.dataset.nodeId;
      const tPort = targetDot.dataset.portId;
      if (tNode && tPort) {
        const snappedPos = this.getPortWorldPosition(tNode, 'in', tPort);
        if (snappedPos) {
          endPoint = snappedPos;
          snappedTarget = targetDot;
        }
      }
    }

    if (session.hoveredTarget !== snappedTarget) {
      session.hoveredTarget?.classList.remove('snap-target');
      snappedTarget?.classList.add('snap-target');
      session.hoveredTarget = snappedTarget;
    }

    const { d } = computeWirePath(session.startX, session.startY, endPoint.x, endPoint.y);
    this.previewPath.setAttribute('d', d);
  }

  private endWireSession(): void {
    const session = this.wireSession;
    if (!session) return;

    const sourceDot = this.portDotEls.get(portKey(session.fromNode, 'out', session.fromPort));
    sourceDot?.classList.remove('wiring-source');
    session.hoveredTarget?.classList.remove('snap-target');

    for (const ref of this.inputPortRefs) {
      ref.el.classList.remove('compatible', 'dimmed');
    }

    this.previewPath.style.display = 'none';
    this.previewPath.removeAttribute('d');
    this.viewportEl.classList.remove('wiring');
    this.wireSession = null;
  }

  private releasePointerCaptureSafe(pointerId: number | null): void {
    if (pointerId === null) return;
    try {
      if (this.viewportEl.hasPointerCapture(pointerId)) {
        this.viewportEl.releasePointerCapture(pointerId);
      }
    } catch {
      // Ignore if pointer is no longer active.
    }
  }

  private cancelInteractions(): void {
    if (this.panSession) {
      this.releasePointerCaptureSafe(this.panSession.pointerId);
      this.panSession = null;
      this.viewportEl.classList.remove('panning');
    }
    if (this.dragSession) {
      this.releasePointerCaptureSafe(this.dragSession.pointerId);
      this.dragSession.nodeEl.classList.remove('dragging');
      this.dragSession = null;
    }
    if (this.wireSession) {
      this.releasePointerCaptureSafe(this.wireSession.pointerId);
    }
    this.endWireSession();
  }

  private readonly handleViewportPointerDown = (e: PointerEvent): void => {
    if (!this.visible) return;
    const target = e.target instanceof Element ? e.target : null;
    if (!target) return;

    // Ignore palette interactions (handled on click)
    if (target.closest('.patch-palette')) {
      return;
    }

    // Wire hit target — prevent canvas pan so click disconnects cleanly
    if (target.closest('.patch-wire-hit')) {
      e.stopPropagation();
      return;
    }

    // Port dot interaction
    const portDot = target.closest<HTMLButtonElement>('.port-dot');
    if (portDot && e.button === 0) {
      e.stopPropagation();
      e.preventDefault();
      const nodeId = portDot.dataset.nodeId;
      const portId = portDot.dataset.portId;
      const dir = portDot.dataset.portDir;
      if (!nodeId || !portId) return;

      if (dir === 'out') {
        if (
          this.wireSession &&
          this.wireSession.clickMode &&
          this.wireSession.fromNode === nodeId &&
          this.wireSession.fromPort === portId
        ) {
          this.endWireSession();
          return;
        }
        this.beginWireSession(nodeId, portId, e.pointerId, e.clientX, e.clientY, false);
        return;
      }

      if (dir === 'in' && this.wireSession && this.wireSession.clickMode) {
        if (this.graph && canConnect(this.graph, this.wireSession.fromNode, this.wireSession.fromPort, nodeId, portId)) {
          const { fromNode, fromPort } = this.wireSession;
          this.endWireSession();
          this.callbacks.onConnect(fromNode, fromPort, nodeId, portId);
        } else {
          this.endWireSession();
        }
        return;
      }
      return;
    }

    // Node action buttons (peek / delete) — let click handle them
    if (target.closest('.node-peek-btn') || target.closest('.node-delete-btn')) {
      e.stopPropagation();
      return;
    }

    // Cancel any click-mode wire when clicking elsewhere
    if (this.wireSession?.clickMode) {
      this.endWireSession();
      if (!target.closest('.patch-node')) {
        return;
      }
    }

    // Node card interaction
    const nodeEl = target.closest<HTMLElement>('.patch-node');
    if (nodeEl) {
      const nodeId = nodeEl.dataset.nodeId;
      if (!nodeId) return;
      e.stopPropagation();

      const inHeader = target.closest('.node-header') !== null;
      if (inHeader && e.button === 0) {
        e.preventDefault();
      }

      if (this.selectedNodeId !== nodeId) {
        this.callbacks.onSelectNode(nodeId);
      }

      if (inHeader && e.button === 0) {
        const liveNodeEl = this.nodeEls.get(nodeId) ?? nodeEl;
        const pos = this.nodePositions.get(nodeId);
        if (!pos) return;
        this.measurePortOffsets();

        const connectedEdges: EdgeVisual[] = [];
        for (const visual of this.edgeVisuals.values()) {
          if (visual.edge.fromNode === nodeId || visual.edge.toNode === nodeId) {
            connectedEdges.push(visual);
          }
        }

        liveNodeEl.classList.add('dragging');
        try {
          this.viewportEl.setPointerCapture(e.pointerId);
        } catch {
          // Ignore pointer capture errors on synthetic events.
        }
        this.dragSession = {
          pointerId: e.pointerId,
          nodeId,
          nodeEl: liveNodeEl,
          startClientX: e.clientX,
          startClientY: e.clientY,
          origX: pos.x,
          origY: pos.y,
          lastX: pos.x,
          lastY: pos.y,
          moved: false,
          connectedEdges,
        };
      }
      return;
    }

    // Empty viewport background -> pan
    if (e.button === 0 || e.button === 1) {
      e.preventDefault();
      try {
        this.viewportEl.setPointerCapture(e.pointerId);
      } catch {
        // Ignore pointer capture errors on synthetic events.
      }
      this.panSession = {
        pointerId: e.pointerId,
        startClientX: e.clientX,
        startClientY: e.clientY,
        startPanX: this.panX,
        startPanY: this.panY,
        moved: false,
      };
    }
  };

  private readonly handleWindowPointerMove = (e: PointerEvent): void => {
    if (this.dragSession && e.pointerId === this.dragSession.pointerId) {
      const dx = (e.clientX - this.dragSession.startClientX) / this.scale;
      const dy = (e.clientY - this.dragSession.startClientY) / this.scale;
      const nextX = Math.round(this.dragSession.origX + dx);
      const nextY = Math.round(this.dragSession.origY + dy);

      if (nextX === this.dragSession.lastX && nextY === this.dragSession.lastY) return;
      this.dragSession.moved = true;
      this.dragSession.lastX = nextX;
      this.dragSession.lastY = nextY;

      this.nodePositions.set(this.dragSession.nodeId, { x: nextX, y: nextY });
      this.dragSession.nodeEl.style.transform = `translate3d(${nextX}px, ${nextY}px, 0)`;

      for (const visual of this.dragSession.connectedEdges) {
        this.updateEdgeVisual(visual);
      }
      return;
    }

    if (this.wireSession) {
      if (this.wireSession.pointerId === null || this.wireSession.clickMode || e.pointerId === this.wireSession.pointerId) {
        if (!this.wireSession.isDragging) {
          const dist = Math.hypot(e.clientX - this.wireSession.startClientX, e.clientY - this.wireSession.startClientY);
          if (dist > 5) {
            this.wireSession.isDragging = true;
          }
        }
        this.updateWirePreview(e.clientX, e.clientY);
      }
      return;
    }

    if (this.panSession && e.pointerId === this.panSession.pointerId) {
      const dx = e.clientX - this.panSession.startClientX;
      const dy = e.clientY - this.panSession.startClientY;
      if (!this.panSession.moved && Math.hypot(dx, dy) > 3) {
        this.panSession.moved = true;
        this.viewportEl.classList.add('panning');
      }
      if (this.panSession.moved) {
        this.panX = this.panSession.startPanX + dx;
        this.panY = this.panSession.startPanY + dy;
        this.applyWorldTransform();
      }
    }
  };

  private readonly handleWindowPointerUp = (e: PointerEvent): void => {
    if (this.dragSession && e.pointerId === this.dragSession.pointerId) {
      const { nodeId, nodeEl, lastX, lastY, moved } = this.dragSession;
      this.releasePointerCaptureSafe(e.pointerId);
      nodeEl.classList.remove('dragging');
      this.dragSession = null;
      if (moved) {
        this.callbacks.onMoveNode(nodeId, lastX, lastY);
      }
      return;
    }

    if (this.wireSession && !this.wireSession.clickMode && e.pointerId === this.wireSession.pointerId) {
      const hitEl = document.elementFromPoint(e.clientX, e.clientY);
      const targetDot = hitEl instanceof Element ? hitEl.closest<HTMLButtonElement>('.port-dot[data-port-dir="in"]') : null;

      if (targetDot && this.graph) {
        const targetNode = targetDot.dataset.nodeId;
        const targetPort = targetDot.dataset.portId;
        if (targetNode && targetPort && canConnect(this.graph, this.wireSession.fromNode, this.wireSession.fromPort, targetNode, targetPort)) {
          const { fromNode, fromPort } = this.wireSession;
          this.endWireSession();
          this.callbacks.onConnect(fromNode, fromPort, targetNode, targetPort);
          return;
        }
      }

      if (!this.wireSession.isDragging) {
        // Click on output port -> keep session alive in accessible click-to-connect mode
        this.wireSession.clickMode = true;
        this.wireSession.pointerId = null;
        return;
      }

      this.endWireSession();
      return;
    }

    if (this.panSession && e.pointerId === this.panSession.pointerId) {
      const moved = this.panSession.moved;
      this.releasePointerCaptureSafe(e.pointerId);
      this.panSession = null;
      this.viewportEl.classList.remove('panning');
      if (!moved) {
        this.callbacks.onSelectNode(null);
      }
    }
  };

  private readonly handleWindowPointerCancel = (): void => {
    this.cancelInteractions();
  };

  private readonly handleWindowBlur = (): void => {
    this.cancelInteractions();
  };

  private readonly handleViewportClick = (e: MouseEvent): void => {
    const target = e.target instanceof Element ? e.target : null;
    if (!target) return;

    // Palette buttons
    const paletteBtn = target.closest<HTMLButtonElement>('.patch-palette-btn');
    if (paletteBtn) {
      e.stopPropagation();
      if (paletteBtn.dataset.action === 'fit') {
        if (this.graph) this.fitView(this.graph);
        return;
      }
      const kind = paletteBtn.dataset.addKind as NodeKind | undefined;
      if (kind) {
        const vpRect = this.viewportEl.getBoundingClientRect();
        const vpW = this.viewportEl.clientWidth || 960;
        const vpH = this.viewportEl.clientHeight || 640;
        const offset = (this.addCounter % 5) * 28 - 56;
        this.addCounter += 1;
        const centerWorld = this.clientToWorld(
          vpRect.left + vpW * 0.45 + offset,
          vpRect.top + vpH * 0.45 + offset,
        );
        let nx = Math.round(centerWorld.x);
        let ny = Math.round(centerWorld.y);
        for (let tries = 0; tries < 12; tries++) {
          let overlaps = false;
          for (const pos of this.nodePositions.values()) {
            if (Math.abs(pos.x - nx) < 22 && Math.abs(pos.y - ny) < 22) {
              overlaps = true;
              break;
            }
          }
          if (!overlaps) break;
          nx += 28;
          ny += 28;
        }
        this.callbacks.onAddNode(kind, nx, ny);
      }
      return;
    }

    // Wire click -> select for X-Ray inspection (double-click or Del disconnects)
    const wireHit = target.closest<SVGPathElement>('.patch-wire-hit');
    if (wireHit) {
      e.stopPropagation();
      const edgeId = wireHit.dataset.edgeId;
      if (edgeId) {
        this.callbacks.onSelectEdge(edgeId);
      }
      return;
    }

    // Peek button
    const peekBtn = target.closest<HTMLButtonElement>('.node-peek-btn');
    if (peekBtn) {
      e.stopPropagation();
      const nodeId = peekBtn.dataset.nodeId;
      if (nodeId) {
        this.callbacks.onPeekNode(this.peekNodeId === nodeId ? null : nodeId);
      }
      return;
    }

    // Delete button
    const delBtn = target.closest<HTMLButtonElement>('.node-delete-btn');
    if (delBtn) {
      e.stopPropagation();
      const nodeId = delBtn.dataset.nodeId;
      if (nodeId) {
        this.callbacks.onRemoveNode(nodeId);
      }
      return;
    }

    // Keyboard activation fallback for port dots (Enter / Space triggers click with detail === 0)
    const portDot = target.closest<HTMLButtonElement>('.port-dot');
    if (portDot && e.detail === 0) {
      e.stopPropagation();
      const nodeId = portDot.dataset.nodeId;
      const portId = portDot.dataset.portId;
      const dir = portDot.dataset.portDir;
      if (!nodeId || !portId) return;

      if (dir === 'out') {
        if (this.wireSession?.fromNode === nodeId && this.wireSession.fromPort === portId) {
          this.endWireSession();
        } else {
          const rect = portDot.getBoundingClientRect();
          this.beginWireSession(nodeId, portId, null, rect.left + rect.width * 0.5, rect.top + rect.height * 0.5, true);
        }
      } else if (dir === 'in' && this.wireSession && this.graph) {
        if (canConnect(this.graph, this.wireSession.fromNode, this.wireSession.fromPort, nodeId, portId)) {
          const { fromNode, fromPort } = this.wireSession;
          this.endWireSession();
          this.callbacks.onConnect(fromNode, fromPort, nodeId, portId);
        } else {
          this.endWireSession();
        }
      }
    }
  };

  private readonly handleWheel = (e: WheelEvent): void => {
    if (!this.visible) return;
    e.preventDefault();

    const vpRect = this.viewportEl.getBoundingClientRect();
    const mouseX = e.clientX - vpRect.left;
    const mouseY = e.clientY - vpRect.top;

    const worldX = (mouseX - this.panX) / this.scale;
    const worldY = (mouseY - this.panY) / this.scale;

    const zoomFactor = Math.exp(-e.deltaY * 0.0015);
    const nextScale = clamp(this.scale * zoomFactor, MIN_SCALE, MAX_SCALE);

    this.scale = nextScale;
    this.panX = mouseX - worldX * nextScale;
    this.panY = mouseY - worldY * nextScale;
    this.applyWorldTransform();
  };

  private readonly handleViewportDblClick = (e: MouseEvent): void => {
    const target = e.target instanceof Element ? e.target : null;
    if (!target) return;
    const wireHit = target.closest<SVGPathElement>('.patch-wire-hit');
    if (wireHit?.dataset.edgeId) {
      e.stopPropagation();
      this.callbacks.onDisconnect(wireHit.dataset.edgeId);
    }
  };

  private readonly handleKeyDown = (e: KeyboardEvent): void => {
    if (!this.visible) return;
    if (
      e.target instanceof HTMLInputElement ||
      e.target instanceof HTMLSelectElement ||
      e.target instanceof HTMLTextAreaElement ||
      (e.target instanceof HTMLElement && e.target.isContentEditable)
    ) {
      return;
    }
    if (e.key === 'Escape' && this.wireSession) {
      this.endWireSession();
    } else if ((e.key === 'Delete' || e.key === 'Backspace') && this.selectedEdgeId) {
      e.preventDefault();
      this.callbacks.onDisconnect(this.selectedEdgeId);
    }
  };
}
