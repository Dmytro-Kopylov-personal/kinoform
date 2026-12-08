import { NODE_CATALOG, PORT_COLORS, type NodeKind, type PatchNode } from '../graph/schema';
import { NODE_TECH_DOCS, type WireXRayInfo } from '../labs/curriculum';
import { YOLOV8N_URL, YOLO11N_URL, type DetectedBox } from '../ml/detectWorkerClient';
import type { IoMode, SourceKind, ViewMode } from '../types';

export interface InspectorModelState {
  sourceKind: SourceKind;
  paused: boolean;
  depthStatus: string;
  depthReady: boolean;
  depthLoading: boolean;
  maskStatus: string;
  maskReady: boolean;
  maskLoading: boolean;
  poseStatus: string;
  poseReady: boolean;
  poseLoading: boolean;
  detectStatus: string;
  detectReady: boolean;
  detectLoading: boolean;
  detectedBoxes: DetectedBox[];
}

export interface InspectorCallbacks {
  onUpdateParams: (nodeId: string, patch: Record<string, string | number | boolean>) => void;
  onSelectSource: (kind: SourceKind) => void;
  onPickVideoFile: () => void;
  onTogglePause: () => void;
  onLoadDepthUrl: (url: string) => void;
  onPickLocalDepthOnnx: () => void;
  onLoadMask: () => void;
  onLoadPose: () => void;
  onLoadDetectUrl: (url: string) => void;
  onTogglePeek: (nodeId: string) => void;
  onDisconnectEdge: (edgeId: string) => void;
}

type InspectorTab = 'controls' | 'hood' | 'wgsl';

const DEPTH_PRESETS = [
  {
    label: 'Depth Anything V2 Small (fp16)',
    url: 'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_fp16.onnx',
  },
  {
    label: 'Depth Anything V2 Small (q4f16)',
    url: 'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_q4f16.onnx',
  },
  {
    label: 'Depth Anything V2 Small (fp32)',
    url: 'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx',
  },
] as const;

const DETECT_PRESETS = [
  { label: 'YOLOv8n (COCO 80 · 12 MB)', url: YOLOV8N_URL },
  { label: 'YOLO11n (COCO 80 · 10 MB)', url: YOLO11N_URL },
] as const;

const CLASS_FILTERS = [
  { id: -1, label: 'All COCO classes' },
  { id: 0, label: 'person (0)' },
  { id: 41, label: 'cup (41)' },
  { id: 39, label: 'bottle (39)' },
  { id: 67, label: 'cell phone (67)' },
  { id: 63, label: 'laptop (63)' },
  { id: 73, label: 'book (73)' },
  { id: 56, label: 'chair (56)' },
  { id: 15, label: 'cat (15)' },
  { id: 16, label: 'dog (16)' },
] as const;

const STAGE_VIEW_MODES: ReadonlyArray<{ mode: ViewMode; label: string }> = [
  { mode: 'refract', label: '1 Refract' },
  { mode: 'contours', label: '2 Contours' },
  { mode: 'kaleido', label: '3 Kaleido' },
  { mode: 'trails', label: '8 Trails' },
  { mode: 'posefield', label: '9 Pose' },
  { mode: 'detect', label: 'Detect ROI' },
  { mode: 'depth', label: '4 Depth' },
  { mode: 'flow', label: '5 Flow' },
  { mode: 'mask', label: '0 Mask' },
  { mode: 'source', label: '6 Source' },
  { mode: 'split', label: '7 Split Align' },
];

const LANE_LABELS: Record<'source' | 'fast' | 'slow' | 'sink', string> = {
  source: 'SOURCE',
  fast: 'FAST 120Hz',
  slow: 'SLOW WORKER',
  sink: 'STAGE',
};

function escapeHtml(str: string): string {
  return str
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function getParam<T extends string | number | boolean>(
  node: PatchNode,
  key: string,
  fallback: T,
): T {
  const val = node.params[key];
  if (typeof val === typeof fallback) return val as T;
  const def = NODE_CATALOG[node.kind].defaultParams[key];
  if (typeof def === typeof fallback) return def as T;
  return fallback;
}

export class NodeInspector {
  private readonly container: HTMLElement;
  private readonly callbacks: InspectorCallbacks;
  private renderedKey = '';
  private activeTab: InspectorTab = 'controls';
  private currentNode: PatchNode | null = null;
  private currentWire: WireXRayInfo | null = null;
  private currentState: InspectorModelState | null = null;
  private currentPeeking = false;

  constructor(container: HTMLElement, callbacks: InspectorCallbacks) {
    this.container = container;
    this.callbacks = callbacks;
  }

  render(
    node: PatchNode | null,
    state: InspectorModelState,
    isPeeking: boolean,
    wireXRay: WireXRayInfo | null = null,
  ): void {
    this.currentNode = node;
    this.currentWire = wireXRay;
    this.currentState = state;
    this.currentPeeking = isPeeking;

    if (wireXRay) {
      const key = `wire:${wireXRay.edgeId}:${wireXRay.isReadback}:${wireXRay.dimensions}:${wireXRay.transferPath}`;
      if (this.renderedKey !== key) {
        this.renderedKey = key;
        this.renderWireXRay(wireXRay);
      }
      return;
    }

    if (!node) {
      const key = 'empty';
      if (this.renderedKey !== key) {
        this.renderedKey = key;
        this.renderEmptyState(state);
      } else {
        this.updateStatus(state);
      }
      return;
    }

    const key = `node:${node.id}:${node.kind}:${this.activeTab}`;
    if (this.renderedKey !== key) {
      this.renderedKey = key;
      this.renderNodePanel(node, state, isPeeking);
    } else {
      this.syncNodeValues(node, state, isPeeking);
    }
  }

  updateStatus(state: InspectorModelState): void {
    this.currentState = state;

    const patchText = (sel: string, text: string) => {
      const el = this.container.querySelector<HTMLElement>(sel);
      if (el && el.textContent !== text) el.textContent = text;
    };
    const patchDisabled = (sel: string, disabled: boolean) => {
      const el = this.container.querySelector<HTMLButtonElement>(sel);
      if (el) el.disabled = disabled;
    };
    const patchLive = (sel: string, live: boolean) => {
      const el = this.container.querySelector<HTMLElement>(sel);
      if (el) el.classList.toggle('live', live);
    };

    patchText('[data-status="depth"]', state.depthStatus);
    patchText('[data-status="mask"]', state.maskStatus);
    patchText('[data-status="pose"]', state.poseStatus);
    patchText('[data-status="detect"]', state.detectStatus);

    patchDisabled('[data-action="load-depth"]', state.depthLoading);
    patchDisabled('[data-action="load-local-depth"]', state.depthLoading);
    patchDisabled('[data-action="load-mask"]', state.maskLoading);
    patchDisabled('[data-action="load-pose"]', state.poseLoading);
    patchDisabled('[data-action="load-detect"]', state.detectLoading);

    patchLive('[data-pill="depth"]', state.depthReady);
    patchLive('[data-pill="mask"]', state.maskReady);
    patchLive('[data-pill="pose"]', state.poseReady);
    patchLive('[data-pill="detect"]', state.detectReady);

    const boxesSummary = this.container.querySelector<HTMLElement>('[data-detect-boxes]');
    if (boxesSummary) {
      if (state.detectedBoxes.length === 0) {
        boxesSummary.textContent = state.detectReady ? 'No detections above threshold' : 'Load YOLO to populate BoxBuffer';
      } else {
        boxesSummary.textContent = state.detectedBoxes
          .slice(0, 4)
          .map((b) => `${b.label} ${Math.round(b.score * 100)}%`)
          .join(' · ');
      }
    }

    for (const btn of this.container.querySelectorAll<HTMLButtonElement>('[data-src-kind]')) {
      btn.classList.toggle('active', btn.dataset.srcKind === state.sourceKind);
    }
    const pauseBtn = this.container.querySelector<HTMLButtonElement>('[data-action="toggle-pause"]');
    if (pauseBtn) {
      pauseBtn.textContent = state.paused ? 'Resume' : 'Pause';
    }
  }

  private renderWireXRay(wire: WireXRayInfo): void {
    const color = PORT_COLORS[wire.portType as keyof typeof PORT_COLORS] ?? '#38bdf8';
    this.container.innerHTML = `
      <div class="inspector-section wire-xray-panel ${wire.isReadback ? 'is-readback' : ''}">
        <div class="xray-header">
          <div class="xray-title-row">
            <span class="xray-eyebrow">WIRE X-RAY</span>
            <span class="xray-dot" style="background:${color}"></span>
            <span class="xray-port" style="color:${color}">${escapeHtml(wire.portType)}</span>
          </div>
          <div class="xray-route">${escapeHtml(wire.fromLabel)} → ${escapeHtml(wire.toLabel)}</div>
        </div>

        <div class="xray-table">
          <div class="xray-row"><span class="xk">Format</span><span class="xv">${escapeHtml(wire.format)}</span></div>
          <div class="xray-row"><span class="xk">Dimensions</span><span class="xv">${escapeHtml(wire.dimensions)}</span></div>
          <div class="xray-row"><span class="xk">Footprint</span><span class="xv">${wire.vramKB >= 1 ? `${wire.vramKB.toFixed(0)} KB VRAM` : `${Math.round(wire.vramKB * 1024)} B VRAM`}</span></div>
          <div class="xray-row"><span class="xk">Tick Rate</span><span class="xv">${escapeHtml(wire.cadenceHz)}</span></div>
          <div class="xray-row"><span class="xk">Transfer</span><span class="xv ${wire.isReadback ? 'warn' : ''}">${escapeHtml(wire.transferPath)}</span></div>
          <div class="xray-row"><span class="xk">Readbacks</span><span class="xv ${wire.isReadback ? 'warn' : 'ok'}">${wire.isReadback ? '2 / tick (STALL)' : '0 / frame'}</span></div>
        </div>

        <p class="xray-notes">${escapeHtml(wire.notes)}</p>

        <button type="button" class="danger-outline-btn" data-action="disconnect-wire">
          Disconnect Wire (Del)
        </button>
      </div>
    `;

    this.container
      .querySelector<HTMLButtonElement>('[data-action="disconnect-wire"]')
      ?.addEventListener('click', () => {
        this.callbacks.onDisconnectEdge(wire.edgeId);
      });
  }

  private renderEmptyState(state: InspectorModelState): void {
    this.container.innerHTML = `
      <div class="inspector-section inspector-empty">
        <div class="insp-eyebrow">INSPECTOR</div>
        <p class="insp-desc">
          Select any <strong>node</strong> to tune parameters or inspect its WGSL shader.
          Click any <strong>wire</strong> to X-Ray its GPU format, VRAM footprint, and tick rate.
        </p>

        <div class="quick-workers">
          <div class="insp-eyebrow">QUICK-LOAD WORKERS</div>
          <div class="quick-worker-row">
            <span class="pill ${state.depthReady ? 'live' : ''}" data-pill="depth">Depth</span>
            <button type="button" data-action="load-depth" ${state.depthLoading ? 'disabled' : ''}>Load Depth V2</button>
          </div>
          <div class="status-line" data-status="depth">${escapeHtml(state.depthStatus)}</div>

          <div class="quick-worker-row">
            <span class="pill ${state.detectReady ? 'live' : ''}" data-pill="detect">YOLO</span>
            <button type="button" data-action="load-detect" ${state.detectLoading ? 'disabled' : ''}>Load YOLOv8n</button>
          </div>
          <div class="status-line" data-status="detect">${escapeHtml(state.detectStatus)}</div>

          <div class="quick-worker-row">
            <span class="pill ${state.maskReady ? 'live' : ''}" data-pill="mask">Mask</span>
            <button type="button" data-action="load-mask" ${state.maskLoading ? 'disabled' : ''}>Load MODNet</button>
          </div>
          <div class="status-line" data-status="mask">${escapeHtml(state.maskStatus)}</div>

          <div class="quick-worker-row">
            <span class="pill ${state.poseReady ? 'live' : ''}" data-pill="pose">Pose</span>
            <button type="button" data-action="load-pose" ${state.poseLoading ? 'disabled' : ''}>Load MoveNet</button>
          </div>
          <div class="status-line" data-status="pose">${escapeHtml(state.poseStatus)}</div>
        </div>
      </div>
    `;

    this.container.querySelector('[data-action="load-depth"]')?.addEventListener('click', () => {
      this.callbacks.onLoadDepthUrl(DEPTH_PRESETS[0].url);
    });
    this.container.querySelector('[data-action="load-detect"]')?.addEventListener('click', () => {
      this.callbacks.onLoadDetectUrl(YOLOV8N_URL);
    });
    this.container.querySelector('[data-action="load-mask"]')?.addEventListener('click', () => {
      this.callbacks.onLoadMask();
    });
    this.container.querySelector('[data-action="load-pose"]')?.addEventListener('click', () => {
      this.callbacks.onLoadPose();
    });
  }

  private renderNodePanel(node: PatchNode, state: InspectorModelState, isPeeking: boolean): void {
    const spec = NODE_CATALOG[node.kind];
    const doc = NODE_TECH_DOCS[node.kind];
    const hasWgsl = Boolean(doc?.wgslSource);
    if (this.activeTab === 'wgsl' && !hasWgsl) {
      this.activeTab = 'controls';
    }

    const tabsHtml = `
      <div class="insp-tabs" role="tablist">
        <button type="button" class="insp-tab ${this.activeTab === 'controls' ? 'active' : ''}" data-tab="controls">Controls</button>
        <button type="button" class="insp-tab ${this.activeTab === 'hood' ? 'active' : ''}" data-tab="hood">Under the Hood</button>
        ${hasWgsl ? `<button type="button" class="insp-tab ${this.activeTab === 'wgsl' ? 'active' : ''}" data-tab="wgsl">WGSL</button>` : ''}
      </div>
    `;

    const peekBtnHtml = spec.peekView
      ? `<button type="button" class="peek-toggle-btn ${isPeeking ? 'active' : ''}" data-action="peek">${isPeeking ? 'Peeking' : 'Peek'}</button>`
      : '';

    let bodyHtml = '';
    if (this.activeTab === 'controls') {
      bodyHtml = this.buildControlsHtml(node, state);
    } else if (this.activeTab === 'hood') {
      bodyHtml = this.buildHoodHtml(node.kind);
    } else {
      bodyHtml = this.buildWgslHtml(node.kind);
    }

    this.container.innerHTML = `
      <div class="inspector-section">
        <div class="insp-node-head">
          <div>
            <div class="insp-eyebrow">${LANE_LABELS[spec.lane]} · ${escapeHtml(doc.memoryDomain)}</div>
            <h3 class="insp-title">${escapeHtml(spec.title)}</h3>
          </div>
          ${peekBtnHtml}
        </div>
        ${tabsHtml}
        <div class="insp-body">${bodyHtml}</div>
      </div>
    `;

    // Bind tabs
    for (const tabBtn of this.container.querySelectorAll<HTMLButtonElement>('[data-tab]')) {
      tabBtn.addEventListener('click', () => {
        const nextTab = tabBtn.dataset.tab as InspectorTab;
        if (nextTab !== this.activeTab) {
          this.activeTab = nextTab;
          if (this.currentNode && this.currentState) {
            this.renderedKey = '';
            this.render(this.currentNode, this.currentState, this.currentPeeking, this.currentWire);
          }
        }
      });
    }

    this.container.querySelector('[data-action="peek"]')?.addEventListener('click', () => {
      this.callbacks.onTogglePeek(node.id);
    });

    if (this.activeTab === 'controls') {
      this.bindControlsEvents(node);
    }
  }

  private buildHoodHtml(kind: NodeKind): string {
    const doc = NODE_TECH_DOCS[kind];
    const spec = NODE_CATALOG[kind];
    return `
      <div class="hood-block">
        <p class="insp-desc">${escapeHtml(spec.description)}</p>
        <div class="hood-contract">
          <span class="xk">GPU CONTRACT</span>
          <code>${escapeHtml(doc.contract)}</code>
        </div>
        <ul class="hood-list">
          ${doc.mechanics.map((m) => `<li>${escapeHtml(m)}</li>`).join('')}
        </ul>
      </div>
    `;
  }

  private buildWgslHtml(kind: NodeKind): string {
    const doc = NODE_TECH_DOCS[kind];
    return `
      <div class="wgsl-block">
        <div class="wgsl-meta">
          <span>${escapeHtml(doc.wgslFile ?? 'shader.wgsl')}</span>
          <span class="muted">READ-ONLY</span>
        </div>
        <pre class="wgsl-pre"><code>${escapeHtml(doc.wgslSource ?? '')}</code></pre>
      </div>
    `;
  }

  private buildControlsHtml(node: PatchNode, state: InspectorModelState): string {
    switch (node.kind) {
      case 'videoSource':
        return `
          <div class="btn-row">
            <button type="button" data-src-kind="synth" class="${state.sourceKind === 'synth' ? 'active' : ''}">Synth</button>
            <button type="button" data-src-kind="webcam" class="${state.sourceKind === 'webcam' ? 'active' : ''}">Webcam</button>
            <button type="button" data-action="pick-video" class="${state.sourceKind === 'file' ? 'active' : ''}">Video File</button>
          </div>
          <button type="button" data-action="toggle-pause">${state.paused ? 'Resume' : 'Pause'}</button>
          <p class="hint">Drop any MP4/WebM directly onto the stage canvas.</p>
        `;

      case 'opticalFlow': {
        const gain = getParam<number>(node, 'advectGain', 0.85);
        return `
          <label class="control">
            <span>Advection Gain</span>
            <span class="val" data-val="advectGain">${gain.toFixed(2)}</span>
            <input type="range" data-param="advectGain" min="0" max="1" step="0.05" value="${gain}" />
          </label>
          <p class="hint">3-level Gaussian pyramid (64×36 → 128×72 → 256×144) running every display frame.</p>
        `;
      }

      case 'depthModel': {
        const modelUrl = getParam<string>(node, 'modelUrl', DEPTH_PRESETS[0].url);
        const ioMode = getParam<string>(node, 'ioMode', 'worker-isolated') as IoMode;
        const modelSize = getParam<number>(node, 'modelSize', 252);
        const cadence = getParam<number>(node, 'cadence', 4);
        const tokens = Math.round((modelSize / 14) ** 2);
        return `
          <select data-param="modelUrl" aria-label="Depth model preset">
            ${DEPTH_PRESETS.map(
              (p) => `<option value="${escapeHtml(p.url)}" ${p.url === modelUrl ? 'selected' : ''}>${escapeHtml(p.label)}</option>`,
            ).join('')}
          </select>
          <div class="btn-row">
            <button type="button" class="primary" data-action="load-depth" ${state.depthLoading ? 'disabled' : ''}>Load Depth</button>
            <button type="button" data-action="load-local-depth" ${state.depthLoading ? 'disabled' : ''}>Local .onnx</button>
          </div>
          <div class="status-line" data-status="depth">${escapeHtml(state.depthStatus)}</div>

          <div class="two-col">
            <label class="control">
              <span>IO Path</span>
              <select data-param="ioMode">
                <option value="worker-isolated" ${ioMode === 'worker-isolated' ? 'selected' : ''}>Worker Isolated</option>
                <option value="zero-copy" ${ioMode === 'zero-copy' ? 'selected' : ''}>Zero-Copy (Main)</option>
                <option value="naive-cpu" ${ioMode === 'naive-cpu' ? 'selected' : ''}>Naive CPU</option>
              </select>
            </label>
            <label class="control">
              <span>ViT Size</span>
              <select data-param="modelSize" data-num="true">
                ${[224, 252, 280, 336, 392, 518]
                  .map((sz) => `<option value="${sz}" ${sz === modelSize ? 'selected' : ''}>${sz}px</option>`)
                  .join('')}
              </select>
            </label>
          </div>
          <div class="hint mono-hint">Tokens: <strong data-val="vitTokens">${tokens}</strong> patches · Attention O(N²): <strong data-val="vitFlops">${((tokens * tokens) / 1000).toFixed(0)}k</strong></div>

          ${ioMode === 'naive-cpu' ? '<div class="warn-callout">Naive CPU forces 2 blocking readbacks per tick — depth I/O wires turn crimson.</div>' : ''}

          <label class="control">
            <span>Cadence</span>
            <span class="val" data-val="cadence">${cadence === 1 ? 'Every frame' : `Every ${cadence} frames`}</span>
            <input type="range" data-param="cadence" min="1" max="12" step="1" value="${cadence}" />
          </label>
        `;
      }

      case 'maskModel': {
        const maskSize = getParam<number>(node, 'maskSize', 256);
        const cadence = getParam<number>(node, 'cadence', 4);
        return `
          <button type="button" class="primary" data-action="load-mask" ${state.maskLoading ? 'disabled' : ''}>Load MODNet (25 MB)</button>
          <div class="status-line" data-status="mask">${escapeHtml(state.maskStatus)}</div>
          <label class="control">
            <span>Matte Resolution</span>
            <select data-param="maskSize" data-num="true">
              ${[256, 320, 384, 512]
                .map((sz) => `<option value="${sz}" ${sz === maskSize ? 'selected' : ''}>${sz}px</option>`)
                .join('')}
            </select>
          </label>
          <label class="control">
            <span>Cadence</span>
            <span class="val" data-val="cadence">Every ${cadence} frames</span>
            <input type="range" data-param="cadence" min="1" max="12" step="1" value="${cadence}" />
          </label>
        `;
      }

      case 'poseModel': {
        const cadence = getParam<number>(node, 'cadence', 2);
        return `
          <button type="button" class="primary" data-action="load-pose" ${state.poseLoading ? 'disabled' : ''}>Load MoveNet Lightning (9 MB)</button>
          <div class="status-line" data-status="pose">${escapeHtml(state.poseStatus)}</div>
          <label class="control">
            <span>Cadence</span>
            <span class="val" data-val="cadence">Every ${cadence} frames</span>
            <input type="range" data-param="cadence" min="1" max="8" step="1" value="${cadence}" />
          </label>
        `;
      }

      case 'detectModel': {
        const modelUrl = getParam<string>(node, 'modelUrl', YOLOV8N_URL);
        const conf = getParam<number>(node, 'confThreshold', 0.35);
        const classFilter = getParam<number>(node, 'classFilter', -1);
        const cadence = getParam<number>(node, 'cadence', 3);
        const boxesText =
          state.detectedBoxes.length > 0
            ? state.detectedBoxes
                .slice(0, 4)
                .map((b) => `${b.label} ${Math.round(b.score * 100)}%`)
                .join(' · ')
            : state.detectReady
              ? 'No detections above threshold'
              : 'Load YOLO to populate BoxBuffer';

        return `
          <select data-param="modelUrl" aria-label="YOLO model preset">
            ${DETECT_PRESETS.map(
              (p) => `<option value="${escapeHtml(p.url)}" ${p.url === modelUrl ? 'selected' : ''}>${escapeHtml(p.label)}</option>`,
            ).join('')}
          </select>
          <button type="button" class="primary" data-action="load-detect" ${state.detectLoading ? 'disabled' : ''}>Load YOLO Detector</button>
          <div class="status-line" data-status="detect">${escapeHtml(state.detectStatus)}</div>
          <div class="status-line mono-accent" data-detect-boxes>${escapeHtml(boxesText)}</div>

          <label class="control">
            <span>Class Filter</span>
            <select data-param="classFilter" data-num="true">
              ${CLASS_FILTERS.map(
                (c) => `<option value="${c.id}" ${c.id === classFilter ? 'selected' : ''}>${escapeHtml(c.label)}</option>`,
              ).join('')}
            </select>
          </label>

          <label class="control">
            <span>Confidence Threshold</span>
            <span class="val" data-val="confThreshold">${conf.toFixed(2)}</span>
            <input type="range" data-param="confThreshold" min="0.1" max="0.85" step="0.05" value="${conf}" />
          </label>

          <label class="control">
            <span>Cadence</span>
            <span class="val" data-val="cadence">Every ${cadence} frames</span>
            <input type="range" data-param="cadence" min="1" max="12" step="1" value="${cadence}" />
          </label>
        `;
      }

      case 'roiCrop': {
        const padding = getParam<number>(node, 'padding', 0.08);
        return `
          <label class="control">
            <span>ROI Margin Padding</span>
            <span class="val" data-val="padding">${Math.round(padding * 100)}%</span>
            <input type="range" data-param="padding" min="0" max="0.35" step="0.01" value="${padding}" />
          </label>
          <p class="hint">Samples primary BoxBuffer coordinates directly on GPU into a 320×320 rgba8unorm texture (zero CPU slice).</p>
        `;
      }

      case 'feedbackTrail': {
        const decay = getParam<number>(node, 'decay', 0.93);
        const intensity = getParam<number>(node, 'intensity', 0.75);
        return `
          <label class="control">
            <span>Trail Persistence</span>
            <span class="val" data-val="decay">${decay.toFixed(2)}</span>
            <input type="range" data-param="decay" min="0.75" max="0.98" step="0.01" value="${decay}" />
          </label>
          <label class="control">
            <span>Injection Gain</span>
            <span class="val" data-val="intensity">${intensity.toFixed(2)}</span>
            <input type="range" data-param="intensity" min="0" max="1.5" step="0.05" value="${intensity}" />
          </label>
        `;
      }

      case 'outputStage': {
        const viewMode = getParam<string>(node, 'viewMode', 'refract') as ViewMode;
        const intensity = getParam<number>(node, 'intensity', 0.7);
        return `
          <div class="btn-grid">
            ${STAGE_VIEW_MODES.map(
              (m) =>
                `<button type="button" data-view-mode="${m.mode}" class="${m.mode === viewMode ? 'active' : ''}">${escapeHtml(m.label)}</button>`,
            ).join('')}
          </div>
          <label class="control">
            <span>Effect / Field Gain</span>
            <span class="val" data-val="intensity">${intensity.toFixed(2)}</span>
            <input type="range" data-param="intensity" min="0" max="1.5" step="0.05" value="${intensity}" />
          </label>
        `;
      }
    }
  }

  private bindControlsEvents(node: PatchNode): void {
    for (const input of this.container.querySelectorAll<HTMLInputElement>('input[type="range"][data-param]')) {
      input.addEventListener('input', () => {
        const key = input.dataset.param!;
        const num = Number(input.value);
        const valEl = this.container.querySelector<HTMLElement>(`[data-val="${key}"]`);
        if (valEl) {
          if (key === 'cadence') valEl.textContent = num === 1 ? 'Every frame' : `Every ${num} frames`;
          else if (key === 'padding') valEl.textContent = `${Math.round(num * 100)}%`;
          else valEl.textContent = num.toFixed(2);
        }
        this.callbacks.onUpdateParams(node.id, { [key]: num });
      });
    }

    for (const select of this.container.querySelectorAll<HTMLSelectElement>('select[data-param]')) {
      select.addEventListener('change', () => {
        const key = select.dataset.param!;
        const val = select.dataset.num === 'true' ? Number(select.value) : select.value;
        this.callbacks.onUpdateParams(node.id, { [key]: val });
        if (key === 'ioMode' || key === 'modelSize') {
          if (this.currentNode && this.currentState) {
            this.currentNode = { ...this.currentNode, params: { ...this.currentNode.params, [key]: val } };
            this.renderedKey = '';
            this.render(this.currentNode, this.currentState, this.currentPeeking, this.currentWire);
          }
        }
      });
    }

    for (const btn of this.container.querySelectorAll<HTMLButtonElement>('[data-src-kind]')) {
      btn.addEventListener('click', () => {
        this.callbacks.onSelectSource(btn.dataset.srcKind as SourceKind);
      });
    }

    for (const btn of this.container.querySelectorAll<HTMLButtonElement>('[data-view-mode]')) {
      btn.addEventListener('click', () => {
        const mode = btn.dataset.viewMode as ViewMode;
        for (const b of this.container.querySelectorAll<HTMLButtonElement>('[data-view-mode]')) {
          b.classList.toggle('active', b === btn);
        }
        this.callbacks.onUpdateParams(node.id, { viewMode: mode });
      });
    }

    this.container.querySelector('[data-action="pick-video"]')?.addEventListener('click', () => {
      this.callbacks.onPickVideoFile();
    });
    this.container.querySelector('[data-action="toggle-pause"]')?.addEventListener('click', () => {
      this.callbacks.onTogglePause();
    });
    this.container.querySelector('[data-action="load-depth"]')?.addEventListener('click', () => {
      const sel = this.container.querySelector<HTMLSelectElement>('select[data-param="modelUrl"]');
      this.callbacks.onLoadDepthUrl(sel?.value ?? DEPTH_PRESETS[0].url);
    });
    this.container.querySelector('[data-action="load-local-depth"]')?.addEventListener('click', () => {
      this.callbacks.onPickLocalDepthOnnx();
    });
    this.container.querySelector('[data-action="load-mask"]')?.addEventListener('click', () => {
      this.callbacks.onLoadMask();
    });
    this.container.querySelector('[data-action="load-pose"]')?.addEventListener('click', () => {
      this.callbacks.onLoadPose();
    });
    this.container.querySelector('[data-action="load-detect"]')?.addEventListener('click', () => {
      const sel = this.container.querySelector<HTMLSelectElement>('select[data-param="modelUrl"]');
      this.callbacks.onLoadDetectUrl(sel?.value ?? YOLOV8N_URL);
    });
  }

  private syncNodeValues(node: PatchNode, state: InspectorModelState, isPeeking: boolean): void {
    const peekBtn = this.container.querySelector<HTMLButtonElement>('[data-action="peek"]');
    if (peekBtn) {
      peekBtn.classList.toggle('active', isPeeking);
      peekBtn.textContent = isPeeking ? 'Peeking' : 'Peek';
    }
    this.updateStatus(state);
    if (node.kind === 'outputStage') {
      const mode = getParam<string>(node, 'viewMode', 'refract');
      for (const b of this.container.querySelectorAll<HTMLButtonElement>('[data-view-mode]')) {
        b.classList.toggle('active', b.dataset.viewMode === mode);
      }
    } else if (node.kind === 'depthModel') {
      const modelSize = getParam<number>(node, 'modelSize', 252);
      const sizeSel = this.container.querySelector<HTMLSelectElement>('select[data-param="modelSize"]');
      if (sizeSel && document.activeElement !== sizeSel && sizeSel.value !== String(modelSize)) {
        sizeSel.value = String(modelSize);
      }
      const tokens = Math.round((modelSize / 14) ** 2);
      const tokEl = this.container.querySelector<HTMLElement>('[data-val="vitTokens"]');
      if (tokEl) tokEl.textContent = String(tokens);
      const flopEl = this.container.querySelector<HTMLElement>('[data-val="vitFlops"]');
      if (flopEl) flopEl.textContent = `${((tokens * tokens) / 1000).toFixed(0)}k`;
    }
  }
}
