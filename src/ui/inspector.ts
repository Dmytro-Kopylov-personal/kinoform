import { NODE_CATALOG, PORT_COLORS, type NodeKind, type PatchNode } from '../graph/schema';
import { NODE_TECH_DOCS, type WireXRayInfo } from '../labs/curriculum';
import { YOLOV8N_URL, YOLO11N_URL, type DetectedBox } from '../ml/detectWorkerClient';
import { DEFAULT_CUSTOM_WGSL } from '../shaders/customWgslTemplate';
import type { WebCodecsStepInfo } from '../media/webcodecsPlayer';
import type {
  CustomWgslDiagnostic,
  IoMode,
  Mp4RecorderStatus,
  SourceKind,
  ViewMode,
} from '../types';

export interface InspectorModelState {
  sourceKind: SourceKind;
  paused: boolean;
  webcodecsStep: WebCodecsStepInfo;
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
  audioActive: boolean;
  recorderStatus: Mp4RecorderStatus;
  signalValues: Record<string, number>;
  customWgslErrors: Record<string, CustomWgslDiagnostic[]>;
  nodeGpuMs: Record<string, number>;
  poolTexturesActive: number;
  poolVramBytes: number;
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
  onToggleBypass: (nodeId: string) => void;
  onStepFrame: (delta: number) => void;
  onDisconnectEdge: (edgeId: string) => void;
  onToggleAudioMic: () => void;
  onStartMp4: (codec: string, bitrateMbps: number, fps: number) => void;
  onStopMp4: () => void;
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
  private wgslDebounceTimer = 0;

  constructor(container: HTMLElement, callbacks: InspectorCallbacks) {
    this.container = container;
    this.callbacks = callbacks;
  }

  /** Updates cached node params without tearing down DOM or stealing focus from live editors. */
  syncCurrentNode(node: PatchNode | null): void {
    if (this.currentNode && node && this.currentNode.id === node.id) {
      this.currentNode = node;
    }
  }

  private clearWgslDebounce(): void {
    if (this.wgslDebounceTimer !== 0) {
      window.clearTimeout(this.wgslDebounceTimer);
      this.wgslDebounceTimer = 0;
    }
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
        this.clearWgslDebounce();
        this.renderedKey = key;
        this.renderWireXRay(wireXRay);
      }
      return;
    }

    if (!node) {
      const key = 'empty';
      if (this.renderedKey !== key) {
        this.clearWgslDebounce();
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

    const wcEl = this.container.querySelector<HTMLElement>('[data-webcodecs-step]');
    if (wcEl) {
      const wc = state.webcodecsStep;
      if (wc.totalFrames > 0) {
        const tag = wc.active ? (wc.isKey ? 'IDR' : 'DELTA') : 'INDEXED';
        wcEl.textContent = `WebCodecs · #${wc.frameIndex + 1}/${wc.totalFrames} · ${tag} · ${(wc.ptsUs / 1000).toFixed(1)} ms · ${wc.codec}${wc.faststart ? ' · +faststart' : ''}`;
      } else {
        wcEl.textContent =
          state.sourceKind === 'file'
            ? 'Drop an H.264/VP9/AV1 .mp4 for frame-accurate ← / → stepping'
            : 'Load an .mp4 file to enable WebCodecs ← / → stepping';
      }
    }
    const stepBtns = this.container.querySelectorAll<HTMLButtonElement>('[data-step-delta]');
    for (const b of stepBtns) {
      b.disabled = state.webcodecsStep.totalFrames === 0;
    }

    const audioBtn = this.container.querySelector<HTMLButtonElement>('[data-action="toggle-audio-mic"]');
    if (audioBtn) {
      audioBtn.textContent = state.audioActive ? 'Stop Mic FFT' : 'Enable Mic FFT';
      audioBtn.classList.toggle('active', state.audioActive);
    }

    if (this.currentNode?.kind === 'signalExtractor') {
      const val = state.signalValues[this.currentNode.id];
      const readout = this.container.querySelector<HTMLElement>('[data-signal-live]');
      const bar = this.container.querySelector<HTMLElement>('[data-signal-bar]');
      if (readout && val !== undefined) {
        readout.textContent = val.toFixed(3);
      }
      if (bar && val !== undefined) {
        const minOut = getParam<number>(this.currentNode, 'minOut', 0);
        const maxOut = getParam<number>(this.currentNode, 'maxOut', 1);
        const span = Math.max(0.001, maxOut - minOut);
        const pct = Math.max(0, Math.min(100, ((val - minOut) / span) * 100));
        bar.style.width = `${pct.toFixed(1)}%`;
      }
    }

    if (this.currentNode?.kind === 'customWgsl') {
      const diagBox = this.container.querySelector<HTMLElement>('[data-wgsl-diag]');
      if (diagBox) {
        const errs = state.customWgslErrors[this.currentNode.id] ?? [];
        if (errs.length === 0) {
          diagBox.className = 'wgsl-diag is-ok';
          diagBox.textContent = 'Compiled OK · Live on GPU';
        } else {
          diagBox.className = 'wgsl-diag is-err';
          diagBox.textContent = errs
            .map((e) => `L${e.line}:${e.column} [${e.severity}] ${e.message}`)
            .join('\n');
        }
      }
    }

    if (this.currentNode?.kind === 'mp4Export') {
      const rec = state.recorderStatus;
      const recStatus = this.container.querySelector<HTMLElement>('[data-mp4-status]');
      const btnStart = this.container.querySelector<HTMLButtonElement>('[data-action="mp4-start"]');
      const btnStop = this.container.querySelector<HTMLButtonElement>('[data-action="mp4-stop"]');
      if (recStatus) {
        if (rec.state === 'recording') {
          recStatus.textContent = `REC · ${rec.framesEncoded} frames · ${rec.durationSec.toFixed(1)}s · ${(rec.estimatedBytes / 1024).toFixed(0)} KB (${rec.codec})`;
        } else if (rec.state === 'finalizing') {
          recStatus.textContent = 'Flushing VideoEncoder & muxing +faststart MP4...';
        } else if (rec.state === 'unsupported' || rec.state === 'error') {
          recStatus.textContent = rec.errorMessage ?? 'VideoEncoder error';
        } else {
          recStatus.textContent = `Ready · Hardware WebCodecs VideoEncoder (${rec.codec})`;
        }
      }
      if (btnStart) btnStart.disabled = rec.state === 'recording' || rec.state === 'finalizing' || rec.state === 'unsupported';
      if (btnStop) btnStop.disabled = rec.state !== 'recording';
    }
  }

  private renderWireXRay(wire: WireXRayInfo): void {
    const color = PORT_COLORS[wire.portType as keyof typeof PORT_COLORS] ?? '#1f5673';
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

    const canBypass =
      node.kind !== 'videoSource' && node.kind !== 'outputStage' && node.kind !== 'mp4Export';
    const bypassBtnHtml = canBypass
      ? `<button type="button" class="peek-toggle-btn ${node.bypassed ? 'active' : ''}" data-action="bypass" title="Bypass node (B)">${node.bypassed ? 'Bypassed' : 'Bypass'}</button>`
      : '';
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
          <div class="insp-head-actions">${bypassBtnHtml}${peekBtnHtml}</div>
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
    this.container.querySelector('[data-action="bypass"]')?.addEventListener('click', () => {
      this.callbacks.onToggleBypass(node.id);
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
          <div class="btn-row">
            <button type="button" data-step-delta="-1" ${state.webcodecsStep.totalFrames === 0 ? 'disabled' : ''}>← Step -1</button>
            <button type="button" data-step-delta="1" ${state.webcodecsStep.totalFrames === 0 ? 'disabled' : ''}>Step +1 →</button>
          </div>
          <div class="status-line mono-accent" data-webcodecs-step>${escapeHtml(
            state.webcodecsStep.totalFrames > 0
              ? `WebCodecs · #${state.webcodecsStep.frameIndex + 1}/${state.webcodecsStep.totalFrames} · ${state.webcodecsStep.active ? (state.webcodecsStep.isKey ? 'IDR' : 'DELTA') : 'INDEXED'} · ${(state.webcodecsStep.ptsUs / 1000).toFixed(1)} ms · ${state.webcodecsStep.codec}`
              : 'Drop an .mp4 file for frame-accurate WebCodecs ← / → stepping',
          )}</div>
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
        const modTarget = getParam<string>(node, 'modTarget', 'decay');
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
          <label class="control">
            <span>Scalar Mod Target</span>
            <select data-param="modTarget">
              <option value="decay" ${modTarget === 'decay' ? 'selected' : ''}>Trail Persistence (decay)</option>
              <option value="none" ${modTarget === 'none' ? 'selected' : ''}>None</option>
            </select>
          </label>
        `;
      }

      case 'shaderEffect': {
        const effect = getParam<string>(node, 'effect', 'refract');
        const strength = getParam<number>(node, 'strength', 0.75);
        const paramA = getParam<number>(node, 'paramA', 0.45);
        const paramB = getParam<number>(node, 'paramB', 0.35);
        const modTarget = getParam<string>(node, 'modTarget', 'strength');
        const effects: ReadonlyArray<[string, string]> = [
          ['refract', 'Refract (Phase Lens)'],
          ['chromatic', 'Chromatic Dispersion'],
          ['dof', 'Depth of Field (Bokeh)'],
          ['sobel', 'Sobel Ink Edges'],
          ['kawase', 'Kawase Bloom / Diffusion'],
          ['dither', 'Bayer 4×4 Print Dither'],
          ['normalMap', 'Depth Normal Relief'],
          ['filmGrade', 'Archival Film Grade'],
        ];
        return `
          <label class="control">
            <span>Shader Pass Mode</span>
            <select data-param="effect">
              ${effects.map(([k, lbl]) => `<option value="${k}" ${k === effect ? 'selected' : ''}>${lbl}</option>`).join('')}
            </select>
          </label>
          <label class="control">
            <span>Strength</span>
            <span class="val" data-val="strength">${strength.toFixed(2)}</span>
            <input type="range" data-param="strength" min="0" max="2" step="0.02" value="${strength}" />
          </label>
          <label class="control">
            <span>Param A (Focus / Dispersion / Threshold)</span>
            <span class="val" data-val="paramA">${paramA.toFixed(2)}</span>
            <input type="range" data-param="paramA" min="0" max="1" step="0.01" value="${paramA}" />
          </label>
          <label class="control">
            <span>Param B (Flow / Paper / Grain)</span>
            <span class="val" data-val="paramB">${paramB.toFixed(2)}</span>
            <input type="range" data-param="paramB" min="0" max="1" step="0.01" value="${paramB}" />
          </label>
          <label class="control">
            <span>Scalar Mod Target</span>
            <select data-param="modTarget">
              <option value="strength" ${modTarget === 'strength' ? 'selected' : ''}>Strength</option>
              <option value="paramA" ${modTarget === 'paramA' ? 'selected' : ''}>Param A</option>
              <option value="paramB" ${modTarget === 'paramB' ? 'selected' : ''}>Param B</option>
            </select>
          </label>
        `;
      }

      case 'blendCompositor': {
        const blendMode = getParam<string>(node, 'blendMode', 'screen');
        const mix = getParam<number>(node, 'mix', 0.7);
        const depthSplit = getParam<number>(node, 'depthSplit', 0.5);
        const modTarget = getParam<string>(node, 'modTarget', 'mix');
        const modes: ReadonlyArray<[string, string]> = [
          ['over', 'Over (Linear Mix)'],
          ['add', 'Add (HDR Luminous)'],
          ['screen', 'Screen (Optical)'],
          ['multiply', 'Multiply (Filter)'],
          ['difference', 'Difference (A/B Delta)'],
          ['depthMerge', 'Depth Z-Merge'],
        ];
        return `
          <label class="control">
            <span>Blend Operator</span>
            <select data-param="blendMode">
              ${modes.map(([k, lbl]) => `<option value="${k}" ${k === blendMode ? 'selected' : ''}>${lbl}</option>`).join('')}
            </select>
          </label>
          <label class="control">
            <span>Mix Amount</span>
            <span class="val" data-val="mix">${mix.toFixed(2)}</span>
            <input type="range" data-param="mix" min="0" max="1" step="0.01" value="${mix}" />
          </label>
          <label class="control">
            <span>Depth Split Plane</span>
            <span class="val" data-val="depthSplit">${depthSplit.toFixed(2)}</span>
            <input type="range" data-param="depthSplit" min="0.05" max="0.95" step="0.01" value="${depthSplit}" />
          </label>
          <label class="control">
            <span>Scalar Mod Target</span>
            <select data-param="modTarget">
              <option value="mix" ${modTarget === 'mix' ? 'selected' : ''}>Mix Amount</option>
              <option value="depthSplit" ${modTarget === 'depthSplit' ? 'selected' : ''}>Depth Split Plane</option>
            </select>
          </label>
        `;
      }

      case 'fieldRemap': {
        const lo = getParam<number>(node, 'lo', 0.08);
        const hi = getParam<number>(node, 'hi', 0.92);
        const gamma = getParam<number>(node, 'gamma', 1.0);
        const posterize = getParam<number>(node, 'posterize', 0);
        const invert = getParam<boolean>(node, 'invert', false);
        const modTarget = getParam<string>(node, 'modTarget', 'gamma');
        return `
          <label class="control">
            <span>Window Low</span>
            <span class="val" data-val="lo">${lo.toFixed(2)}</span>
            <input type="range" data-param="lo" min="0" max="0.9" step="0.01" value="${lo}" />
          </label>
          <label class="control">
            <span>Window High</span>
            <span class="val" data-val="hi">${hi.toFixed(2)}</span>
            <input type="range" data-param="hi" min="0.1" max="1" step="0.01" value="${hi}" />
          </label>
          <label class="control">
            <span>Gamma Curve</span>
            <span class="val" data-val="gamma">${gamma.toFixed(2)}</span>
            <input type="range" data-param="gamma" min="0.2" max="2.8" step="0.05" value="${gamma}" />
          </label>
          <label class="control">
            <span>Posterize Bands (0 = smooth)</span>
            <span class="val" data-val="posterize">${posterize}</span>
            <input type="range" data-param="posterize" min="0" max="16" step="1" value="${posterize}" />
          </label>
          <label class="control-check">
            <input type="checkbox" data-check="invert" ${invert ? 'checked' : ''} />
            <span>Invert Depth Field</span>
          </label>
          <label class="control">
            <span>Scalar Mod Target</span>
            <select data-param="modTarget">
              <option value="gamma" ${modTarget === 'gamma' ? 'selected' : ''}>Gamma</option>
              <option value="lo" ${modTarget === 'lo' ? 'selected' : ''}>Window Low</option>
              <option value="hi" ${modTarget === 'hi' ? 'selected' : ''}>Window High</option>
            </select>
          </label>
        `;
      }

      case 'customWgsl': {
        const u0 = getParam<number>(node, 'u0', 0.65);
        const u1 = getParam<number>(node, 'u1', 0.45);
        const u2 = getParam<number>(node, 'u2', 0.35);
        const u3 = getParam<number>(node, 'u3', 0.4);
        const modTarget = getParam<string>(node, 'modTarget', 'u0');
        const code = getParam<string>(node, 'code', DEFAULT_CUSTOM_WGSL);
        const errs = state.customWgslErrors[node.id] ?? [];
        const diagText =
          errs.length === 0
            ? 'Compiled OK · Live on GPU'
            : errs.map((e) => `L${e.line}:${e.column} [${e.severity}] ${e.message}`).join('\n');
        return `
          <div class="wgsl-editor-head">
            <span>Live WGSL · <code>fn shade(uv)</code></span>
            <div class="btn-row">
              <button type="button" class="primary" data-action="wgsl-compile">Compile</button>
              <button type="button" data-action="wgsl-reset">Reset</button>
            </div>
          </div>
          <textarea class="wgsl-editor" data-wgsl-code spellcheck="false" rows="11">${escapeHtml(code)}</textarea>
          <pre class="wgsl-diag ${errs.length === 0 ? 'is-ok' : 'is-err'}" data-wgsl-diag>${escapeHtml(diagText)}</pre>
          <label class="control"><span>u.p.x (u0)</span><span class="val" data-val="u0">${u0.toFixed(2)}</span><input type="range" data-param="u0" min="0" max="2" step="0.02" value="${u0}" /></label>
          <label class="control"><span>u.p.y (u1)</span><span class="val" data-val="u1">${u1.toFixed(2)}</span><input type="range" data-param="u1" min="0" max="2" step="0.02" value="${u1}" /></label>
          <label class="control"><span>u.p.z (u2)</span><span class="val" data-val="u2">${u2.toFixed(2)}</span><input type="range" data-param="u2" min="0" max="2" step="0.02" value="${u2}" /></label>
          <label class="control"><span>u.p.w (u3)</span><span class="val" data-val="u3">${u3.toFixed(2)}</span><input type="range" data-param="u3" min="0" max="2" step="0.02" value="${u3}" /></label>
          <label class="control">
            <span>Scalar Mod Target</span>
            <select data-param="modTarget">
              <option value="u0" ${modTarget === 'u0' ? 'selected' : ''}>u0 (u.p.x)</option>
              <option value="u1" ${modTarget === 'u1' ? 'selected' : ''}>u1 (u.p.y)</option>
              <option value="u2" ${modTarget === 'u2' ? 'selected' : ''}>u2 (u.p.z)</option>
              <option value="u3" ${modTarget === 'u3' ? 'selected' : ''}>u3 (u.p.w)</option>
            </select>
          </label>
        `;
      }

      case 'particleSim': {
        const turbulence = getParam<number>(node, 'turbulence', 0.55);
        const flowForce = getParam<number>(node, 'flowForce', 1.15);
        const decay = getParam<number>(node, 'decay', 0.91);
        const pointSize = getParam<number>(node, 'pointSize', 1.5);
        const modTarget = getParam<string>(node, 'modTarget', 'turbulence');
        return `
          <label class="control"><span>Curl Turbulence</span><span class="val" data-val="turbulence">${turbulence.toFixed(2)}</span><input type="range" data-param="turbulence" min="0" max="2.5" step="0.05" value="${turbulence}" /></label>
          <label class="control"><span>Flow / Pose Force</span><span class="val" data-val="flowForce">${flowForce.toFixed(2)}</span><input type="range" data-param="flowForce" min="0" max="3" step="0.05" value="${flowForce}" /></label>
          <label class="control"><span>Trail Decay</span><span class="val" data-val="decay">${decay.toFixed(2)}</span><input type="range" data-param="decay" min="0.7" max="0.98" step="0.01" value="${decay}" /></label>
          <label class="control"><span>Particle Radius (px)</span><span class="val" data-val="pointSize">${pointSize.toFixed(2)}</span><input type="range" data-param="pointSize" min="0.6" max="3.5" step="0.1" value="${pointSize}" /></label>
          <label class="control">
            <span>Scalar Mod Target</span>
            <select data-param="modTarget">
              <option value="turbulence" ${modTarget === 'turbulence' ? 'selected' : ''}>Curl Turbulence</option>
              <option value="flowForce" ${modTarget === 'flowForce' ? 'selected' : ''}>Flow Force</option>
              <option value="pointSize" ${modTarget === 'pointSize' ? 'selected' : ''}>Particle Radius</option>
            </select>
          </label>
          <p class="hint">65,536 particles in a 2.09 MB GPU storage buffer — compute advection + additive instanced draw.</p>
        `;
      }

      case 'fluidSim': {
        const simMode = getParam<string>(node, 'simMode', 'fluid');
        const viscosity = getParam<number>(node, 'viscosity', 0.985);
        const forceGain = getParam<number>(node, 'forceGain', 1.4);
        const dyeFade = getParam<number>(node, 'dyeFade', 0.96);
        const modTarget = getParam<string>(node, 'modTarget', 'forceGain');
        return `
          <label class="control">
            <span>Simulation PDE</span>
            <select data-param="simMode">
              <option value="fluid" ${simMode === 'fluid' ? 'selected' : ''}>Navier-Stokes (Chorin 8-iter Jacobi)</option>
              <option value="reactionDiffusion" ${simMode === 'reactionDiffusion' ? 'selected' : ''}>Gray-Scott Reaction-Diffusion</option>
            </select>
          </label>
          <label class="control"><span>Velocity Persistence</span><span class="val" data-val="viscosity">${viscosity.toFixed(3)}</span><input type="range" data-param="viscosity" min="0.90" max="0.998" step="0.002" value="${viscosity}" /></label>
          <label class="control"><span>Force / Reaction Gain</span><span class="val" data-val="forceGain">${forceGain.toFixed(2)}</span><input type="range" data-param="forceGain" min="0.2" max="3" step="0.05" value="${forceGain}" /></label>
          <label class="control"><span>Dye Persistence</span><span class="val" data-val="dyeFade">${dyeFade.toFixed(2)}</span><input type="range" data-param="dyeFade" min="0.86" max="0.995" step="0.005" value="${dyeFade}" /></label>
          <label class="control">
            <span>Scalar Mod Target</span>
            <select data-param="modTarget">
              <option value="forceGain" ${modTarget === 'forceGain' ? 'selected' : ''}>Force Gain</option>
              <option value="viscosity" ${modTarget === 'viscosity' ? 'selected' : ''}>Velocity Persistence</option>
            </select>
          </label>
        `;
      }

      case 'fresnelOptics': {
        const propagation = getParam<number>(node, 'propagation', 0.55);
        const phaseDepth = getParam<number>(node, 'phaseDepth', 1.1);
        const dispersion = getParam<number>(node, 'dispersion', 0.45);
        const modTarget = getParam<string>(node, 'modTarget', 'propagation');
        return `
          <label class="control"><span>Propagation Distance (z)</span><span class="val" data-val="propagation">${propagation.toFixed(2)}</span><input type="range" data-param="propagation" min="0.05" max="1.6" step="0.02" value="${propagation}" /></label>
          <label class="control"><span>Phase Modulation (2π rad)</span><span class="val" data-val="phaseDepth">${phaseDepth.toFixed(2)}</span><input type="range" data-param="phaseDepth" min="0.1" max="2.5" step="0.05" value="${phaseDepth}" /></label>
          <label class="control"><span>Chromatic λ Dispersion</span><span class="val" data-val="dispersion">${dispersion.toFixed(2)}</span><input type="range" data-param="dispersion" min="0" max="1.5" step="0.02" value="${dispersion}" /></label>
          <label class="control">
            <span>Scalar Mod Target</span>
            <select data-param="modTarget">
              <option value="propagation" ${modTarget === 'propagation' ? 'selected' : ''}>Propagation Distance (z)</option>
              <option value="phaseDepth" ${modTarget === 'phaseDepth' ? 'selected' : ''}>Phase Modulation</option>
              <option value="dispersion" ${modTarget === 'dispersion' ? 'selected' : ''}>Chromatic Dispersion</option>
            </select>
          </label>
          <p class="hint">2-pass separable complex Fresnel chirp convolution reconstructing |U_z(x,y)|² from phase-only depth.</p>
        `;
      }

      case 'signalExtractor': {
        const signalSource = getParam<string>(node, 'signalSource', 'flowEnergy');
        const jointIndex = getParam<number>(node, 'jointIndex', 10);
        const audioBand = getParam<string>(node, 'audioBand', 'bass');
        const minOut = getParam<number>(node, 'minOut', 0.1);
        const maxOut = getParam<number>(node, 'maxOut', 1.25);
        const smoothing = getParam<number>(node, 'smoothing', 0.22);
        const lfoHz = getParam<number>(node, 'lfoHz', 0.5);
        const liveVal = state.signalValues[node.id] ?? minOut;
        const pct = Math.max(0, Math.min(100, ((liveVal - minOut) / Math.max(0.001, maxOut - minOut)) * 100));
        return `
          <div class="signal-meter-box">
            <div class="signal-meter-head">
              <span>LIVE SCALAR</span>
              <span class="mono-accent" data-signal-live>${liveVal.toFixed(3)}</span>
            </div>
            <div class="signal-meter-track"><div class="signal-meter-fill" data-signal-bar style="width:${pct.toFixed(1)}%"></div></div>
          </div>
          <label class="control">
            <span>Signal Source</span>
            <select data-param="signalSource">
              <option value="flowEnergy" ${signalSource === 'flowEnergy' ? 'selected' : ''}>GPU Flow Energy (16B Reduction)</option>
              <option value="depthCentroid" ${signalSource === 'depthCentroid' ? 'selected' : ''}>GPU Depth Nearest/Mean</option>
              <option value="poseJoint" ${signalSource === 'poseJoint' ? 'selected' : ''}>MoveNet Keypoint Velocity</option>
              <option value="boxTracker" ${signalSource === 'boxTracker' ? 'selected' : ''}>YOLO Primary Box Area</option>
              <option value="audioFft" ${signalSource === 'audioFft' ? 'selected' : ''}>Web Audio Mic FFT</option>
              <option value="lfo" ${signalSource === 'lfo' ? 'selected' : ''}>Sine LFO Oscillator</option>
            </select>
          </label>
          ${
            signalSource === 'audioFft'
              ? `
                <button type="button" class="${state.audioActive ? 'active' : 'primary'}" data-action="toggle-audio-mic">
                  ${state.audioActive ? 'Stop Mic FFT' : 'Enable Mic FFT'}
                </button>
                <label class="control">
                  <span>Frequency Band</span>
                  <select data-param="audioBand">
                    <option value="bass" ${audioBand === 'bass' ? 'selected' : ''}>Bass (20–250 Hz)</option>
                    <option value="mid" ${audioBand === 'mid' ? 'selected' : ''}>Mid (250–2000 Hz)</option>
                    <option value="treble" ${audioBand === 'treble' ? 'selected' : ''}>Treble (2–12 kHz)</option>
                  </select>
                </label>
              `
              : ''
          }
          ${
            signalSource === 'poseJoint'
              ? `
                <label class="control">
                  <span>MoveNet Joint</span>
                  <select data-param="jointIndex" data-num="true">
                    <option value="0" ${jointIndex === 0 ? 'selected' : ''}>0 · Nose</option>
                    <option value="9" ${jointIndex === 9 ? 'selected' : ''}>9 · Left Wrist</option>
                    <option value="10" ${jointIndex === 10 ? 'selected' : ''}>10 · Right Wrist</option>
                    <option value="7" ${jointIndex === 7 ? 'selected' : ''}>7 · Left Elbow</option>
                    <option value="8" ${jointIndex === 8 ? 'selected' : ''}>8 · Right Elbow</option>
                  </select>
                </label>
              `
              : ''
          }
          ${
            signalSource === 'lfo'
              ? `
                <label class="control"><span>LFO Rate (Hz)</span><span class="val" data-val="lfoHz">${lfoHz.toFixed(2)}</span><input type="range" data-param="lfoHz" min="0.05" max="4" step="0.05" value="${lfoHz}" /></label>
              `
              : ''
          }
          <label class="control"><span>Remap Min</span><span class="val" data-val="minOut">${minOut.toFixed(2)}</span><input type="range" data-param="minOut" min="0" max="2" step="0.05" value="${minOut}" /></label>
          <label class="control"><span>Remap Max</span><span class="val" data-val="maxOut">${maxOut.toFixed(2)}</span><input type="range" data-param="maxOut" min="0.1" max="3" step="0.05" value="${maxOut}" /></label>
          <label class="control"><span>EMA Smoothing</span><span class="val" data-val="smoothing">${smoothing.toFixed(2)}</span><input type="range" data-param="smoothing" min="0.04" max="0.85" step="0.02" value="${smoothing}" /></label>
        `;
      }

      case 'mp4Export': {
        const codec = getParam<string>(node, 'codec', 'avc1.640028');
        const bitrateMbps = getParam<number>(node, 'bitrateMbps', 8);
        const fps = getParam<number>(node, 'fps', 60);
        const rec = state.recorderStatus;
        return `
          <label class="control">
            <span>VideoEncoder Codec</span>
            <select data-param="codec">
              <option value="avc1.640028" ${codec === 'avc1.640028' ? 'selected' : ''}>H.264 High L4.0 (avc1.640028)</option>
              <option value="avc1.42001f" ${codec === 'avc1.42001f' ? 'selected' : ''}>H.264 Baseline L3.1 (avc1.42001f)</option>
              <option value="vp09.00.41.08" ${codec === 'vp09.00.41.08' ? 'selected' : ''}>VP9 Profile 0 (vp09.00.41.08)</option>
            </select>
          </label>
          <label class="control"><span>Target Bitrate (Mbps)</span><span class="val" data-val="bitrateMbps">${bitrateMbps.toFixed(0)}</span><input type="range" data-param="bitrateMbps" min="2" max="24" step="1" value="${bitrateMbps}" /></label>
          <label class="control"><span>Capture FPS</span><span class="val" data-val="fps">${fps}</span><input type="range" data-param="fps" min="24" max="60" step="6" value="${fps}" /></label>
          <div class="btn-row">
            <button type="button" class="primary" data-action="mp4-start" ${rec.state === 'recording' || rec.state === 'finalizing' || rec.state === 'unsupported' ? 'disabled' : ''}>Record MP4</button>
            <button type="button" data-action="mp4-stop" ${rec.state !== 'recording' ? 'disabled' : ''}>Stop &amp; Download</button>
          </div>
          <div class="status-line mono-accent" data-mp4-status>${escapeHtml(
            rec.state === 'recording'
              ? `REC · ${rec.framesEncoded} frames · ${rec.durationSec.toFixed(1)}s`
              : rec.errorMessage ?? `Ready · Hardware WebCodecs VideoEncoder (${codec})`,
          )}</div>
          <p class="hint">Encodes directly from the live WebGPU canvas and writes a +faststart ISO BMFF .mp4 (moov before mdat).</p>
        `;
      }

      case 'outputStage': {
        const viewMode = getParam<string>(node, 'viewMode', 'refract') as ViewMode;
        const intensity = getParam<number>(node, 'intensity', 0.7);
        const contactSheet = getParam<boolean>(node, 'contactSheet', false);
        const modTarget = getParam<string>(node, 'modTarget', 'intensity');
        return `
          <div class="btn-row">
            <button type="button" class="${contactSheet ? 'active' : ''}" data-action="toggle-contact-sheet">
              ${contactSheet ? 'Contact Sheet: ON (C)' : 'Contact Sheet: OFF (C)'}
            </button>
          </div>
          <div class="btn-grid">
            ${STAGE_VIEW_MODES.map(
              (m) =>
                `<button type="button" data-view-mode="${m.mode}" class="${m.mode === viewMode ? 'active' : ''}">${escapeHtml(m.label)}</button>`,
            ).join('')}
          </div>
          <label class="control">
            <span>Effect / Exposure Gain</span>
            <span class="val" data-val="intensity">${intensity.toFixed(2)}</span>
            <input type="range" data-param="intensity" min="0" max="1.5" step="0.05" value="${intensity}" />
          </label>
          <label class="control">
            <span>Scalar Mod Target</span>
            <select data-param="modTarget">
              <option value="intensity" ${modTarget === 'intensity' ? 'selected' : ''}>Effect / Exposure Gain</option>
              <option value="none" ${modTarget === 'none' ? 'selected' : ''}>None</option>
            </select>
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
          else if (key === 'posterize' || key === 'fps' || key === 'bitrateMbps') valEl.textContent = String(Math.round(num));
          else if (key === 'viscosity') valEl.textContent = num.toFixed(3);
          else valEl.textContent = num.toFixed(2);
        }
        this.callbacks.onUpdateParams(node.id, { [key]: num });
      });
    }

    for (const check of this.container.querySelectorAll<HTMLInputElement>('input[type="checkbox"][data-check]')) {
      check.addEventListener('change', () => {
        const key = check.dataset.check!;
        this.callbacks.onUpdateParams(node.id, { [key]: check.checked });
      });
    }

    for (const select of this.container.querySelectorAll<HTMLSelectElement>('select[data-param]')) {
      select.addEventListener('change', () => {
        const key = select.dataset.param!;
        const val = select.dataset.num === 'true' ? Number(select.value) : select.value;
        this.callbacks.onUpdateParams(node.id, { [key]: val });
        if (key === 'ioMode' || key === 'modelSize' || key === 'signalSource') {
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
    for (const btn of this.container.querySelectorAll<HTMLButtonElement>('[data-step-delta]')) {
      btn.addEventListener('click', () => {
        this.callbacks.onStepFrame(Number(btn.dataset.stepDelta ?? 1));
      });
    }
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

    this.container.querySelector('[data-action="toggle-audio-mic"]')?.addEventListener('click', () => {
      this.callbacks.onToggleAudioMic();
    });

    this.container.querySelector('[data-action="wgsl-compile"]')?.addEventListener('click', () => {
      const ta = this.container.querySelector<HTMLTextAreaElement>('[data-wgsl-code]');
      if (ta) this.callbacks.onUpdateParams(node.id, { code: ta.value });
    });

    this.container.querySelector('[data-action="wgsl-reset"]')?.addEventListener('click', () => {
      const ta = this.container.querySelector<HTMLTextAreaElement>('[data-wgsl-code]');
      if (ta) ta.value = DEFAULT_CUSTOM_WGSL;
      this.callbacks.onUpdateParams(node.id, { code: DEFAULT_CUSTOM_WGSL });
    });

    const wgslTa = this.container.querySelector<HTMLTextAreaElement>('[data-wgsl-code]');
    if (wgslTa) {
      this.clearWgslDebounce();
      wgslTa.addEventListener('keydown', (ev) => {
        if ((ev.metaKey || ev.ctrlKey) && ev.key === 'Enter') {
          ev.preventDefault();
          this.clearWgslDebounce();
          const activeId = this.currentNode?.id ?? node.id;
          this.callbacks.onUpdateParams(activeId, { code: wgslTa.value });
        }
      });
      wgslTa.addEventListener('input', () => {
        this.clearWgslDebounce();
        const targetId = this.currentNode?.id ?? node.id;
        this.wgslDebounceTimer = window.setTimeout(() => {
          this.wgslDebounceTimer = 0;
          if (this.currentNode?.id === targetId) {
            this.callbacks.onUpdateParams(targetId, { code: wgslTa.value });
          }
        }, 420);
      });
    }

    this.container.querySelector('[data-action="mp4-start"]')?.addEventListener('click', () => {
      const liveNode = this.currentNode ?? node;
      const codec = getParam<string>(liveNode, 'codec', 'avc1.640028');
      const bitrateMbps = getParam<number>(liveNode, 'bitrateMbps', 8);
      const fps = getParam<number>(liveNode, 'fps', 60);
      this.callbacks.onStartMp4(codec, bitrateMbps, fps);
    });

    this.container.querySelector('[data-action="mp4-stop"]')?.addEventListener('click', () => {
      this.callbacks.onStopMp4();
    });

    this.container.querySelector('[data-action="toggle-contact-sheet"]')?.addEventListener('click', () => {
      const liveNode = this.currentNode ?? node;
      const next = !getParam<boolean>(liveNode, 'contactSheet', false);
      this.callbacks.onUpdateParams(liveNode.id, { contactSheet: next });
      const btn = this.container.querySelector<HTMLButtonElement>('[data-action="toggle-contact-sheet"]');
      if (btn) {
        btn.classList.toggle('active', next);
        btn.textContent = next ? 'Contact Sheet: ON (C)' : 'Contact Sheet: OFF (C)';
      }
    });
  }

  private syncNodeValues(node: PatchNode, state: InspectorModelState, isPeeking: boolean): void {
    const peekBtn = this.container.querySelector<HTMLButtonElement>('[data-action="peek"]');
    if (peekBtn) {
      peekBtn.classList.toggle('active', isPeeking);
      peekBtn.textContent = isPeeking ? 'Peeking' : 'Peek';
    }
    const bypassBtn = this.container.querySelector<HTMLButtonElement>('[data-action="bypass"]');
    if (bypassBtn) {
      bypassBtn.classList.toggle('active', Boolean(node.bypassed));
      bypassBtn.textContent = node.bypassed ? 'Bypassed' : 'Bypass';
    }
    this.updateStatus(state);
    if (node.kind === 'outputStage') {
      const mode = getParam<string>(node, 'viewMode', 'refract');
      for (const b of this.container.querySelectorAll<HTMLButtonElement>('[data-view-mode]')) {
        b.classList.toggle('active', b.dataset.viewMode === mode);
      }
      const sheetOn = getParam<boolean>(node, 'contactSheet', false);
      const sheetBtn = this.container.querySelector<HTMLButtonElement>('[data-action="toggle-contact-sheet"]');
      if (sheetBtn) {
        sheetBtn.classList.toggle('active', sheetOn);
        sheetBtn.textContent = sheetOn ? 'Contact Sheet: ON (C)' : 'Contact Sheet: OFF (C)';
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
