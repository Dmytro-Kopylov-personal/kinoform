import {
  NODE_CATALOG,
  PORT_COLORS,
  type NodeKind,
  type NodeSpec,
  type PatchNode,
} from '../graph/schema';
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
  onTogglePeek: (nodeId: string) => void;
}

const DEPTH_MODEL_PRESETS = [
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

const DEPTH_VIT_SIZES = [224, 252, 280, 336, 392, 518] as const;
const MASK_MATTE_SIZES = [256, 320, 384, 512] as const;

const OUTPUT_VIEW_MODES: ReadonlyArray<{ mode: ViewMode; label: string; span?: boolean }> = [
  { mode: 'refract', label: '1 Refract' },
  { mode: 'contours', label: '2 Contours' },
  { mode: 'kaleido', label: '3 Kaleido' },
  { mode: 'trails', label: '8 Trails' },
  { mode: 'posefield', label: '9 PoseField' },
  { mode: 'mask', label: '0 Mask' },
  { mode: 'depth', label: '4 Depth' },
  { mode: 'flow', label: '5 Flow' },
  { mode: 'source', label: '6 Source' },
  { mode: 'split', label: '7 Split', span: true },
];

const LANE_LABEL: Record<NodeSpec['lane'], string> = {
  source: 'SOURCE',
  fast: 'FAST 120Hz',
  slow: 'SLOW WORKER',
  sink: 'STAGE',
};

function resolveParamKey(
  node: PatchNode,
  spec: NodeSpec,
  candidates: readonly string[],
): string {
  for (const key of candidates) {
    if (key in node.params || key in spec.defaultParams) {
      return key;
    }
  }
  return candidates[0];
}

function getNumParam(
  node: PatchNode,
  spec: NodeSpec,
  key: string,
  fallback: number,
): number {
  const raw = node.params[key] ?? spec.defaultParams[key];
  if (typeof raw === 'number' && Number.isFinite(raw)) return raw;
  if (typeof raw === 'string') {
    const parsed = Number(raw);
    if (Number.isFinite(parsed)) return parsed;
  }
  return fallback;
}

function getStrParam(
  node: PatchNode,
  spec: NodeSpec,
  key: string,
  fallback: string,
): string {
  const raw = node.params[key] ?? spec.defaultParams[key];
  if (typeof raw === 'string' && raw.length > 0) return raw;
  return fallback;
}

function formatCadence(n: number): string {
  return n <= 1 ? 'Every frame' : `Every ${n} frames`;
}

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

interface SliderBinding {
  key: string;
  input: HTMLInputElement;
  valueEl: HTMLElement;
  format: (v: number) => string;
}

interface SelectBinding {
  key: string;
  select: HTMLSelectElement;
  numeric: boolean;
  onSync?: (val: string) => void;
}

interface LiveRefs {
  peekBtn?: HTMLButtonElement;
  sourceBtns?: Partial<Record<SourceKind, HTMLButtonElement>>;
  pauseBtn?: HTMLButtonElement;
  depthLoadBtn?: HTMLButtonElement;
  depthLocalBtn?: HTMLButtonElement;
  depthStatusEl?: HTMLElement;
  depthPillEl?: HTMLElement;
  maskLoadBtn?: HTMLButtonElement;
  maskStatusEl?: HTMLElement;
  maskPillEl?: HTMLElement;
  poseLoadBtn?: HTMLButtonElement;
  poseStatusEl?: HTMLElement;
  posePillEl?: HTMLElement;
  viewBtns?: Map<ViewMode, HTMLButtonElement>;
  viewModeKey?: string;
  ioNoteEl?: HTMLElement;
  sliders: SliderBinding[];
  selects: SelectBinding[];
}

export class NodeInspector {
  private readonly container: HTMLElement;
  private readonly callbacks: InspectorCallbacks;
  private renderedNodeId: string | null = null;
  private renderedKind: NodeKind | 'empty' | null = null;
  private selectedDepthUrl: string = DEPTH_MODEL_PRESETS[0].url;
  private refs: LiveRefs = { sliders: [], selects: [] };

  constructor(container: HTMLElement, callbacks: InspectorCallbacks) {
    this.container = container;
    this.callbacks = callbacks;
  }

  render(node: PatchNode | null, state: InspectorModelState, isPeeking: boolean): void {
    const nextId = node ? node.id : null;
    const nextKind: NodeKind | 'empty' = node ? node.kind : 'empty';

    if (nextId !== this.renderedNodeId || nextKind !== this.renderedKind) {
      this.renderedNodeId = nextId;
      this.renderedKind = nextKind;
      this.refs = { sliders: [], selects: [] };
      this.container.replaceChildren();

      if (!node) {
        this.buildEmptyState(state);
      } else {
        this.buildNodeInspector(node, state, isPeeking);
      }
      return;
    }

    // Same node (or empty state) is already mounted: patch in place so active sliders keep focus.
    this.updateStatus(state);

    if (node) {
      const spec = NODE_CATALOG[node.kind];
      this.syncPeekState(isPeeking);
      this.syncNodeValues(node, spec);
    }
  }

  updateStatus(state: InspectorModelState): void {
    const { refs } = this;

    if (refs.sourceBtns) {
      for (const kind of ['synth', 'webcam', 'file'] as const) {
        refs.sourceBtns[kind]?.classList.toggle('active', state.sourceKind === kind);
      }
    }

    if (refs.pauseBtn) {
      refs.pauseBtn.textContent = state.paused ? 'Resume Playback' : 'Pause Playback';
      refs.pauseBtn.classList.toggle('active', state.paused);
    }

    if (refs.depthLoadBtn) {
      refs.depthLoadBtn.disabled = state.depthLoading;
      refs.depthLoadBtn.textContent = state.depthLoading
        ? 'Loading Depth...'
        : state.depthReady
          ? 'Reload Depth'
          : 'Load Depth';
    }
    if (refs.depthLocalBtn) {
      refs.depthLocalBtn.disabled = state.depthLoading;
    }
    if (refs.depthStatusEl) {
      refs.depthStatusEl.textContent = state.depthStatus;
    }
    if (refs.depthPillEl) {
      this.applyModelPill(refs.depthPillEl, state.depthReady, state.depthLoading);
    }

    if (refs.maskLoadBtn) {
      refs.maskLoadBtn.disabled = state.maskLoading;
      refs.maskLoadBtn.textContent = state.maskLoading
        ? 'Loading MODNet...'
        : state.maskReady
          ? 'Reload MODNet'
          : 'Load MODNet';
    }
    if (refs.maskStatusEl) {
      refs.maskStatusEl.textContent = state.maskStatus;
    }
    if (refs.maskPillEl) {
      this.applyModelPill(refs.maskPillEl, state.maskReady, state.maskLoading);
    }

    if (refs.poseLoadBtn) {
      refs.poseLoadBtn.disabled = state.poseLoading;
      refs.poseLoadBtn.textContent = state.poseLoading
        ? 'Loading MoveNet...'
        : state.poseReady
          ? 'Reload MoveNet'
          : 'Load MoveNet';
    }
    if (refs.poseStatusEl) {
      refs.poseStatusEl.textContent = state.poseStatus;
    }
    if (refs.posePillEl) {
      this.applyModelPill(refs.posePillEl, state.poseReady, state.poseLoading);
    }
  }

  private applyModelPill(pill: HTMLElement, ready: boolean, loading: boolean): void {
    pill.classList.toggle('live', ready && !loading);
    pill.classList.toggle('loading', loading);
    pill.textContent = loading ? 'LOADING' : ready ? 'LIVE' : 'IDLE';
  }

  private syncPeekState(isPeeking: boolean): void {
    const btn = this.refs.peekBtn;
    if (!btn) return;
    btn.classList.toggle('peeking', isPeeking);
    btn.classList.toggle('active', isPeeking);
    btn.textContent = isPeeking ? 'Peeking Field' : 'Peek Field';
    btn.setAttribute('aria-pressed', String(isPeeking));
  }

  private syncNodeValues(node: PatchNode, spec: NodeSpec): void {
    for (const s of this.refs.sliders) {
      if (document.activeElement === s.input) continue;
      const val = getNumParam(node, spec, s.key, Number(s.input.value));
      s.input.value = String(val);
      s.valueEl.textContent = s.format(val);
    }

    for (const sel of this.refs.selects) {
      if (document.activeElement === sel.select) continue;
      const val = sel.numeric
        ? String(getNumParam(node, spec, sel.key, Number(sel.select.value)))
        : getStrParam(node, spec, sel.key, sel.select.value);
      if (sel.select.value !== val) {
        sel.select.value = val;
      }
      sel.onSync?.(val);
    }

    if (this.refs.viewBtns && this.refs.viewModeKey) {
      const currentView = getStrParam(node, spec, this.refs.viewModeKey, 'refract') as ViewMode;
      for (const [mode, btn] of this.refs.viewBtns) {
        btn.classList.toggle('active', mode === currentView);
      }
    }
  }

  private buildEmptyState(state: InspectorModelState): void {
    const wrap = el('div', 'insp-empty');

    const header = el('div', 'insp-empty-head');
    header.append(
      el('h2', 'insp-section-title', 'Node Inspector'),
      el('span', 'insp-lane lane-idle', 'NO SELECTION'),
    );
    wrap.append(header);

    wrap.append(
      el(
        'p',
        'insp-empty-copy',
        'Select a node on the patch canvas to inspect its parameters, load its ONNX model, or solo its GPU field.',
      ),
    );

    const quickSection = el('div', 'insp-section');
    quickSection.append(el('h3', 'insp-section-title', 'Quick Load Models'));

    // Depth quick-load card
    const depthCard = el('div', 'insp-model-card');
    const depthTop = el('div', 'insp-model-top');
    const depthLabel = el('span', 'insp-port-tag', 'DepthField');
    depthLabel.style.setProperty('--port-color', PORT_COLORS.DepthField);
    const depthPill = el('span', 'insp-status-pill');
    const depthBtn = el('button', 'primary', 'Load Depth');
    depthBtn.type = 'button';
    depthBtn.addEventListener('click', () => {
      this.callbacks.onLoadDepthUrl(this.selectedDepthUrl);
    });
    depthTop.append(depthLabel, depthPill, depthBtn);
    const depthStatus = el('div', 'status-line');
    depthCard.append(depthTop, depthStatus);

    this.refs.depthLoadBtn = depthBtn;
    this.refs.depthPillEl = depthPill;
    this.refs.depthStatusEl = depthStatus;

    // Mask quick-load card
    const maskCard = el('div', 'insp-model-card');
    const maskTop = el('div', 'insp-model-top');
    const maskLabel = el('span', 'insp-port-tag', 'MaskField');
    maskLabel.style.setProperty('--port-color', PORT_COLORS.MaskField);
    const maskPill = el('span', 'insp-status-pill');
    const maskBtn = el('button', 'primary', 'Load MODNet');
    maskBtn.type = 'button';
    maskBtn.addEventListener('click', () => this.callbacks.onLoadMask());
    maskTop.append(maskLabel, maskPill, maskBtn);
    const maskStatus = el('div', 'status-line');
    maskCard.append(maskTop, maskStatus);

    this.refs.maskLoadBtn = maskBtn;
    this.refs.maskPillEl = maskPill;
    this.refs.maskStatusEl = maskStatus;

    // Pose quick-load card
    const poseCard = el('div', 'insp-model-card');
    const poseTop = el('div', 'insp-model-top');
    const poseLabel = el('span', 'insp-port-tag', 'PointBuffer');
    poseLabel.style.setProperty('--port-color', PORT_COLORS.PointBuffer);
    const posePill = el('span', 'insp-status-pill');
    const poseBtn = el('button', 'primary', 'Load MoveNet');
    poseBtn.type = 'button';
    poseBtn.addEventListener('click', () => this.callbacks.onLoadPose());
    poseTop.append(poseLabel, posePill, poseBtn);
    const poseStatus = el('div', 'status-line');
    poseCard.append(poseTop, poseStatus);

    this.refs.poseLoadBtn = poseBtn;
    this.refs.posePillEl = posePill;
    this.refs.poseStatusEl = poseStatus;

    quickSection.append(depthCard, maskCard, poseCard);
    wrap.append(quickSection);

    wrap.append(
      el(
        'div',
        'hint',
        'Shortcuts: Tab toggles patcher · H toggles sidebar · Space pauses video · Keys 1–0 switch views.',
      ),
    );

    this.container.append(wrap);
    this.updateStatus(state);
  }

  private buildNodeInspector(
    node: PatchNode,
    state: InspectorModelState,
    isPeeking: boolean,
  ): void {
    const spec = NODE_CATALOG[node.kind];
    const root = el('div', 'insp-node');

    // Header
    const header = el('div', 'insp-header');
    const titleRow = el('div', 'insp-title-row');
    titleRow.append(
      el('h2', 'insp-title', spec.title),
      el('span', `insp-lane lane-${spec.lane}`, LANE_LABEL[spec.lane]),
    );
    header.append(titleRow);

    header.append(el('p', 'insp-desc', spec.description));

    // Port chips + optional Peek Field button
    const metaRow = el('div', 'insp-meta-row');
    const portsStrip = el('div', 'insp-ports-strip');
    for (const out of spec.outputs) {
      const chip = el('span', 'insp-port-chip', out.type);
      chip.style.setProperty('--port-color', PORT_COLORS[out.type]);
      portsStrip.append(chip);
    }
    if (spec.outputs.length === 0 && spec.inputs.length > 0) {
      const chip = el('span', 'insp-port-chip', `${spec.inputs.length} inputs`);
      chip.style.setProperty('--port-color', '#22d3ee');
      portsStrip.append(chip);
    }
    metaRow.append(portsStrip);

    if (spec.peekView) {
      const peekBtn = el('button', 'insp-peek-btn', 'Peek Field');
      peekBtn.type = 'button';
      peekBtn.title = `Solo ${spec.title} GPU output on stage`;
      peekBtn.addEventListener('click', () => this.callbacks.onTogglePeek(node.id));
      this.refs.peekBtn = peekBtn;
      metaRow.append(peekBtn);
    }

    header.append(metaRow);
    root.append(header);

    // Node-specific control section
    const body = el('div', 'insp-section');
    this.buildKindControls(body, node, spec);
    root.append(body);

    this.container.append(root);
    this.syncPeekState(isPeeking);
    this.updateStatus(state);
  }

  private buildKindControls(body: HTMLElement, node: PatchNode, spec: NodeSpec): void {
    switch (node.kind) {
      case 'videoSource':
        this.buildVideoSourceControls(body);
        break;
      case 'opticalFlow':
        this.buildOpticalFlowControls(body, node, spec);
        break;
      case 'depthModel':
        this.buildDepthControls(body, node, spec);
        break;
      case 'maskModel':
        this.buildMaskControls(body, node, spec);
        break;
      case 'poseModel':
        this.buildPoseControls(body, node, spec);
        break;
      case 'feedbackTrail':
        this.buildFeedbackTrailControls(body, node, spec);
        break;
      case 'outputStage':
        this.buildOutputStageControls(body, node, spec);
        break;
      default: {
        const exhaustive: never = node.kind;
        throw new Error(`Unhandled node kind: ${String(exhaustive)}`);
      }
    }
  }

  private buildVideoSourceControls(body: HTMLElement): void {
    body.append(el('h3', 'insp-section-title', 'Input Stream'));

    const row = el('div', 'btn-row');
    const btnSynth = el('button', undefined, 'Synth');
    btnSynth.type = 'button';
    btnSynth.addEventListener('click', () => this.callbacks.onSelectSource('synth'));

    const btnWebcam = el('button', undefined, 'Webcam');
    btnWebcam.type = 'button';
    btnWebcam.addEventListener('click', () => this.callbacks.onSelectSource('webcam'));

    const btnFile = el('button', undefined, 'Load Video');
    btnFile.type = 'button';
    btnFile.addEventListener('click', () => this.callbacks.onPickVideoFile());

    row.append(btnSynth, btnWebcam, btnFile);
    body.append(row);

    const pauseBtn = el('button', 'insp-full-btn', 'Pause Playback');
    pauseBtn.type = 'button';
    pauseBtn.addEventListener('click', () => this.callbacks.onTogglePause());
    body.append(pauseBtn);

    body.append(
      el('div', 'hint', 'Drag and drop MP4/WebM anywhere on the stage, or press Space to pause.'),
    );

    this.refs.sourceBtns = { synth: btnSynth, webcam: btnWebcam, file: btnFile };
    this.refs.pauseBtn = pauseBtn;
  }

  private buildOpticalFlowControls(body: HTMLElement, node: PatchNode, spec: NodeSpec): void {
    body.append(el('h3', 'insp-section-title', 'Fast-Lane Flow Solver'));

    const advectKey = resolveParamKey(node, spec, ['advectGain', 'gain', 'advect']);
    this.addSlider(body, node, spec, {
      key: advectKey,
      label: 'Advection Gain',
      min: 0,
      max: 1,
      step: 0.05,
      fallback: 0.85,
      format: (v) => v.toFixed(2),
    });

    body.append(
      el(
        'div',
        'hint',
        '3-level coarse-to-fine Lucas-Kanade optical flow runs every frame on WebGPU to advect trails and lag-compensate slow-lane AI fields.',
      ),
    );
  }

  private buildDepthControls(body: HTMLElement, node: PatchNode, spec: NodeSpec): void {
    body.append(el('h3', 'insp-section-title', 'ONNX Depth Model'));

    const modelCard = el('div', 'insp-model-card');
    const topRow = el('div', 'insp-model-top');
    const tag = el('span', 'insp-port-tag', 'DepthField');
    tag.style.setProperty('--port-color', PORT_COLORS.DepthField);
    const pill = el('span', 'insp-status-pill');
    topRow.append(tag, pill);
    modelCard.append(topRow);

    const urlSelect = el('select');
    urlSelect.setAttribute('aria-label', 'Depth model preset');
    for (const preset of DEPTH_MODEL_PRESETS) {
      const opt = el('option', undefined, preset.label);
      opt.value = preset.url;
      urlSelect.append(opt);
    }
    const urlKey = resolveParamKey(node, spec, ['modelUrl', 'url']);
    const savedUrl = getStrParam(node, spec, urlKey, this.selectedDepthUrl);
    if (DEPTH_MODEL_PRESETS.some((p) => p.url === savedUrl)) {
      urlSelect.value = savedUrl;
      this.selectedDepthUrl = savedUrl;
    } else {
      urlSelect.value = this.selectedDepthUrl;
    }
    urlSelect.addEventListener('change', () => {
      this.selectedDepthUrl = urlSelect.value;
      if (urlKey in node.params || urlKey in spec.defaultParams) {
        this.callbacks.onUpdateParams(node.id, { [urlKey]: urlSelect.value });
      }
    });
    modelCard.append(urlSelect);

    const btnRow = el('div', 'btn-row');
    const btnLoad = el('button', 'primary', 'Load Depth');
    btnLoad.type = 'button';
    btnLoad.addEventListener('click', () => {
      this.selectedDepthUrl = urlSelect.value;
      this.callbacks.onLoadDepthUrl(urlSelect.value);
    });

    const btnLocal = el('button', undefined, 'Local .onnx');
    btnLocal.type = 'button';
    btnLocal.addEventListener('click', () => this.callbacks.onPickLocalDepthOnnx());

    btnRow.append(btnLoad, btnLocal);
    modelCard.append(btnRow);

    const statusLine = el('div', 'status-line');
    modelCard.append(statusLine);
    body.append(modelCard);

    this.refs.depthLoadBtn = btnLoad;
    this.refs.depthLocalBtn = btnLocal;
    this.refs.depthPillEl = pill;
    this.refs.depthStatusEl = statusLine;

    // IO Path + ViT Size
    const twoCol = el('div', 'two-col');
    const ioKey = resolveParamKey(node, spec, ['ioMode', 'io']);
    const ioNote = el(
      'div',
      'insp-io-note',
      'Naive CPU triggers GPU→CPU readbacks and highlights the outgoing wire crimson.',
    );
    this.refs.ioNoteEl = ioNote;

    const syncIoNote = (mode: string): void => {
      const isNaive = mode === 'naive-cpu';
      ioNote.classList.toggle('warn', isNaive);
      ioNote.textContent = isNaive
        ? 'Warning: Naive CPU readback active — outgoing wire is pulsing crimson due to GPU→CPU stalls.'
        : 'Tip: Selecting Naive CPU forces GPU→CPU readbacks and turns the outgoing wire red.';
    };

    const ioMode = getStrParam(node, spec, ioKey, 'worker-isolated') as IoMode;
    this.addSelect(twoCol, node, spec, {
      key: ioKey,
      label: 'IO Path',
      numeric: false,
      fallback: ioMode,
      options: [
        { value: 'worker-isolated', label: 'Worker Isolated' },
        { value: 'zero-copy', label: 'Zero-Copy' },
        { value: 'naive-cpu', label: 'Naive CPU' },
      ],
      onSync: syncIoNote,
    });

    const sizeKey = resolveParamKey(node, spec, ['modelSize', 'size']);
    this.addSelect(twoCol, node, spec, {
      key: sizeKey,
      label: 'ViT Size',
      numeric: true,
      fallback: '252',
      options: DEPTH_VIT_SIZES.map((s) => ({ value: String(s), label: `${s}px` })),
    });

    body.append(twoCol, ioNote);
    syncIoNote(ioMode);

    const cadenceKey = resolveParamKey(node, spec, ['cadence']);
    this.addSlider(body, node, spec, {
      key: cadenceKey,
      label: 'Cadence',
      min: 1,
      max: 12,
      step: 1,
      fallback: 4,
      format: formatCadence,
    });
  }

  private buildMaskControls(body: HTMLElement, node: PatchNode, spec: NodeSpec): void {
    body.append(el('h3', 'insp-section-title', 'Portrait Segmentation'));

    const card = el('div', 'insp-model-card');
    const top = el('div', 'insp-model-top');
    const tag = el('span', 'insp-port-tag', 'MaskField');
    tag.style.setProperty('--port-color', PORT_COLORS.MaskField);
    const pill = el('span', 'insp-status-pill');
    const loadBtn = el('button', 'primary', 'Load MODNet');
    loadBtn.type = 'button';
    loadBtn.addEventListener('click', () => this.callbacks.onLoadMask());
    top.append(tag, pill, loadBtn);

    const statusLine = el('div', 'status-line');
    card.append(top, statusLine);
    body.append(card);

    this.refs.maskLoadBtn = loadBtn;
    this.refs.maskPillEl = pill;
    this.refs.maskStatusEl = statusLine;

    const sizeKey = resolveParamKey(node, spec, ['maskSize', 'size']);
    this.addSelect(body, node, spec, {
      key: sizeKey,
      label: 'Matte Size',
      numeric: true,
      fallback: '256',
      options: MASK_MATTE_SIZES.map((s) => ({ value: String(s), label: `${s}px` })),
    });

    const cadenceKey = resolveParamKey(node, spec, ['cadence']);
    this.addSlider(body, node, spec, {
      key: cadenceKey,
      label: 'Cadence',
      min: 1,
      max: 12,
      step: 1,
      fallback: 4,
      format: formatCadence,
    });
  }

  private buildPoseControls(body: HTMLElement, node: PatchNode, spec: NodeSpec): void {
    body.append(el('h3', 'insp-section-title', '17-Keypoint Pose Worker'));

    const card = el('div', 'insp-model-card');
    const top = el('div', 'insp-model-top');
    const tag = el('span', 'insp-port-tag', 'PointBuffer');
    tag.style.setProperty('--port-color', PORT_COLORS.PointBuffer);
    const pill = el('span', 'insp-status-pill');
    const loadBtn = el('button', 'primary', 'Load MoveNet');
    loadBtn.type = 'button';
    loadBtn.addEventListener('click', () => this.callbacks.onLoadPose());
    top.append(tag, pill, loadBtn);

    const statusLine = el('div', 'status-line');
    card.append(top, statusLine);
    body.append(card);

    this.refs.poseLoadBtn = loadBtn;
    this.refs.posePillEl = pill;
    this.refs.poseStatusEl = statusLine;

    const cadenceKey = resolveParamKey(node, spec, ['cadence']);
    this.addSlider(body, node, spec, {
      key: cadenceKey,
      label: 'Cadence',
      min: 1,
      max: 8,
      step: 1,
      fallback: 2,
      format: formatCadence,
    });
  }

  private buildFeedbackTrailControls(body: HTMLElement, node: PatchNode, spec: NodeSpec): void {
    body.append(el('h3', 'insp-section-title', 'Temporal Feedback Loop'));

    const decayKey = resolveParamKey(node, spec, ['trailDecay', 'decay', 'persistence']);
    this.addSlider(body, node, spec, {
      key: decayKey,
      label: 'Trail Persistence',
      min: 0.75,
      max: 0.98,
      step: 0.01,
      fallback: 0.93,
      format: (v) => v.toFixed(2),
    });

    const gainKey = resolveParamKey(node, spec, ['trailGain', 'gain', 'intensity']);
    this.addSlider(body, node, spec, {
      key: gainKey,
      label: 'Trail Gain',
      min: 0,
      max: 1.5,
      step: 0.05,
      fallback: 1.0,
      format: (v) => v.toFixed(2),
    });
  }

  private buildOutputStageControls(body: HTMLElement, node: PatchNode, spec: NodeSpec): void {
    body.append(el('h3', 'insp-section-title', 'Stage Output Mode'));

    const viewModeKey = resolveParamKey(node, spec, ['viewMode', 'mode']);
    const activeView = getStrParam(node, spec, viewModeKey, 'refract') as ViewMode;
    const grid = el('div', 'btn-grid');
    const viewBtns = new Map<ViewMode, HTMLButtonElement>();

    for (const item of OUTPUT_VIEW_MODES) {
      const btn = el('button', item.span ? 'span-3' : undefined, item.label);
      btn.type = 'button';
      btn.dataset.view = item.mode;
      btn.classList.toggle('active', item.mode === activeView);
      btn.addEventListener('click', () => {
        for (const [m, b] of viewBtns) {
          b.classList.toggle('active', m === item.mode);
        }
        this.callbacks.onUpdateParams(node.id, { [viewModeKey]: item.mode });
      });
      viewBtns.set(item.mode, btn);
      grid.append(btn);
    }

    body.append(grid);
    this.refs.viewBtns = viewBtns;
    this.refs.viewModeKey = viewModeKey;

    const gainKey = resolveParamKey(node, spec, ['intensity', 'effectGain', 'gain']);
    this.addSlider(body, node, spec, {
      key: gainKey,
      label: 'Effect Gain',
      min: 0,
      max: 1.5,
      step: 0.05,
      fallback: 0.7,
      format: (v) => v.toFixed(2),
    });
  }

  private addSlider(
    parent: HTMLElement,
    node: PatchNode,
    spec: NodeSpec,
    opts: {
      key: string;
      label: string;
      min: number;
      max: number;
      step: number;
      fallback: number;
      format: (v: number) => string;
    },
  ): void {
    const current = getNumParam(node, spec, opts.key, opts.fallback);
    const labelEl = el('label', 'control insp-slider-control');
    const head = el('div', 'control-head');
    const nameEl = el('span', undefined, opts.label);
    const valueEl = el('span', 'val', opts.format(current));
    head.append(nameEl, valueEl);

    const input = el('input');
    input.type = 'range';
    input.min = String(opts.min);
    input.max = String(opts.max);
    input.step = String(opts.step);
    input.value = String(current);

    input.addEventListener('input', () => {
      const num = Number(input.value);
      valueEl.textContent = opts.format(num);
      this.callbacks.onUpdateParams(node.id, { [opts.key]: num });
    });

    labelEl.append(head, input);
    parent.append(labelEl);

    this.refs.sliders.push({
      key: opts.key,
      input,
      valueEl,
      format: opts.format,
    });
  }

  private addSelect(
    parent: HTMLElement,
    node: PatchNode,
    spec: NodeSpec,
    opts: {
      key: string;
      label: string;
      numeric: boolean;
      fallback: string;
      options: ReadonlyArray<{ value: string; label: string }>;
      onSync?: (val: string) => void;
    },
  ): void {
    const labelEl = el('label', 'control');
    labelEl.append(el('span', undefined, opts.label));

    const select = el('select');
    for (const opt of opts.options) {
      const optionEl = el('option', undefined, opt.label);
      optionEl.value = opt.value;
      select.append(optionEl);
    }

    const current = opts.numeric
      ? String(getNumParam(node, spec, opts.key, Number(opts.fallback)))
      : getStrParam(node, spec, opts.key, opts.fallback);
    select.value = current;

    select.addEventListener('change', () => {
      const raw = select.value;
      opts.onSync?.(raw);
      this.callbacks.onUpdateParams(node.id, {
        [opts.key]: opts.numeric ? Number(raw) : raw,
      });
    });

    labelEl.append(select);
    parent.append(labelEl);

    this.refs.selects.push({
      key: opts.key,
      select,
      numeric: opts.numeric,
      onSync: opts.onSync,
    });
  }
}
