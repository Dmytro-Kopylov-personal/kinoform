import { SimFrameAnatomy } from './simFrameAnatomy';
import { SimFramePipe } from './simFramePipe';
import { SimAvClock } from './simAvClock';
import { SimWorkerBridge } from './simWorkerBridge';
import { SimVitPatch } from './simVitPatch';
import { SimFrameClock } from './simFrameClock';
import { SimTemporalSync } from './simTemporalSync';
import {
  probeBrowserCapabilities,
  type BrowserVideoCapabilities,
} from '../lab0/browserProbe';
import roiCropWgsl from '../shaders/roiCrop.wgsl?raw';
import type { DepthModelSize } from '../ml/depthEngine';
import { YOLOV8N_URL, type DetectedBox } from '../ml/detectWorkerClient';
import type { IoMode, SourceKind } from '../types';

export type LiveChapterId = 'ch2' | 'ch3' | 'ch4' | 'ch5';

export interface StoryLiveState {
  sourceKind: SourceKind;
  paused: boolean;
  fps: number;
  p99ApproxMs: number;
  fastGpuMs: number | null;
  depthReady: boolean;
  depthLoading: boolean;
  depthStatus: string;
  depthMs: number | null;
  depthSize: DepthModelSize;
  depthIoMode: IoMode;
  warpEnabled: boolean;
  maskReady: boolean;
  maskLoading: boolean;
  maskStatus: string;
  detectReady: boolean;
  detectLoading: boolean;
  detectStatus: string;
  detectMs: number | null;
  detectedBoxes: DetectedBox[];
  ch4View: 'refract' | 'contours' | 'trails';
  intensity: number;
  classFilter: number;
}

export interface StoryCallbacks {
  onActiveStageSlot: (chapter: LiveChapterId, slotEl: HTMLElement) => void;
  onSelectSource: (kind: SourceKind) => void;
  onTogglePause: () => void;
  onLoadDepth: () => void;
  onSetDepthSize: (size: DepthModelSize) => void;
  onSetDepthIoMode: (mode: IoMode) => void;
  onSetWarpEnabled: (enabled: boolean) => void;
  onLoadMask: () => void;
  onSetCh4View: (view: 'refract' | 'contours' | 'trails') => void;
  onSetIntensity: (val: number) => void;
  onLoadDetect: () => void;
  onSetClassFilter: (classId: number) => void;
  onOpenWorkbench: (presetId?: string) => void;
  onOpenReference: () => void;
}

const LIVE_CHAPTERS: readonly LiveChapterId[] = ['ch2', 'ch3', 'ch4', 'ch5'];

const CH2_DEPTH_SIZES: ReadonlyArray<{
  size: DepthModelSize;
  patches: number;
}> = [
  { size: 224, patches: 256 },
  { size: 252, patches: 324 },
  { size: 392, patches: 784 },
  { size: 518, patches: 1369 },
];

const CH4_VIEWS: ReadonlyArray<{
  id: 'refract' | 'contours' | 'trails';
  label: string;
}> = [
  { id: 'refract', label: 'Refraction' },
  { id: 'contours', label: 'Contours' },
  { id: 'trails', label: 'Flow Trails' },
];

const CH5_CLASS_FILTERS: ReadonlyArray<{
  id: number;
  label: string;
}> = [
  { id: -1, label: 'All' },
  { id: 0, label: 'Person' },
  { id: 41, label: 'Cup' },
  { id: 63, label: 'Laptop' },
];

function escapeHtml(text: string): string {
  return text
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

interface CodeTabSpec {
  id: string;
  label: string;
  lang: string;
  code: string;
}

function renderCodeTabs(groupId: string, tabs: readonly CodeTabSpec[]): string {
  const buttons = tabs
    .map(
      (t, i) => `
        <button
          type="button"
          class="story-code-tab${i === 0 ? ' active' : ''}"
          data-code-tab="${escapeHtml(t.id)}"
          role="tab"
          aria-selected="${i === 0 ? 'true' : 'false'}"
        >${escapeHtml(t.label)}</button>`,
    )
    .join('');

  const panes = tabs
    .map(
      (t, i) => `
        <pre class="story-code-pane${i === 0 ? ' active' : ''}" data-code-pane="${escapeHtml(t.id)}" data-lang="${escapeHtml(t.lang)}"${i === 0 ? '' : ' hidden'}><code>${escapeHtml(t.code.trim())}</code></pre>`,
    )
    .join('');

  return `
    <div class="story-code-card" data-code-tabs="${escapeHtml(groupId)}">
      <div class="story-code-header">
        <div class="story-code-tablist" role="tablist">${buttons}</div>
        <button type="button" class="story-code-copy" data-code-copy>Copy</button>
      </div>
      ${panes}
    </div>
  `;
}

function setTextIfChanged(el: HTMLElement | null, value: string): void {
  if (el && el.textContent !== value) {
    el.textContent = value;
  }
}

function setToggleActive(el: HTMLButtonElement | null, active: boolean): void {
  if (!el) return;
  el.classList.toggle('active', active);
  el.setAttribute('aria-pressed', active ? 'true' : 'false');
}

function setProbeBadge(
  el: HTMLElement,
  label: string,
  state: 'ok' | 'no' | 'neutral',
): void {
  setTextIfChanged(el, label);
  el.classList.toggle('is-ok', state === 'ok');
  el.classList.toggle('is-no', state === 'no');
}

function formatPatchSummary(size: DepthModelSize): string {
  const grid = Math.round(size / 14);
  const patches = grid * grid;
  const attnMult = (patches * patches) / (256 * 256);
  return `${size}px · ${patches.toLocaleString()} patches (${attnMult.toFixed(1)}× attention vs 224px)`;
}

function applyBrowserProbe(
  refs: Pick<
    StoryDomRefs,
    'probeBrowser' | 'probeWebgpu' | 'probeCodecs' | 'probeTrack' | 'probeTransform'
  >,
  caps: BrowserVideoCapabilities,
): void {
  setProbeBadge(refs.probeBrowser, caps.userAgentShort, 'neutral');

  if (caps.webgpu) {
    const adapterShort =
      caps.adapterLabel.length > 34
        ? `${caps.adapterLabel.slice(0, 33)}…`
        : caps.adapterLabel;
    setProbeBadge(refs.probeWebgpu, `WebGPU: ${adapterShort}`, 'ok');
  } else {
    setProbeBadge(refs.probeWebgpu, 'WebGPU unavailable', 'no');
  }

  if (caps.webCodecsDecode) {
    const hwCodecs = caps.codecs
      .filter((c) => c.hwDecode === true)
      .map((c) => c.name.split(' ')[0]);
    setProbeBadge(
      refs.probeCodecs,
      hwCodecs.length > 0
        ? `WebCodecs HW: ${hwCodecs.join('/')}`
        : 'WebCodecs: SW decode',
      hwCodecs.length > 0 ? 'ok' : 'neutral',
    );
  } else {
    setProbeBadge(refs.probeCodecs, 'WebCodecs unavailable', 'no');
  }

  const isSafari = /Safari/i.test(caps.userAgentShort) && !/Chrome|Edge|Firefox/i.test(caps.userAgentShort);
  setProbeBadge(
    refs.probeTrack,
    caps.mediaStreamTrackProcessor
      ? 'TrackProcessor'
      : isSafari
        ? 'TrackProcessor (Worker)'
        : 'TrackProcessor',
    caps.mediaStreamTrackProcessor ? 'ok' : isSafari ? 'neutral' : 'no',
  );
  setProbeBadge(
    refs.probeTransform,
    'EncodedTransform',
    caps.webrtcEncodedTransform ? 'ok' : 'no',
  );
}

interface StoryDomRefs {
  article: HTMLElement;
  probeBrowser: HTMLElement;
  probeWebgpu: HTMLElement;
  probeCodecs: HTMLElement;
  probeTrack: HTMLElement;
  probeTransform: HTMLElement;
  slots: Record<LiveChapterId, HTMLElement>;

  // Chapter 02 controls & telemetry
  ch2SourceSynth: HTMLButtonElement;
  ch2SourceWebcam: HTMLButtonElement;
  ch2LoadDepth: HTMLButtonElement;
  ch2SizeBtns: Map<DepthModelSize, HTMLButtonElement>;
  ch2IoWorker: HTMLButtonElement;
  ch2IoNaive: HTMLButtonElement;
  ch2Metrics: HTMLElement;
  ch2StatusNote: HTMLElement;

  // Chapter 03 controls
  ch3WarpOff: HTMLButtonElement;
  ch3WarpOn: HTMLButtonElement;
  ch3PauseBtn: HTMLButtonElement;
  ch3LoadDepthHint: HTMLButtonElement;
  ch3StatusNote: HTMLElement;

  // Chapter 08 (slot ch4) controls
  ch4ViewBtns: Map<'refract' | 'contours' | 'trails', HTMLButtonElement>;
  ch4IntensitySlider: HTMLInputElement;
  ch4IntensityVal: HTMLElement;
  ch4LoadDepthHint: HTMLButtonElement;
  ch4LoadMask: HTMLButtonElement;
  ch4StatusNote: HTMLElement;

  // Chapter 05 controls & live labels
  ch5LoadDetect: HTMLButtonElement;
  ch5ClassBtns: Map<number, HTMLButtonElement>;
  ch5Metrics: HTMLElement;
  ch5StatusNote: HTMLElement;
}

export class StoryView {
  private readonly container: HTMLElement;
  private readonly callbacks: StoryCallbacks;
  private readonly abortController = new AbortController();
  private readonly refs: StoryDomRefs;
  private readonly simAnatomy: SimFrameAnatomy;
  private readonly simPipe: SimFramePipe;
  private readonly simAvClock: SimAvClock;
  private readonly simWorkerBridge: SimWorkerBridge;
  private readonly simVitPatch: SimVitPatch;
  private readonly simClock: SimFrameClock;
  private readonly simTemporal: SimTemporalSync;
  private readonly tocLinks: HTMLAnchorElement[] = [];
  private readonly chapterEls: HTMLElement[] = [];
  private readonly observer: IntersectionObserver;
  private readonly slotRatios = new Map<LiveChapterId, number>([
    ['ch2', 0],
    ['ch3', 0],
    ['ch4', 0],
    ['ch5', 0],
  ]);

  private visible = true;
  private destroyed = false;
  private activeChapter: LiveChapterId | null = null;
  private readonly hasWebGpu: boolean;
  private readonly hasTimestampQuery: boolean;

  constructor(
    container: HTMLElement,
    adapter: GPUAdapter | null,
    callbacks: StoryCallbacks,
  ) {
    this.container = container;
    this.callbacks = callbacks;
    this.hasWebGpu = adapter !== null;
    this.hasTimestampQuery = Boolean(adapter?.features.has('timestamp-query'));

    this.container.innerHTML = this.buildMarkup();
    this.refs = this.collectRefs();

    if (!this.hasWebGpu) {
      for (const ch of LIVE_CHAPTERS) {
        const slot = this.refs.slots[ch];
        const overlay = document.createElement('div');
        overlay.className = 'story-nogpu-overlay';
        const title = document.createElement('div');
        title.className = 'story-nogpu-title';
        title.textContent = 'WebGPU Required for Live GPU Stage';
        const desc = document.createElement('p');
        desc.className = 'story-nogpu-desc';
        desc.textContent =
          'Part I interactive Canvas2D simulations and the 12-stage Reference work in any browser. Open Kinoform in Chrome/Edge 113+, Safari 26+, or Firefox 141+ (Win) / 147+ (macOS) with WebGPU enabled to run live WGSL shaders and ONNX WebGPU models.';
        overlay.append(title, desc);
        slot.appendChild(overlay);
      }
    }

    const simAnatomyHost = this.must<HTMLElement>('[data-sim-host="frame-anatomy"]');
    const simPipeHost = this.must<HTMLElement>('[data-sim-host="frame-pipe"]');
    const simAvHost = this.must<HTMLElement>('[data-sim-host="av-clock"]');
    const simWorkerHost = this.must<HTMLElement>('[data-sim-host="worker-bridge"]');
    const simVitHost = this.must<HTMLElement>('[data-sim-host="vit-patch"]');
    const simClockHost = this.must<HTMLElement>('[data-sim-host="frame-clock"]');
    const simTemporalHost = this.must<HTMLElement>('[data-sim-host="temporal-sync"]');
    this.simAnatomy = new SimFrameAnatomy(simAnatomyHost);
    this.simPipe = new SimFramePipe(simPipeHost);
    this.simAvClock = new SimAvClock(simAvHost);
    this.simWorkerBridge = new SimWorkerBridge(simWorkerHost);
    this.simVitPatch = new SimVitPatch(simVitHost);
    this.simClock = new SimFrameClock(simClockHost);
    this.simTemporal = new SimTemporalSync(simTemporalHost);

    this.tocLinks = Array.from(this.container.querySelectorAll<HTMLAnchorElement>('[data-toc-target]'));
    this.chapterEls = Array.from(this.container.querySelectorAll<HTMLElement>('.story-chapter[id]'));

    this.bindEvents();

    this.observer = new IntersectionObserver(
      (entries) => {
        this.handleIntersection(entries);
      },
      {
        root: this.container,
        threshold: [0.05, 0.25, 0.5, 0.75],
      },
    );

    for (const ch of LIVE_CHAPTERS) {
      this.observer.observe(this.refs.slots[ch]);
    }

    // Fallback rAF-throttled scroll sync guarantees active chapter always follows scrolling
    let scrollRaf = 0;
    this.container.addEventListener(
      'scroll',
      () => {
        if (scrollRaf) return;
        scrollRaf = requestAnimationFrame(() => {
          scrollRaf = 0;
          const best = this.pickMostVisibleSlotFromRects();
          if (best) this.activateChapter(best, false);
          this.syncTocActive();
        });
      },
      { passive: true, signal: this.abortController.signal },
    );

    void this.runBrowserAudit(adapter);
  }

  setVisible(visible: boolean): void {
    if (this.destroyed) return;
    const wasVisible = this.visible;
    this.visible = visible;
    this.container.hidden = !visible;
    this.refs.article.hidden = !visible;

    if (visible && !wasVisible) {
      const candidate = this.pickMostVisibleSlotFromRects();
      if (candidate) {
        this.activateChapter(candidate, true);
      }
    }
  }

  updateLiveState(state: StoryLiveState): void {
    if (this.destroyed) return;
    const r = this.refs;

    // Chapter 02 — Source, Depth loader, ViT size, IO mode, telemetry
    setToggleActive(r.ch2SourceSynth, state.sourceKind === 'synth');
    setToggleActive(r.ch2SourceWebcam, state.sourceKind === 'webcam');

    r.ch2SourceSynth.disabled = !this.hasWebGpu;
    r.ch2SourceWebcam.disabled = !this.hasWebGpu;
    r.ch2LoadDepth.disabled = !this.hasWebGpu || state.depthLoading || state.depthReady;
    r.ch2LoadDepth.classList.toggle('primary', this.hasWebGpu && !state.depthReady);
    setTextIfChanged(
      r.ch2LoadDepth,
      !this.hasWebGpu
        ? 'WebGPU Unavailable'
        : state.depthLoading
          ? 'Loading Depth…'
          : state.depthReady
            ? 'Depth Loaded ✓'
            : 'Load Depth Anything V2',
    );

    for (const [size, btn] of r.ch2SizeBtns) {
      setToggleActive(btn, state.depthSize === size);
    }

    const isNaive = state.depthIoMode === 'naive-cpu';
    setToggleActive(r.ch2IoWorker, !isNaive);
    setToggleActive(r.ch2IoNaive, isNaive);
    r.ch2IoNaive.classList.toggle('warn', isNaive);

    const fpsText = state.fps > 0 ? `${Math.round(state.fps)} fps` : '-- fps';
    const p99Text =
      state.p99ApproxMs > 0 ? `p99 ${state.p99ApproxMs.toFixed(1)} ms` : 'p99 -- ms';
    const fastText =
      state.fastGpuMs !== null
        ? `Fast GPU ${state.fastGpuMs.toFixed(2)} ms`
        : this.hasTimestampQuery
          ? 'Fast GPU -- ms'
          : 'Fast GPU n/a (no ts-query)';
    const depthText =
      state.depthMs !== null
        ? `Depth ${state.depthMs.toFixed(1)} ms`
        : 'Depth -- ms';
    setTextIfChanged(
      r.ch2Metrics,
      `${fpsText}  ·  ${p99Text}  ·  ${fastText}  ·  ${depthText}`,
    );

    const patchSummary = formatPatchSummary(state.depthSize);
    const depthNote = state.depthStatus
      ? `${patchSummary}  —  ${state.depthStatus}`
      : `${patchSummary}  —  Click Load Depth Anything V2, then flip Worker Isolated vs. Naive CPU.`;
    setTextIfChanged(r.ch2StatusNote, depthNote);

    // Chapter 03 — Temporal alignment toggle & pause
    setToggleActive(r.ch3WarpOff, !state.warpEnabled);
    r.ch3WarpOff.classList.toggle('warn', !state.warpEnabled);
    setToggleActive(r.ch3WarpOn, state.warpEnabled);

    setToggleActive(r.ch3PauseBtn, state.paused);
    setTextIfChanged(r.ch3PauseBtn, state.paused ? 'Resume' : 'Pause');

    r.ch3PauseBtn.disabled = !this.hasWebGpu;
    r.ch3LoadDepthHint.hidden = !this.hasWebGpu || state.depthReady;
    r.ch3LoadDepthHint.disabled = !this.hasWebGpu || state.depthLoading;
    setTextIfChanged(
      r.ch3LoadDepthHint,
      state.depthLoading ? 'Loading Depth…' : 'Load Depth',
    );

    const ch3Text = state.depthReady
      ? state.warpEnabled
        ? 'Split Alignment (left: raw video, right: depth contours) · Optical-Flow Catch-Up ON — contours stay pinned to moving edges.'
        : 'Split Alignment (left: raw video, right: depth contours) · Raw Stale Depth ON — watch silhouettes lag and snap back on each worker tick.'
      : 'Split Alignment · Load Depth Anything V2 (here or in Chapter 06) to observe stale depth snap-back vs. optical-flow catch-up live.';
    setTextIfChanged(r.ch3StatusNote, ch3Text);

    // Chapter 04 — Kinoform view mode, intensity gain, MODNet matte
    for (const [viewId, btn] of r.ch4ViewBtns) {
      setToggleActive(btn, state.ch4View === viewId);
    }

    if (document.activeElement !== r.ch4IntensitySlider) {
      const nextVal = state.intensity.toFixed(2);
      if (r.ch4IntensitySlider.value !== nextVal) {
        r.ch4IntensitySlider.value = nextVal;
      }
    }
    setTextIfChanged(r.ch4IntensityVal, state.intensity.toFixed(2));

    r.ch4LoadDepthHint.hidden = !this.hasWebGpu || state.depthReady;
    r.ch4LoadDepthHint.disabled = !this.hasWebGpu || state.depthLoading;
    setTextIfChanged(
      r.ch4LoadDepthHint,
      state.depthLoading ? 'Loading Depth…' : 'Load Depth',
    );

    r.ch4LoadMask.disabled = !this.hasWebGpu || state.maskLoading || state.maskReady;
    setTextIfChanged(
      r.ch4LoadMask,
      !this.hasWebGpu
        ? 'WebGPU Unavailable'
        : state.maskLoading
          ? 'Loading Matte…'
          : state.maskReady
            ? 'MODNet Ready ✓'
            : 'Load MODNet Matte',
    );

    const maskNote = state.maskStatus
      ? state.maskStatus
      : state.maskReady
        ? 'MODNet MaskField active on GPU — try Flow Trails for silhouette advection.'
        : 'Optional: load MODNet Matte for silhouette-masked flow trails.';
    setTextIfChanged(r.ch4StatusNote, maskNote);

    // Chapter 05 — YOLOv8n cascade, class filter & detected labels
    r.ch5LoadDetect.disabled = !this.hasWebGpu || state.detectLoading || state.detectReady;
    r.ch5LoadDetect.classList.toggle('primary', this.hasWebGpu && !state.detectReady);
    setTextIfChanged(
      r.ch5LoadDetect,
      !this.hasWebGpu
        ? 'WebGPU Unavailable'
        : state.detectLoading
          ? 'Loading YOLOv8n…'
          : state.detectReady
            ? 'YOLOv8n Ready ✓'
            : 'Load YOLOv8n',
    );

    for (const [classId, btn] of r.ch5ClassBtns) {
      setToggleActive(btn, state.classFilter === classId);
    }

    const detectMsText =
      state.detectMs !== null
        ? `YOLO ${state.detectMs.toFixed(1)} ms`
        : 'YOLO -- ms';
    const boxCountText = `${state.detectedBoxes.length} box${state.detectedBoxes.length === 1 ? '' : 'es'}`;
    setTextIfChanged(r.ch5Metrics, `${detectMsText}  ·  ${boxCountText}`);

    let ch5Note: string;
    if (state.detectedBoxes.length > 0) {
      const labels = state.detectedBoxes
        .slice(0, 4)
        .map((box) => `${box.label} ${Math.round(box.score * 100)}%`)
        .join('  ·  ');
      ch5Note = `BoxBuffer (256 B): ${labels}  —  Bottom-left PiP cropped in VRAM by roiCrop.wgsl.`;
    } else if (state.detectReady) {
      ch5Note =
        'YOLOv8n active · 0 detections matching current class filter (try Webcam or All).';
    } else if (state.detectStatus) {
      ch5Note = state.detectStatus;
    } else {
      ch5Note =
        'Load YOLOv8n to populate the 256-byte GPU BoxBuffer and drive the bottom-left 320×320 ROI crop.';
    }
    setTextIfChanged(r.ch5StatusNote, ch5Note);
  }

  getSlotElement(chapter: LiveChapterId): HTMLElement | null {
    if (this.destroyed) return null;
    return this.refs.slots[chapter] ?? null;
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.visible = false;
    this.abortController.abort();
    this.observer.disconnect();
    this.simAnatomy.destroy();
    this.simPipe.destroy();
    this.simAvClock.destroy();
    this.simWorkerBridge.destroy();
    this.simVitPatch.destroy();
    this.simClock.destroy();
    this.simTemporal.destroy();
    this.container.innerHTML = '';
  }

  private must<T extends HTMLElement>(selector: string): T {
    const el = this.container.querySelector<T>(selector);
    if (!el) {
      throw new Error(`StoryView missing expected element: ${selector}`);
    }
    return el;
  }

  private collectRefs(): StoryDomRefs {
    const ch2SizeBtns = new Map<DepthModelSize, HTMLButtonElement>();
    for (const entry of CH2_DEPTH_SIZES) {
      ch2SizeBtns.set(
        entry.size,
        this.must<HTMLButtonElement>(`[data-depth-size="${entry.size}"]`),
      );
    }

    const ch4ViewBtns = new Map<'refract' | 'contours' | 'trails', HTMLButtonElement>();
    for (const view of CH4_VIEWS) {
      ch4ViewBtns.set(
        view.id,
        this.must<HTMLButtonElement>(`[data-ch4-view="${view.id}"]`),
      );
    }

    const ch5ClassBtns = new Map<number, HTMLButtonElement>();
    for (const filter of CH5_CLASS_FILTERS) {
      ch5ClassBtns.set(
        filter.id,
        this.must<HTMLButtonElement>(`[data-class-filter="${filter.id}"]`),
      );
    }

    return {
      article: this.must<HTMLElement>('.story-article'),
      probeBrowser: this.must<HTMLElement>('[data-probe="browser"]'),
      probeWebgpu: this.must<HTMLElement>('[data-probe="webgpu"]'),
      probeCodecs: this.must<HTMLElement>('[data-probe="codecs"]'),
      probeTrack: this.must<HTMLElement>('[data-probe="track"]'),
      probeTransform: this.must<HTMLElement>('[data-probe="transform"]'),
      slots: {
        ch2: this.must<HTMLElement>('[data-stage-slot="ch2"]'),
        ch3: this.must<HTMLElement>('[data-stage-slot="ch3"]'),
        ch4: this.must<HTMLElement>('[data-stage-slot="ch4"]'),
        ch5: this.must<HTMLElement>('[data-stage-slot="ch5"]'),
      },

      ch2SourceSynth: this.must<HTMLButtonElement>('[data-source="synth"]'),
      ch2SourceWebcam: this.must<HTMLButtonElement>('[data-source="webcam"]'),
      ch2LoadDepth: this.must<HTMLButtonElement>('[data-action="load-depth"]'),
      ch2SizeBtns,
      ch2IoWorker: this.must<HTMLButtonElement>('[data-io-mode="worker-isolated"]'),
      ch2IoNaive: this.must<HTMLButtonElement>('[data-io-mode="naive-cpu"]'),
      ch2Metrics: this.must<HTMLElement>('[data-metrics="ch2"]'),
      ch2StatusNote: this.must<HTMLElement>('[data-status="ch2"]'),

      ch3WarpOff: this.must<HTMLButtonElement>('[data-warp="off"]'),
      ch3WarpOn: this.must<HTMLButtonElement>('[data-warp="on"]'),
      ch3PauseBtn: this.must<HTMLButtonElement>('[data-action="toggle-pause"]'),
      ch3LoadDepthHint: this.must<HTMLButtonElement>('[data-action="ch3-load-depth"]'),
      ch3StatusNote: this.must<HTMLElement>('[data-status="ch3"]'),

      ch4ViewBtns,
      ch4IntensitySlider: this.must<HTMLInputElement>('[data-input="ch4-intensity"]'),
      ch4IntensityVal: this.must<HTMLElement>('[data-readout="ch4-intensity"]'),
      ch4LoadDepthHint: this.must<HTMLButtonElement>('[data-action="ch4-load-depth"]'),
      ch4LoadMask: this.must<HTMLButtonElement>('[data-action="load-mask"]'),
      ch4StatusNote: this.must<HTMLElement>('[data-status="ch4"]'),

      ch5LoadDetect: this.must<HTMLButtonElement>('[data-action="load-detect"]'),
      ch5ClassBtns,
      ch5Metrics: this.must<HTMLElement>('[data-metrics="ch5"]'),
      ch5StatusNote: this.must<HTMLElement>('[data-status="ch5"]'),
    };
  }

  private bindEvents(): void {
    const signal = this.abortController.signal;
    const r = this.refs;

    // 12-stage reference triggers (Chapter 01 inline link & Chapter 06 CTA)
    const refTriggers = this.container.querySelectorAll<HTMLElement>(
      '[data-action="open-reference"]',
    );
    for (const el of refTriggers) {
      el.addEventListener(
        'click',
        (ev) => {
          ev.preventDefault();
          this.callbacks.onOpenReference();
        },
        { signal },
      );
    }

    // Sticky chapter-jump ToC navigation
    for (const link of this.tocLinks) {
      link.addEventListener(
        'click',
        (ev) => {
          ev.preventDefault();
          const targetId = link.dataset.tocTarget;
          if (!targetId) return;
          const targetEl = this.container.querySelector<HTMLElement>(`#${targetId}`);
          if (!targetEl) return;
          const containerRect = this.container.getBoundingClientRect();
          const targetRect = targetEl.getBoundingClientRect();
          const nextTop = this.container.scrollTop + (targetRect.top - containerRect.top) - 54;
          this.container.scrollTo({ top: Math.max(0, nextTop), behavior: 'smooth' });
        },
        { signal },
      );
    }

    // Workbench CTAs (Chapter 10)
    for (const btn of this.container.querySelectorAll<HTMLButtonElement>('[data-action="open-workbench"]')) {
      btn.addEventListener(
        'click',
        () => {
          this.callbacks.onOpenWorkbench(btn.dataset.preset ?? 'layered-optics');
        },
        { signal },
      );
    }

    // Tabbed code blocks & copy-to-clipboard buttons across all chapters
    const codeCards = this.container.querySelectorAll<HTMLElement>('[data-code-tabs]');
    for (const card of codeCards) {
      const tabs = card.querySelectorAll<HTMLButtonElement>('[data-code-tab]');
      const panes = card.querySelectorAll<HTMLElement>('[data-code-pane]');
      const copyBtn = card.querySelector<HTMLButtonElement>('[data-code-copy]');

      for (const tabBtn of tabs) {
        tabBtn.addEventListener(
          'click',
          () => {
            const targetId = tabBtn.dataset.codeTab;
            for (const btn of tabs) {
              const active = btn.dataset.codeTab === targetId;
              btn.classList.toggle('active', active);
              btn.setAttribute('aria-selected', active ? 'true' : 'false');
            }
            for (const pane of panes) {
              const active = pane.dataset.codePane === targetId;
              pane.classList.toggle('active', active);
              pane.hidden = !active;
            }
          },
          { signal },
        );
      }

      if (copyBtn) {
        copyBtn.addEventListener(
          'click',
          () => {
            const activePane = card.querySelector<HTMLElement>('[data-code-pane].active code');
            const text = activePane?.textContent ?? '';
            if (!text) return;
            void navigator.clipboard?.writeText(text).then(
              () => {
                copyBtn.textContent = 'Copied';
                window.setTimeout(() => {
                  if (!this.destroyed) copyBtn.textContent = 'Copy';
                }, 1400);
              },
              () => {
                copyBtn.textContent = 'Failed';
                window.setTimeout(() => {
                  if (!this.destroyed) copyBtn.textContent = 'Copy';
                }, 1400);
              },
            );
          },
          { signal },
        );
      }
    }

    // Chapter 02 controls
    r.ch2SourceSynth.addEventListener(
      'click',
      () => {
        this.ensureChapterActive('ch2');
        this.callbacks.onSelectSource('synth');
      },
      { signal },
    );
    r.ch2SourceWebcam.addEventListener(
      'click',
      () => {
        this.ensureChapterActive('ch2');
        this.callbacks.onSelectSource('webcam');
      },
      { signal },
    );
    r.ch2LoadDepth.addEventListener(
      'click',
      () => {
        this.ensureChapterActive('ch2');
        this.callbacks.onLoadDepth();
      },
      { signal },
    );
    for (const [size, btn] of r.ch2SizeBtns) {
      btn.addEventListener(
        'click',
        () => {
          this.ensureChapterActive('ch2');
          this.callbacks.onSetDepthSize(size);
        },
        { signal },
      );
    }
    r.ch2IoWorker.addEventListener(
      'click',
      () => {
        this.ensureChapterActive('ch2');
        this.callbacks.onSetDepthIoMode('worker-isolated');
      },
      { signal },
    );
    r.ch2IoNaive.addEventListener(
      'click',
      () => {
        this.ensureChapterActive('ch2');
        this.callbacks.onSetDepthIoMode('naive-cpu');
      },
      { signal },
    );

    // Chapter 03 controls
    r.ch3WarpOff.addEventListener(
      'click',
      () => {
        this.ensureChapterActive('ch3');
        this.callbacks.onSetWarpEnabled(false);
      },
      { signal },
    );
    r.ch3WarpOn.addEventListener(
      'click',
      () => {
        this.ensureChapterActive('ch3');
        this.callbacks.onSetWarpEnabled(true);
      },
      { signal },
    );
    r.ch3PauseBtn.addEventListener(
      'click',
      () => {
        this.ensureChapterActive('ch3');
        this.callbacks.onTogglePause();
      },
      { signal },
    );
    r.ch3LoadDepthHint.addEventListener(
      'click',
      () => {
        this.ensureChapterActive('ch3');
        this.callbacks.onLoadDepth();
      },
      { signal },
    );

    // Chapter 04 controls
    for (const [viewId, btn] of r.ch4ViewBtns) {
      btn.addEventListener(
        'click',
        () => {
          this.ensureChapterActive('ch4');
          this.callbacks.onSetCh4View(viewId);
        },
        { signal },
      );
    }
    r.ch4IntensitySlider.addEventListener(
      'input',
      () => {
        this.ensureChapterActive('ch4');
        const val = Number(r.ch4IntensitySlider.value);
        if (Number.isFinite(val)) {
          setTextIfChanged(r.ch4IntensityVal, val.toFixed(2));
          this.callbacks.onSetIntensity(val);
        }
      },
      { signal },
    );
    r.ch4LoadDepthHint.addEventListener(
      'click',
      () => {
        this.ensureChapterActive('ch4');
        this.callbacks.onLoadDepth();
      },
      { signal },
    );
    r.ch4LoadMask.addEventListener(
      'click',
      () => {
        this.ensureChapterActive('ch4');
        this.callbacks.onLoadMask();
      },
      { signal },
    );

    // Chapter 05 controls
    r.ch5LoadDetect.addEventListener(
      'click',
      () => {
        this.ensureChapterActive('ch5');
        this.callbacks.onLoadDetect();
      },
      { signal },
    );
    for (const [classId, btn] of r.ch5ClassBtns) {
      btn.addEventListener(
        'click',
        () => {
          this.ensureChapterActive('ch5');
          this.callbacks.onSetClassFilter(classId);
        },
        { signal },
      );
    }
  }

  private async runBrowserAudit(adapter: GPUAdapter | null): Promise<void> {
    try {
      const caps = await probeBrowserCapabilities(adapter);
      if (this.destroyed) return;
      applyBrowserProbe(this.refs, caps);
    } catch {
      if (this.destroyed) return;
      setProbeBadge(this.refs.probeBrowser, 'Capability probe unavailable', 'no');
      setProbeBadge(this.refs.probeWebgpu, 'WebGPU: unknown', 'neutral');
      setProbeBadge(this.refs.probeCodecs, 'WebCodecs: unknown', 'neutral');
      setProbeBadge(this.refs.probeTrack, 'TrackProcessor', 'neutral');
      setProbeBadge(this.refs.probeTransform, 'EncodedTransform', 'neutral');
    }
  }

  private handleIntersection(entries: IntersectionObserverEntry[]): void {
    for (const entry of entries) {
      const el = entry.target as HTMLElement;
      const chapter = el.dataset.stageSlot as LiveChapterId | undefined;
      if (!chapter || !this.slotRatios.has(chapter)) continue;
      this.slotRatios.set(chapter, entry.isIntersecting ? entry.intersectionRatio : 0);
    }

    if (!this.visible || this.destroyed) return;

    let bestChapter: LiveChapterId | null = null;
    let bestRatio = 0;

    for (const ch of LIVE_CHAPTERS) {
      const ratio = this.slotRatios.get(ch) ?? 0;
      if (ratio > bestRatio) {
        bestRatio = ratio;
        bestChapter = ch;
      }
    }

    if (
      bestChapter &&
      (bestRatio >= 0.35 || (this.activeChapter === null && bestRatio > 0))
    ) {
      this.activateChapter(bestChapter, false);
    }
  }

  private pickMostVisibleSlotFromRects(): LiveChapterId | null {
    const cRect = this.container.getBoundingClientRect();
    const topBound = cRect.height > 0 ? cRect.top : 0;
    const bottomBound = cRect.height > 0 ? cRect.bottom : (window.innerHeight || 1);
    const centerY = (topBound + bottomBound) * 0.5;
    let bestChapter: LiveChapterId | null = null;
    let bestScore = -1;

    for (const ch of LIVE_CHAPTERS) {
      const rect = this.refs.slots[ch].getBoundingClientRect();
      if (rect.height <= 0) continue;
      const visiblePx = Math.max(0, Math.min(rect.bottom, bottomBound) - Math.max(rect.top, topBound));
      if (visiblePx <= 0) continue;
      const ratio = visiblePx / rect.height;
      const slotCenter = (rect.top + rect.bottom) * 0.5;
      const distPenalty = Math.abs(slotCenter - centerY) / Math.max(bottomBound - topBound, 1);
      const score = ratio - distPenalty * 0.35;
      this.slotRatios.set(ch, ratio);
      if (score > bestScore) {
        bestScore = score;
        bestChapter = ch;
      }
    }

    return bestChapter ?? this.activeChapter;
  }

  private ensureChapterActive(chapter: LiveChapterId): void {
    if (this.activeChapter !== chapter) {
      this.activateChapter(chapter, false);
    }
  }

  private activateChapter(chapter: LiveChapterId, force: boolean): void {
    if (!force && this.activeChapter === chapter) return;
    this.activeChapter = chapter;
    this.callbacks.onActiveStageSlot(chapter, this.refs.slots[chapter]);
  }

  private syncTocActive(): void {
    if (this.chapterEls.length === 0 || this.tocLinks.length === 0) return;
    const containerTop = this.container.getBoundingClientRect().top + 110;
    let activeId = this.chapterEls[0].id;
    for (const el of this.chapterEls) {
      if (el.getBoundingClientRect().top <= containerTop) {
        activeId = el.id;
      } else {
        break;
      }
    }
    for (const link of this.tocLinks) {
      link.classList.toggle('active', link.dataset.tocTarget === activeId);
    }
  }

  private buildMarkup(): string {
    const sizeButtonsHtml = CH2_DEPTH_SIZES.map(
      ({ size, patches }) => `
        <button
          type="button"
          class="story-ctrl-btn${size === 252 ? ' active' : ''}"
          data-depth-size="${size}"
          aria-pressed="${size === 252 ? 'true' : 'false'}"
        >${size}px · ${patches.toLocaleString()}p</button>
      `,
    ).join('');

    const ch4ViewButtonsHtml = CH4_VIEWS.map(
      ({ id, label }) => `
        <button
          type="button"
          class="story-ctrl-btn${id === 'refract' ? ' active' : ''}"
          data-ch4-view="${id}"
          aria-pressed="${id === 'refract' ? 'true' : 'false'}"
        >${escapeHtml(label)}</button>
      `,
    ).join('');

    const ch5ClassButtonsHtml = CH5_CLASS_FILTERS.map(
      ({ id, label }) => `
        <button
          type="button"
          class="story-ctrl-btn${id === -1 ? ' active' : ''}"
          data-class-filter="${id}"
          aria-pressed="${id === -1 ? 'true' : 'false'}"
        >${escapeHtml(label)}</button>
      `,
    ).join('');

    const shaderSource = roiCropWgsl.trimEnd();

    const ch1Mp4CodeHtml = renderCodeTabs('ch1-mp4-boxes', [
      {
        id: 'box-walker',
        label: 'scanMp4Boxes.ts · O(1) DataView Box Walker',
        lang: 'ts',
        code: `// Walk top-level ISO BMFF boxes in O(1) pointer jumps — never reads the 14.8 MB mdat payload!
export function scanTopLevelBoxes(buf: ArrayBuffer) {
  const view = new DataView(buf);
  const boxes: Array<{ type: string; offset: number; size: number }> = [];
  let pos = 0;

  while (pos + 8 <= view.byteLength) {
    let size = view.getUint32(pos, false); // Big-endian uint32 box size
    const type = String.fromCharCode(
      view.getUint8(pos + 4), view.getUint8(pos + 5),
      view.getUint8(pos + 6), view.getUint8(pos + 7),
    );
    if (size === 1 && pos + 16 <= view.byteLength) {
      size = Number(view.getBigUint64(pos + 8, false)); // > 4 GiB 64-bit largesize
    } else if (size === 0) {
      size = view.byteLength - pos; // Box extends to EOF
    }
    if (size < 8 || pos + size > view.byteLength) break; // Guard malformed headers

    boxes.push({ type, offset: pos, size });
    pos += size; // Skips 14,800,000-byte mdat in one addition!
  }
  return boxes; // [{ type: 'ftyp', offset: 0, size: 32 }, { type: 'mdat', ... }, { type: 'moov', ... }]
}`,
      },
      {
        id: 'faststart-range',
        label: 'HTTP Range Tail Fetch vs. +faststart',
        lang: 'ts',
        code: `// 1. Browser grabs the first 64 KB hoping moov sits right after ftyp:
const head = await fetch(url, { headers: { Range: 'bytes=0-65535' } }).then((r) => r.arrayBuffer());
const headBoxes = scanTopLevelBoxes(head);

// 2. If mdat (14.8 MB) came first, moov is NOT in those first 64 KB — the browser must
//    issue a SECOND HTTP Range request to byte 14,800,032 before decoding frame 1!
//
// 3. Fix once at publish time with FFmpeg (lossless remux, shifts stco/co64 offsets automatically):
//    ffmpeg -i clip.mp4 -c copy -movflags +faststart clip_faststart.mp4`,
      },
    ]);

    const ch1SeekCodeHtml = renderCodeTabs('ch1-seek-avcc', [
      {
        id: 'codec-avcc',
        label: 'Hardware Check & AVCC vs. Annex B Config',
        lang: 'ts',
        code: `// 1. Always probe the exact codec profile/level/bit-depth string from moov.stsd:
const avccConfig: VideoDecoderConfig = {
  codec: 'avc1.640028',                // H.264 High Profile L4.0 8-bit (NOT just "video/mp4")
  description: avcCBytes,              // REQUIRED for MP4 AVCC (carries out-of-band SPS/PPS)
  hardwareAcceleration: 'prefer-hardware',
};
const { supported } = await VideoDecoder.isConfigSupported(avccConfig);
if (!supported) throw new Error('Codec profile unsupported on this GPU');
decoder.configure(avccConfig);

// 2. Contrast — raw Annex B streams (0x00000001 start codes + inline SPS/PPS) MUST omit description:
// decoder.configure({ codec: 'avc1.640028', hardwareAcceleration: 'prefer-hardware' });`,
      },
      {
        id: 'scrub-seek',
        label: 'Frame-Accurate Scrub to t = 4.20 s (IDR Rewind)',
        lang: 'ts',
        code: `const TARGET_US = 4_200_000; // t = 4.20 s (frame #126 at 30 fps)
let targetFrame: VideoFrame | null = null;

const decoder = new VideoDecoder({
  output(frame: VideoFrame) {
    // Discard ancestor frames #90..#125 — close EVERY unused frame immediately!
    if (!targetFrame && frame.timestamp >= TARGET_US) {
      targetFrame = frame; // Frame #126 (caller closes after GPU upload)
    } else {
      frame.close();       // Releases OS hardware decoder surface back to pool
    }
  },
  error: (err) => console.error('Decode error:', err),
});
decoder.configure(avccConfig);

// Rewind via stss to nearest Closed-GOP IDR (#90) and decode forward in DTS wire order
const idrIdx = findPrevSyncSample(stss, 126); // -> 90 (t = 3.00 s)
for (let i = idrIdx; i <= 127; i++) {         // Includes P #127 (DTS precedes B #126)
  decoder.decode(sliceSampleFromMdat(mdat, stbl, i));
}
await decoder.flush(); // Drains DPB reorder buffer so B #126 is guaranteed emitted!`,
      },
    ]);

    const ch1CodeHtml = renderCodeTabs('ch1-apis', [
      {
        id: 'webgpu-rvfc',
        label: '<video> + rVFC + WebGPU',
        lang: 'ts',
        code: `// Sync ingest strictly to NEW decoded frames (not duplicate 120 Hz rAF ticks)
function onVideoFrame(_now: DOMHighResTimeStamp, meta: VideoFrameCallbackMetadata) {
  // Zero-copy hardware NV12 -> RGB binding; expires at end of this JS task!
  const extTex = device.importExternalTexture({ source: video });

  const encoder = device.createCommandEncoder();
  const bg = device.createBindGroup({
    layout: blitPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: linearSampler },
      { binding: 1, resource: extTex },
      { binding: 2, resource: persistentFrameTex.createView() },
    ],
  });
  const pass = encoder.beginComputePass();
  pass.setPipeline(blitPipeline);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
  pass.end();
  // Submit BEFORE this JS task ends so extTex stays valid
  device.queue.submit([encoder.finish()]);

  video.requestVideoFrameCallback(onVideoFrame);
}
video.requestVideoFrameCallback(onVideoFrame);`,
      },
      {
        id: 'webcodecs',
        label: 'WebCodecs VideoDecoder + close()',
        lang: 'ts',
        code: `const decoder = new VideoDecoder({
  output(frame: VideoFrame) {
    try {
      // Zero-copy GPU import straight from the hardware decoder surface
      const extTex = device.importExternalTexture({ source: frame });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(blitPipeline);
      pass.setBindGroup(0, makeBlitBindGroup(device, extTex, persistentFrameTex));
      pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
      pass.end();
      // Submit synchronously before closing the VideoFrame!
      device.queue.submit([encoder.finish()]);
    } finally {
      // CRITICAL: release the OS hardware surface immediately or the pool stalls silently!
      frame.close();
    }
  },
  error: (err) => console.error('Decode error:', err),
});

// Apply pull backpressure before feeding demuxed EncodedVideoChunks —
// NEVER drop a compressed chunk mid-GOP or dependent P/B frames corrupt until the next IDR!
while (decoder.decodeQueueSize >= 8) {
  await new Promise<void>((r) => decoder.addEventListener('dequeue', () => r(), { once: true }));
}
decoder.decode(encodedChunk);`,
      },
      {
        id: 'webrtc-transform',
        label: 'RTCRtpScriptTransform (Bitstream)',
        lang: 'ts',
        code: `// Runs inside a dedicated Worker BEFORE hardware decode (or AFTER encode)
self.onrtctransform = (event) => {
  const { readable, writable } = event.transformer;
  const inspect = new TransformStream({
    transform(encodedFrame, controller) {
      // encodedFrame.data is raw compressed H.264 / VP9 / AV1 bytes — NOT pixels!
      const bytes = new Uint8Array(encodedFrame.data);
      const isKeyFrame = encodedFrame.type === 'key';
      // Read NAL headers, frame dependencies, or transport metadata here
      controller.enqueue(encodedFrame);
    },
  });
  readable.pipeThrough(inspect).pipeTo(writable);
};`,
      },
    ]);

    const ch2CodeHtml = renderCodeTabs('ch2-worker', [
      {
        id: 'worker',
        label: 'Kinoform · Worker-Isolated Depth Session',
        lang: 'ts',
        code: `// Dedicated Worker owns its own GPUDevice so 17–82 ms ViT passes never stall 120 Hz display.
// Request adapter limits up front so large ONNX weight storage buffers never fail allocation:
const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
const device = await adapter!.requestDevice({
  requiredFeatures: adapter!.features.has('shader-f16') ? ['shader-f16'] : [],
  requiredLimits: {
    maxStorageBufferBindingSize: adapter!.limits.maxStorageBufferBindingSize,
    maxBufferSize: adapter!.limits.maxBufferSize,
  },
});
ort.env.webgpu.device = device;
ort.env.wasm.numThreads = 1; // Never spawn em-pthread sub-workers under COOP/COEP

const session = await ort.InferenceSession.create(modelBytes, {
  executionProviders: ['webgpu'],
  graphOptimizationLevel: 'all',
});

self.onmessage = async ({ data }) => {
  const { frameBitmap, modelSize, seqId } = data; // Full frame resized to modelSize (e.g. 252×252)
  const tensor = packBitmapToNchwFloat32(frameBitmap, modelSize); // FP32 ImageNet mean/std
  try {
    const out = await session.run({ pixel_values: tensor });
    try {
      // WebGPU outputs live in VRAM — always use async getData() (never sync .data)!
      const raw = (await out.predicted_depth.getData()) as Float32Array;
      const depth = normalizeWithEmaBounds(raw); // EMA bounds prevent contrast flicker
      self.postMessage({ type: 'result', seqId, depth }, [depth.buffer]);
    } finally {
      for (const t of Object.values(out)) t.dispose(); // Prevent silent VRAM leaks
    }
  } finally {
    tensor.dispose();
    frameBitmap.close(); // Release GPU-backed ImageBitmap immediately
  }
};`,
      },
      {
        id: 'zerocopy',
        label: 'Alternative · Shared-Device Zero-Copy IO Binding',
        lang: 'ts',
        code: `// Kinoform also supports sharing one GPUDevice directly with ONNX Runtime WebGPU
// (0 CPU readbacks — packDepth.wgsl writes NCHW FP32 straight into modelInputBuf):
ort.env.webgpu.device = gpuDevice;
const session = await ort.InferenceSession.create(modelBytes, {
  executionProviders: ['webgpu'],
  preferredOutputLocation: 'gpu-buffer', // Keep predicted_depth strictly in VRAM!
  graphOptimizationLevel: 'all',
});

const inputTensor = ort.Tensor.fromGpuBuffer(modelInputBuf, {
  dataType: 'float32',
  dims: [1, 3, modelSize, modelSize],
});
try {
  // Tradeoff: zero CPU copies, but heavy ViT compute shares the main GPU queue with display!
  const out = await session.run({ pixel_values: inputTensor });
  const depthGpuBuf = out.predicted_depth.gpuBuffer; // Feed directly into depthBounds.wgsl
  // Dispose out.predicted_depth right after device.queue.submit() consumes depthGpuBuf!
} finally {
  inputTensor.dispose();
}`,
      },
    ]);

    const chAvCodeHtml = renderCodeTabs('ch-av-sync', [
      {
        id: 'audio-master',
        label: 'Audio-Master WebCodecs Sync',
        lang: 'ts',
        code: `// Rule: Audio hardware crystal (AudioContext) is ALWAYS the master clock.
// Present at most ONE frame per VSync; drop stale video frames rather than glitching audio!
function renderVideoAtAudioTime(audioCtx: AudioContext, startAudioTime: number) {
  if (audioCtx.state !== 'running') return; // currentTime freezes while suspended
  const mediaClockUs = (audioCtx.currentTime - startAudioTime) * 1_000_000;

  let frameToDraw: VideoFrame | null = null;
  while (decodedQueue.length > 0) {
    const next = decodedQueue[0];
    const driftMs = (next.timestamp - mediaClockUs) / 1000;
    if (driftMs > 8) break; // Still in the future -> hold current frame on screen

    decodedQueue.shift();
    if (frameToDraw) frameToDraw.close(); // Superseded by a fresher due frame
    frameToDraw = next;
  }

  if (frameToDraw) {
    drawVideoFrameToGpu(frameToDraw);
    frameToDraw.close(); // Always release hardware surface immediately
  }
}`,
      },
      {
        id: 'rvfc-cadence',
        label: 'rVFC Cadence & VFR Telemetry',
        lang: 'ts',
        code: `let lastMediaTime = -1;
let lastPresented = 0;

function onPresented(nowMs: number, meta: VideoFrameCallbackMetadata) {
  if (meta.mediaTime !== lastMediaTime) {
    // True source cadence (works even for variable-frame-rate phone videos!)
    const sourceDeltaMs = lastMediaTime >= 0 ? (meta.mediaTime - lastMediaTime) * 1000 : 0;
    const skippedFrames = Math.max(0, meta.presentedFrames - lastPresented - 1);
    lastMediaTime = meta.mediaTime;
    lastPresented = meta.presentedFrames;
    processNewVideoFrame(video, sourceDeltaMs, skippedFrames);
  }
  video.requestVideoFrameCallback(onPresented);
}`,
      },
    ]);

    const chWorkerCodeHtml = renderCodeTabs('ch-worker-bridge', [
      {
        id: 'transfer',
        label: 'Transferable Zero-Copy Handoff',
        lang: 'ts',
        code: `// BAD: deep-copies 8.3 MB every frame (~500 MB/s memory burn)
worker.postMessage({ pixels: rgbaUint8Array });

// GOOD: O(1) ownership transfer — 0 bytes copied!
// Works with ArrayBuffer, ImageBitmap, VideoFrame, and OffscreenCanvas:
const bitmap = await createImageBitmap(video, { resizeWidth: 320, resizeHeight: 320 });
worker.postMessage({ type: 'frame', bitmap }, [bitmap]); // <-- Transfer list!
// Sender handle is now detached; Worker MUST call bitmap.close() when finished.`,
      },
      {
        id: 'offscreen',
        label: 'OffscreenCanvas in a Worker',
        lang: 'ts',
        code: `// main.ts — transfer canvas control ONCE at startup
const offscreen = canvasEl.transferControlToOffscreen();
renderWorker.postMessage({ canvas: offscreen }, [offscreen]);

// renderWorker.ts — runs its own rAF + WebGPU device completely off main thread!
self.onmessage = async ({ data }) => {
  const ctx = data.canvas.getContext('webgpu');
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  ctx.configure({ device, format: navigator.gpu.getPreferredCanvasFormat() });
  // Even if main-thread JS freezes for 200 ms, this canvas keeps presenting at 120 Hz!
};`,
      },
      {
        id: 'coop-coep',
        label: 'COOP/COEP & Safe WASM Guard',
        lang: 'ts',
        code: `// SharedArrayBuffer & multi-threaded WASM pthreads require BOTH HTTP response headers:
//   Cross-Origin-Opener-Policy: same-origin
//   Cross-Origin-Embedder-Policy: require-corp
//
// WebGPU runs at full speed WITHOUT COOP/COEP (including on default GitHub Pages).
// Inside bundled module Workers, Kinoform also pins numThreads = 1 so COOP/COEP
// never spawns nested em-pthread sub-workers that collide with custom onmessage handlers:
ort.env.wasm.proxy = false;
ort.env.wasm.numThreads = 1;`,
      },
    ]);

    const chGpuCodeHtml = renderCodeTabs('ch-webgpu-mental', [
      {
        id: 'compute',
        label: 'Async WebGPU Compute Submission',
        lang: 'ts',
        code: `// 1. CPU records commands into an encoder (fast, synchronous, zero GPU stall)
const encoder = device.createCommandEncoder();
const pass = encoder.beginComputePass();
pass.setPipeline(myComputePipeline);
pass.setBindGroup(0, myBindGroup);
pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
pass.end();

// 2. Hand command buffer to the GPU queue — returns IMMEDIATELY on the CPU!
device.queue.submit([encoder.finish()]);

// 3. NEVER call await stagingBuf.mapAsync() every frame on the hot path:
//    waiting for GPU->CPU readback drains the pipeline and shatters 120 fps.`,
      },
      {
        id: 'dispatch',
        label: 'Latest-Frame-Wins Worker Dispatch',
        lang: 'ts',
        code: `// Universal pattern: set busy flag SYNCHRONOUSLY before async createImageBitmap()
// so a 120 Hz loop never dispatches overlapping snapshots while the bitmap builds!
let inferBusy = false;

function maybeDispatchFrame(video: HTMLVideoElement, modelSize: number) {
  if (inferBusy) return; // Latest-frame-wins backpressure: 0 queued frames!
  inferBusy = true;

  createImageBitmap(video, {
    resizeWidth: modelSize,
    resizeHeight: modelSize,
    resizeQuality: 'low',
  })
    .then((bitmap) => mlWorker.postMessage({ type: 'infer', bitmap }, [bitmap]))
    .catch(() => { inferBusy = false; });
}

mlWorker.onmessage = ({ data }) => {
  inferBusy = false; // Worker finished -> ready for the next fresh frame
  uploadLatestPredictionToGpu(data.result);
};`,
      },
    ]);

    const chDeliveryCodeHtml = renderCodeTabs('ch-delivery-out', [
      {
        id: 'encoder',
        label: 'WebCodecs VideoEncoder + Backpressure',
        lang: 'ts',
        code: `const encoder = new VideoEncoder({
  output(chunk: EncodedVideoChunk, metadata) {
    // Feed compressed H.264/VP9/AV1 bytes into an MP4/WebM muxer or WebTransport stream
    muxer.addVideoChunk(chunk, metadata);
  },
  error: (err) => console.error('Encode error:', err),
});

encoder.configure({
  codec: 'avc1.640028', // H.264 High Profile Level 4.0
  width: 1920,
  height: 1080,
  bitrate: 6_000_000,
  framerate: 60,
  hardwareAcceleration: 'prefer-hardware',
});

// Use real elapsed microseconds (never frameIndex * 16_667, which drifts on 120 Hz or skips)
const startMs = performance.now();
let encodedCount = 0;
function captureRenderedFrame(gpuCanvas: HTMLCanvasElement) {
  if (encoder.encodeQueueSize >= 4) return; // Backpressure prevents encoder OOM
  const timestampUs = Math.round((performance.now() - startMs) * 1000);
  // Capture synchronously right after GPU queue.submit() in the same frame!
  const frame = new VideoFrame(gpuCanvas, { timestamp: timestampUs });
  encoder.encode(frame, { keyFrame: encodedCount % 120 === 0 });
  encodedCount += 1;
  frame.close();
}`,
      },
      {
        id: 'mediarecorder',
        label: 'MediaRecorder (Safari-Safe Capture)',
        lang: 'ts',
        code: `// High-level one-liner for quick clips; always probe mimeType so Safari doesn't throw!
const stream = canvasEl.captureStream(60);
const mimeType =
  ['video/webm;codecs=vp9', 'video/webm', 'video/mp4'].find((m) =>
    MediaRecorder.isTypeSupported(m),
  ) ?? '';

const recorder = new MediaRecorder(stream, {
  ...(mimeType ? { mimeType } : {}),
  videoBitsPerSecond: 5_000_000,
});
const chunks: Blob[] = [];
recorder.ondataavailable = (e) => { if (e.data.size > 0) chunks.push(e.data); };
recorder.onstop = () => saveBlob(new Blob(chunks, { type: recorder.mimeType }), 'clip');
recorder.start(1000); // Emit 1s slices so large recordings can stream to OPFS/IndexedDB`,
      },
    ]);

    const ch3CodeHtml = renderCodeTabs('ch3-warp', [
      {
        id: 'project',
        label: 'warpDepth.wgsl · 1-Hop Catch-Up & Project',
        lang: 'wgsl',
        code: `// 1. When late Depth(T0) arrives at T4: warp ONCE by inFlightAccum -> crisp anchorDepth
@compute @workgroup_size(8, 8)
fn catchUpAnchor(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; } // Required for non-multiple-of-8 sizes (320×180)
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(f32(params.width), f32(params.height));
  let accumFlow = textureSampleLevel(accumFlowTex, linearSampler, uv, 0.0).xy;
  let srcUv = clamp(uv - clamp(accumFlow * params.advectGain, vec2(-0.25), vec2(0.25)), vec2(0.0), vec2(1.0));
  textureStore(dstDepthTex, vec2<i32>(gid.xy), sampleDepthEdgePreserving(srcDepthTex, srcUv));
}

// 2. Every 120 Hz frame: warp anchorDepth ONCE by sinceAnchorAccum (zero recursive blur!)
@compute @workgroup_size(8, 8)
fn projectDepth(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(f32(params.width), f32(params.height));
  let v = clamp(textureSampleLevel(accumFlowTex, linearSampler, uv, 0.0).xy * params.advectGain, vec2(-0.25), vec2(0.25));
  let warpedAnchor = sampleDepthEdgePreserving(srcDepthTex, clamp(uv - v, vec2(0.0), vec2(1.0)));
  let prevWarped = textureSampleLevel(prevDisplayTex, linearSampler, uv, 0.0);
  // 4-frame initial crossfade (alpha=0.32 for frames < 4, then 0.58 EMA) eliminates residual pop
  textureStore(dstDepthTex, vec2<i32>(gid.xy), mix(prevWarped, warpedAnchor, params.blendAlpha));
}`,
      },
      {
        id: 'edge-sample',
        label: 'Edge-Preserving Depth Sampler',
        lang: 'wgsl',
        code: `// Bilinear filtering across a sharp foreground/background jump creates "flying pixels".
// Blend smoothly on continuous surfaces, snap to nearest texel across depth cliffs:
let dMin = min(min(s00.r, s10.r), min(s01.r, s11.r));
let dMax = max(max(s00.r, s10.r), max(s01.r, s11.r));
let span = dMax - dMin;

let edgeWeight = smoothstep(0.06, 0.16, span);
let d = mix(clamp(lin.r, dMin, dMax), nearest.r, edgeWeight);`,
      },
    ]);

    const ch4CodeHtml = renderCodeTabs('ch4-optics', [
      {
        id: 'refract',
        label: 'render.wgsl · Sobel Phase Refraction',
        lang: 'wgsl',
        code: `// Treat 3x3 Sobel depth gradients as a programmable refractive surface normal
let grad = sobelDepthGradient(uv);
let normal = normalize(vec3<f32>(-grad.x * 4.5, -grad.y * 4.5, 0.42));

// Chromatic dispersion restricted strictly to steep depth & silhouette boundaries
let edgeMask = smoothstep(0.012, 0.075, length(grad));
let dispDir = normal.xy * (0.0085 * u.intensity * edgeMask);
let baseOffset = normal.xy * (0.026 * u.intensity);

let r = textureSample(frameTex, linearSampler, clamp(uv + baseOffset + dispDir, vec2(0.0), vec2(1.0))).r;
let g = textureSample(frameTex, linearSampler, clamp(uv + baseOffset,           vec2(0.0), vec2(1.0))).g;
let b = textureSample(frameTex, linearSampler, clamp(uv + baseOffset - dispDir, vec2(0.0), vec2(1.0))).b;`,
      },
      {
        id: 'contours',
        label: 'render.wgsl · fwidth() Isolines & draw(3)',
        lang: 'wgsl',
        code: `// One oversized clipped triangle (draw(3)) avoids diagonal 2x2 pixel-quad seam waste:
@vertex
fn vsMain(@builtin(vertex_index) vid: u32) -> VsOut {
  var pos = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  return VsOut(vec4(pos[vid], 0.0, 1.0), vec2(pos[vid].x * 0.5 + 0.5, 0.5 - pos[vid].y * 0.5));
}

// Screen-space derivative fwidth(phase) keeps topographic contours razor-sharp at any DPI:
fn contourLine(phase: f32, fw: f32, halfWidth: f32) -> f32 {
  let px = abs(fract(phase - 0.5) - 0.5) / max(fw, 0.0025);
  let aa = 1.0 - smoothstep(halfWidth, halfWidth + 1.05, px);
  return aa * smoothstep(0.0008, 0.006, fw) * (1.0 - smoothstep(0.55, 1.15, fw));
}`,
      },
    ]);

    const ch5CodeHtml = renderCodeTabs('ch5-cascade', [
      {
        id: 'roicrop',
        label: 'roiCrop.wgsl · VRAM ROI Crop Kernel',
        lang: 'wgsl',
        code: shaderSource,
      },
      {
        id: 'boxpack',
        label: 'BoxBuffer Packing · 16-Byte Aligned (256 B)',
        lang: 'ts',
        code: `// YOLOv8n emits [1, 84, 8400] candidates. After confidence thresholding + IoU NMS,
// pack top 8 boxes into 16 x vec4<f32> = 256 bytes (16-byte WGSL storage aligned):
const boxBuffer = new Float32Array(8 * 8); // 64 floats = 256 bytes total
for (let i = 0; i < Math.min(8, topBoxes.length); i++) {
  const b = topBoxes[i];
  boxBuffer[i * 8 + 0] = b.x0;      // boxes[i*2].x (normalized UV)
  boxBuffer[i * 8 + 1] = b.y0;      // boxes[i*2].y
  boxBuffer[i * 8 + 2] = b.x1;      // boxes[i*2].z
  boxBuffer[i * 8 + 3] = b.y1;      // boxes[i*2].w
  boxBuffer[i * 8 + 4] = b.score;   // boxes[i*2+1].x
  boxBuffer[i * 8 + 5] = b.classId; // boxes[i*2+1].y
}
device.queue.writeBuffer(boxesBuf, 0, boxBuffer); // 256 bytes — zero pixel copies!`,
      },
    ]);

    return `
      <nav class="story-toc" aria-label="Guide chapters">
        <div class="story-toc-inner">
          <div class="story-toc-group">
            <span class="story-toc-part">PART I · BROWSER VIDEO</span>
            <a href="#story-ch1" class="story-toc-link active" data-toc-target="story-ch1">01 Frames</a>
            <a href="#story-ch2-av" class="story-toc-link" data-toc-target="story-ch2-av">02 Clocks &amp; A/V</a>
            <a href="#story-ch3-threads" class="story-toc-link" data-toc-target="story-ch3-threads">03 Threads</a>
            <a href="#story-ch4-gpu" class="story-toc-link" data-toc-target="story-ch4-gpu">04 Browser GPU</a>
            <a href="#story-ch5-delivery" class="story-toc-link" data-toc-target="story-ch5-delivery">05 Delivery</a>
          </div>
          <span class="story-toc-sep" aria-hidden="true"></span>
          <div class="story-toc-group">
            <span class="story-toc-part is-case">PART II · KINOFORM</span>
            <a href="#story-ch6-live" class="story-toc-link" data-toc-target="story-ch6-live">06 Dual-Lane</a>
            <a href="#story-ch7-sync" class="story-toc-link" data-toc-target="story-ch7-sync">07 Time-Travel</a>
            <a href="#story-ch8-optics" class="story-toc-link" data-toc-target="story-ch8-optics">08 Phase Optics</a>
            <a href="#story-ch9-cascade" class="story-toc-link" data-toc-target="story-ch9-cascade">09 Cascades</a>
            <a href="#story-ch10-cabinet" class="story-toc-link" data-toc-target="story-ch10-cabinet">10 Cabinet</a>
          </div>
        </div>
      </nav>

      <article class="story-article">
        <header class="story-hero">
          <div class="story-eyebrow">
            <svg viewBox="0 0 24 24" width="15" height="15" fill="none" aria-hidden="true">
              <circle cx="12" cy="12" r="2" fill="currentColor" />
              <path d="M12 6 A6 6 0 0 1 18 12" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" opacity="0.85" />
              <path d="M12 18 A6 6 0 0 1 6 12" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" opacity="0.85" />
              <path d="M12 2.6 A9.4 9.4 0 0 1 20.4 7.8" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" opacity="0.5" />
              <path d="M12 21.4 A9.4 9.4 0 0 1 3.6 16.2" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" opacity="0.5" />
            </svg>
            <span>AN INTERACTIVE FIELD GUIDE TO BROWSER VIDEO &amp; WEBGPU</span>
          </div>

          <h1 class="story-title">How Video Actually Works Inside a Web Browser</h1>

          <p class="story-lead">
            Tracing one frame from compressed MP4 bytes, YUV planes, hardware clocks, Web Workers, and WebGPU command queues —
            to a live 120 fps vision pipeline running on your own GPU.
          </p>

          <div class="story-prose" style="margin-top: 24px;">
            <p>
              For ordinary playback, <code>&lt;video&gt;</code> conceals an intricate machine behind a single tag: point it at a URL, press play, and the browser handles the rest out of sight.
              The moment you try to scrub to an exact frame, feed live camera pixels into a shader, export an edited movie, or run local computer vision at display rate, that abstraction breaks open — frames stall, audio drifts out of step, and GPU memory fills without raising a JavaScript error.
            </p>
            <p>
              Nothing happening inside the tab is mysterious; it is a physical pipeline of container tables, hardware decoder pools, quartz clocks, thread boundaries, and GPU queues.
              <strong>Part I (Chapters 01–05)</strong> maps that universal machinery in full, following a single frame journey from its first byte on disk back out to an encoded file or network wire.
              <strong>Part II (Chapters 06–10)</strong> wires those same primitives into <strong>Kinoform</strong>, running live WebGPU shaders and neural models directly on your hardware inside this page.
            </p>
          </div>
        </header>

        <div class="story-act-banner">
          <span class="story-act-kicker">PART I · BROWSER FOUNDATIONS</span>
          <h2 class="story-act-title">The Browser Video Machine</h2>
          <p class="story-act-desc">
            Before pixels reach a screen — or leave the browser again — every frame moves through five physical stages inside the tab: the container and hardware surface, the presentation clocks, the thread boundary, the GPU command queue, and the outbound encoder. Follow one frame along that path, starting at byte zero.
          </p>
        </div>

        <!-- ===============================================================
             CHAPTER 01 — A Frame Is Not an Image
             =============================================================== -->
        <section class="story-chapter" id="story-ch1">
          <h2 class="story-h2">
            <span class="story-chapter-num">01</span>A Frame Is Not an Image
          </h2>

          <p>
            A video file is <strong>not</strong> a stack of finished images waiting for JavaScript to read, and even a freshly decoded frame is <strong>not</strong> an array of red, green, and blue pixels.
          </p>

          <p>
            One piece of arithmetic explains why. A single uncompressed 1080p RGBA image occupies
            <code>1920 × 1080 × 4 = 8.29 MB</code>. At <code>60 fps</code>, raw pixels demand
            <strong>498 MB/s</strong> (~4 Gbps) — one minute would fill <strong>30 GB</strong> of disk and saturate a gigabit link four times over.
            Video becomes tractable only because the browser moves each frame through a strict chain of compressed, subsampled, and GPU-resident representations. Most browser video failures happen right where code mistakes one layer for another.
          </p>

          <h3 class="story-h3">1. Following One File From Byte 0 to <code>t = 4.20 s</code></h3>

          <p>
            To watch those layers work together in sequence, follow one concrete moment: you open a 10-second, 30 fps, <code>14.8 MB</code> file named <code>clip.mp4</code> in a browser, press Play, and drag the scrubber straight to <strong><code>t = 4.20 s</code></strong>, which lands on frame <code>#126</code>.
          </p>

          <p>
            <strong>Step 1 — Byte 0 and the O(1) skip.</strong>
            An MP4 file built to the <code>ISO BMFF</code> specification is a recursive tree of self-describing <strong>boxes</strong>, historically called atoms. Every box opens with an <strong>8-byte big-endian header</strong>: a 4-byte unsigned <code>size</code> followed by a 4-byte ASCII <code>FourCC</code> name. Reading bytes <code>0..7</code> of <code>clip.mp4</code> reveals <code>size = 32</code> and <code>type = 'ftyp'</code>, a small placard declaring the container brand. At byte <code>32</code>, the next 8 bytes announce <code>type = 'mdat'</code> with <code>size = 14,800,000</code>. That <code>mdat</code> box holds 99.8% of the file’s compressed video and audio packets, yet the browser cannot decode a single byte of it without an index. Because the box header states its own length up front, the parser skips all 14.8 MB in a single <code>O(1)</code> addition — <code>pos += size</code> — and lands straight on byte <code>14,800,032</code>: the <strong><code>moov</code></strong> table of contents.
          </p>

          <p>
            That single jump explains two familiar playback behaviors right away. First, because an encoder does not know every frame’s final byte length until the pass finishes, most encoders write <code>moov</code> at the <em>end</em> of the file, forcing the browser to pause and fire a second HTTP Range request to the tail before decoding frame 1. Remuxing with <code>-movflags +faststart</code> moves <code>moov</code> ahead of <code>mdat</code> and shifts every chunk offset inside <code>moov</code>’s <code>stco</code>/<code>co64</code> tables forward by <code>sizeof(moov)</code>, so playback begins on the initial HTTP response. Second, live streaming formats such as MSE, HLS, and DASH — along with crash-safe recorders — cannot wait for a global index at all, so they emit <strong>fragmented MP4 (<code>fMP4</code>)</strong>: a compact <code>init moov</code> followed by self-contained <code>moof</code> and <code>mdat</code> chapters.
          </p>

          <figure class="story-diagram-card">
            <svg class="story-svg-diagram" viewBox="0 0 840 292" role="img" aria-label="Concrete 8-byte hex header of an MP4 mdat box followed by the parser O(1) jump over 14.8 MB to reach moov, contrasted with faststart and fragmented fMP4">
              <defs>
                <marker id="kf-arr-b0-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#b6382b" />
                </marker>
              </defs>

              <!-- BAND 1: Literal 8-Byte Hex Ruler -->
              <text x="18" y="20" class="dg-eyebrow" fill="#1f5673">PLATE 1.1 · LITERAL 8-BYTE BOX HEADER (AT BYTE 32) &amp; THE O(1) SKIP</text>

              <!-- Bytes 0..3: Big-endian uint32 size = 0x00E1D480 (14,800,000) -->
              <rect x="18" y="34" width="44" height="34" rx="2" fill="rgba(150,96,26,0.12)" stroke="#96601a" />
              <text x="40" y="55" text-anchor="middle" class="dg-title" fill="#96601a">00</text>
              <rect x="66" y="34" width="44" height="34" rx="2" fill="rgba(150,96,26,0.12)" stroke="#96601a" />
              <text x="88" y="55" text-anchor="middle" class="dg-title" fill="#96601a">E1</text>
              <rect x="114" y="34" width="44" height="34" rx="2" fill="rgba(150,96,26,0.12)" stroke="#96601a" />
              <text x="136" y="55" text-anchor="middle" class="dg-title" fill="#96601a">D4</text>
              <rect x="162" y="34" width="44" height="34" rx="2" fill="rgba(150,96,26,0.12)" stroke="#96601a" />
              <text x="184" y="55" text-anchor="middle" class="dg-title" fill="#96601a">80</text>

              <!-- Bytes 4..7: ASCII FourCC 'm''d''a''t' -->
              <rect x="218" y="34" width="44" height="34" rx="2" fill="rgba(102,68,120,0.12)" stroke="#664478" />
              <text x="240" y="55" text-anchor="middle" class="dg-title" fill="#664478">6D</text>
              <rect x="266" y="34" width="44" height="34" rx="2" fill="rgba(102,68,120,0.12)" stroke="#664478" />
              <text x="288" y="55" text-anchor="middle" class="dg-title" fill="#664478">64</text>
              <rect x="314" y="34" width="44" height="34" rx="2" fill="rgba(102,68,120,0.12)" stroke="#664478" />
              <text x="336" y="55" text-anchor="middle" class="dg-title" fill="#664478">61</text>
              <rect x="362" y="34" width="44" height="34" rx="2" fill="rgba(102,68,120,0.12)" stroke="#664478" />
              <text x="384" y="55" text-anchor="middle" class="dg-title" fill="#664478">74</text>

              <!-- Payload block -->
              <rect x="418" y="34" width="404" height="34" rx="2" fill="#f4f0e8" stroke="#cfc8ba" stroke-dasharray="4 3" />
              <text x="620" y="55" text-anchor="middle" class="dg-sub">… 14,799,992 bytes of compressed NAL packets (or child boxes) …</text>

              <!-- Under-brackets -->
              <path d="M18 74 L18 80 L206 80 L206 74" fill="none" stroke="#96601a" stroke-width="1.2" />
              <text x="112" y="96" text-anchor="middle" class="dg-micro" fill="#96601a">uint32 BE = 14,800,000 bytes</text>

              <path d="M218 74 L218 80 L406 80 L406 74" fill="none" stroke="#664478" stroke-width="1.2" />
              <text x="312" y="96" text-anchor="middle" class="dg-micro" fill="#664478">ASCII FourCC = 'm' 'd' 'a' 't'</text>

              <text x="620" y="96" text-anchor="middle" class="dg-sub">size == 1 ⇒ bytes 8..15 hold uint64 largesize (&gt; 4 GiB)</text>

              <line x1="18" y1="112" x2="822" y2="112" stroke="#d5cfc2" stroke-width="1" />

              <!-- BAND 2: Byte-0 Jump over mdat -->
              <text x="18" y="132" class="dg-micro" fill="#b6382b">TRAILING moov (DEFAULT) — PARSER JUMPS OVER MDAT IN ONE ADDITION (EXTRA HTTP RANGE FETCH)</text>

              <path d="M92 184 Q346 136, 602 182" class="dg-wire" stroke="#b6382b" stroke-dasharray="4 3" marker-end="url(#kf-arr-b0-r)" />
              <rect x="234" y="148" width="224" height="18" rx="1" fill="#f9f6f0" stroke="rgba(182,56,43,0.45)" />
              <text x="346" y="160" text-anchor="middle" class="dg-micro" fill="#b6382b">pos += 14,800,000 (O(1) skip)</text>

              <rect x="18" y="186" width="54" height="28" rx="2" class="dg-box" stroke="#1f5673" />
              <text x="45" y="204" text-anchor="middle" class="dg-micro" fill="#1f5673">ftyp</text>
              <rect x="76" y="186" width="462" height="28" rx="2" class="dg-box" stroke="#cfc8ba" />
              <text x="307" y="204" text-anchor="middle" class="dg-sub">mdat · 14.8 MB compressed payload</text>
              <rect x="542" y="186" width="144" height="28" rx="2" fill="rgba(182,56,43,0.10)" stroke="#b6382b" />
              <text x="614" y="204" text-anchor="middle" class="dg-micro" fill="#b6382b">moov · 18 KB</text>
              <text x="696" y="204" class="dg-sub" fill="#b6382b">2nd HTTP round-trip</text>

              <text x="18" y="227" class="dg-micro" fill="#6c675d">byte 0</text>
              <text x="76" y="227" class="dg-micro" fill="#6c675d">byte 32</text>
              <text x="542" y="227" class="dg-micro" fill="#b6382b">byte 14,800,032</text>

              <!-- Row B: Fast-start & fMP4 -->
              <text x="18" y="252" class="dg-micro" fill="#246850">FAST-START (+faststart) &amp; FRAGMENTED STREAMING (fMP4)</text>
              <rect x="18" y="260" width="44" height="24" rx="2" class="dg-box" stroke="#1f5673" />
              <text x="40" y="276" text-anchor="middle" class="dg-micro" fill="#1f5673">ftyp</text>
              <rect x="66" y="260" width="98" height="24" rx="2" fill="rgba(36,104,80,0.10)" stroke="#246850" />
              <text x="115" y="276" text-anchor="middle" class="dg-micro" fill="#246850">moov (32)</text>
              <rect x="168" y="260" width="204" height="24" rx="2" class="dg-box" stroke="#cfc8ba" />
              <text x="270" y="276" text-anchor="middle" class="dg-sub">mdat (stco += 18 KB)</text>

              <line x1="386" y1="258" x2="386" y2="286" stroke="#d5cfc2" stroke-width="1" />

              <rect x="400" y="260" width="76" height="24" rx="2" fill="rgba(31,86,115,0.10)" stroke="#1f5673" />
              <text x="438" y="276" text-anchor="middle" class="dg-micro" fill="#1f5673">init moov</text>
              <rect x="480" y="260" width="128" height="24" rx="2" class="dg-box" stroke="#96601a" />
              <text x="544" y="276" text-anchor="middle" class="dg-micro" fill="#96601a">moof(trun)+mdat</text>
              <rect x="612" y="260" width="94" height="24" rx="2" class="dg-box" stroke="#96601a" />
              <text x="659" y="276" text-anchor="middle" class="dg-micro" fill="#96601a">moof+mdat</text>
              <text x="716" y="276" class="dg-sub" fill="#96601a">MSE / HLS / live</text>
            </svg>
            <figcaption>
              Reading bytes <code>32..39</code> reveals <code>0x00E1D480</code> (14.8 MB) and <code>'mdat'</code> — letting the parser skip the entire video payload in one addition to locate <code>moov</code>.
            </figcaption>
          </figure>

          ${ch1Mp4CodeHtml}

          <p>
            <strong>Step 2 — Inside <code>moov</code>: checking the silicon and resolving <code>t = 4.20 s</code>.</strong>
            Once the browser fetches those 18 KB of <code>moov</code>, it walks a nested tree of child boxes: a global movie header, <code>mvhd</code>, followed by one <code>trak</code> box per interleaved stream — here, a 48 kHz AAC audio track and our 30 fps video track. Drilling down the video path through <code>trak → mdia → minf → stbl</code> reaches the <strong>Sample Table</strong>, where compact lookup tables answer every question needed to decode <code>t = 4.20 s</code>.
          </p>

          <p>
            First, <strong><code>stsd → avc1 → avcC</code></strong> draws the bright line between a container and the codec inside it. The <code>.mp4</code> envelope knows nothing about pixel compression — it can wrap H.264 (<code>avc1</code>), HEVC (<code>hvc1</code>), AV1 (<code>av01</code>), or VP9 (<code>vp09</code>) interchangeably, which is why probing only <code>canPlayType('video/mp4')</code> tells you almost nothing. Inside <code>stsd</code> sits the exact <strong>codec profile, level, and bit-depth string</strong> that OS hardware silicon inspects: <code>avc1.640028</code> names 8-bit H.264 High Profile Level 4.0 and decodes in hardware nearly everywhere, whereas 10-bit <code>avc1.6E0028</code> is turned away by many hardware decoders. Alongside that tag, the <code>avcC</code> box holds the out-of-band setup headers required to configure the decoder chip before frame 1: the <strong><code>SPS</code></strong>, which declares frame dimensions, <code>4:2:0</code> chroma subsampling, bit depth, and the reference-frame limit, and the <strong><code>PPS</code></strong>, which configures entropy coding and quantization rules.
          </p>

          <p>
            With the decoder configured, the timing and byte tables resolve our scrub target. First, <strong><code>stts</code></strong> and <strong><code>ctts</code></strong> map <code>t = 4.20 s</code> onto <strong>frame <code>#126</code></strong>. Next, the sync table <strong><code>stss</code></strong> reveals that frame <code>#126</code> cannot stand alone — the nearest preceding keyframe is <strong><code>IDR #90</code></strong> at <code>t = 3.00 s</code>. Finally, <strong><code>stsc</code></strong>, <strong><code>stsz</code></strong>, and <strong><code>stco</code></strong> (or 64-bit <code>co64</code>) turn frames <code>#90..#126</code> into exact <code>(byteOffset, byteLength)</code> slices inside <code>mdat</code>.
          </p>

          <figure class="story-diagram-card">
            <svg class="story-svg-diagram" viewBox="0 0 840 274" role="img" aria-label="Three-column flow from scrubber at t equals 4.20 seconds through moov sample table lookups to exact hex byte offsets in mdat">
              <defs>
                <marker id="kf-arr-mp4-c" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#1f5673" />
                </marker>
                <marker id="kf-arr-mp4-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#246850" />
                </marker>
                <marker id="kf-arr-mp4-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#96601a" />
                </marker>
              </defs>

              <text x="18" y="20" class="dg-eyebrow" fill="#664478">PLATE 1.2 · HOW MOOV MAPS t = 4.20 s → HARDWARE CHECK &amp; HEX BYTES IN MDAT</text>

              <!-- COLUMN 1: Scrubber Input & Codec Admission Gate -->
              <rect x="18" y="38" width="174" height="92" rx="2" fill="#f4f0e8" stroke="#1f5673" />
              <text x="30" y="57" class="dg-micro" fill="#1f5673">USER SCRUBS TO</text>
              <text x="30" y="80" class="dg-title" fill="#171614">t = 4.20 s</text>
              <!-- Mini timeline scrubber track -->
              <line x1="30" y1="104" x2="178" y2="104" stroke="#cfc8ba" stroke-width="3" stroke-linecap="round" />
              <line x1="30" y1="104" x2="94" y2="104" stroke="#1f5673" stroke-width="3" stroke-linecap="round" />
              <circle cx="94" cy="104" r="5" fill="#1f5673" stroke="#f9f6f0" stroke-width="1.5" />
              <text x="30" y="121" class="dg-micro" fill="#6c675d">0 s</text>
              <text x="178" y="121" text-anchor="end" class="dg-micro" fill="#6c675d">10.0 s · 30 fps</text>

              <!-- Hardware Gate -->
              <rect x="18" y="144" width="174" height="110" rx="2" fill="#f4f0e8" stroke="#664478" />
              <text x="30" y="162" class="dg-micro" fill="#664478">HW SILICON GATE</text>
              <rect x="28" y="172" width="154" height="24" rx="1" fill="rgba(36,104,80,0.12)" stroke="#246850" />
              <text x="105" y="188" text-anchor="middle" class="dg-micro" fill="#246850">avc1.640028 (8b) ✓</text>
              <rect x="28" y="202" width="154" height="24" rx="1" fill="rgba(182,56,43,0.10)" stroke="#b6382b" />
              <text x="105" y="218" text-anchor="middle" class="dg-micro" fill="#b6382b">avc1.6E0028 (10b) ✕</text>
              <text x="30" y="244" class="dg-sub">Profile string ≠ ".mp4"</text>

              <!-- Arrow Col 1 -> Col 2 -->
              <path d="M192 84 L228 84" class="dg-wire" stroke="#1f5673" marker-end="url(#kf-arr-mp4-c)" />

              <!-- COLUMN 2: moov -> stbl (3 Spacious Lookup Cards) -->
              <rect x="232" y="38" width="300" height="216" rx="2" fill="#f4f0e8" stroke="#664478" stroke-width="1.2" />
              <text x="244" y="56" class="dg-micro" fill="#664478">moov → trak → mdia → minf → stbl</text>

              <!-- Lookup 1 -->
              <rect x="244" y="68" width="276" height="50" rx="2" fill="#f9f6f0" stroke="#664478" />
              <text x="256" y="86" class="dg-title" fill="#664478">1. stsd → avcC</text>
              <text x="256" y="105" class="dg-sub">Reads codec string + SPS/PPS headers</text>

              <!-- Lookup 2 -->
              <rect x="244" y="128" width="276" height="54" rx="2" fill="#f9f6f0" stroke="#246850" />
              <text x="256" y="146" class="dg-title" fill="#246850">2. stts + ctts + stss</text>
              <text x="256" y="166" class="dg-sub">4.20 s = #126 → rewind to IDR #90</text>

              <!-- Lookup 3 -->
              <rect x="244" y="192" width="276" height="50" rx="2" fill="#f9f6f0" stroke="#96601a" />
              <text x="256" y="210" class="dg-title" fill="#96601a">3. stsc + stsz + stco</text>
              <text x="256" y="229" class="dg-sub">#90..#126 → exact (offset, len) in mdat</text>

              <!-- COLUMN 3: mdat Byte Arena (DTS Wire Order) -->
              <rect x="582" y="38" width="240" height="216" rx="2" fill="#f4f0e8" stroke="#b6ae9e" stroke-width="1.2" />
              <text x="594" y="56" class="dg-title" fill="#171614">mdat (DTS Wire Order)</text>

              <rect x="594" y="68" width="216" height="28" rx="1" fill="rgba(36,104,80,0.12)" stroke="#246850" />
              <text x="604" y="86" class="dg-micro" fill="#246850">0x412000  [IDR #90 · 142 KB]</text>

              <text x="702" y="114" text-anchor="middle" class="dg-sub">⋮  34 ancestor frames (#91..#124)</text>

              <rect x="594" y="126" width="216" height="28" rx="1" fill="rgba(31,86,115,0.08)" stroke="#1f5673" />
              <text x="604" y="144" class="dg-micro" fill="#1f5673">0x4C8100  [P #127 · 19 KB] (first)</text>

              <rect x="594" y="160" width="216" height="26" rx="1" fill="#f9f6f0" stroke="#cfc8ba" />
              <text x="604" y="177" class="dg-micro" fill="#6c675d">0x4CCD00  [B #125 · 6 KB]</text>

              <rect x="594" y="192" width="216" height="30" rx="1" fill="rgba(150,96,26,0.15)" stroke="#96601a" stroke-width="1.4" />
              <text x="604" y="211" class="dg-micro" fill="#96601a">0x4CE500  [B #126 · 7 KB] ← 4.20s</text>

              <text x="702" y="241" text-anchor="middle" class="dg-micro" fill="#6c675d">P #127 is stored BEFORE B #126</text>

              <!-- Clean gutter arrows Col 2 -> Col 3 -->
              <path d="M520 155 C554 155, 556 82, 590 82" class="dg-wire" stroke="#246850" stroke-dasharray="3 2" marker-end="url(#kf-arr-mp4-g)" />
              <path d="M520 217 C554 217, 558 207, 590 207" class="dg-wire" stroke="#96601a" marker-end="url(#kf-arr-mp4-a)" />
            </svg>
            <figcaption>
              Left to right: scrubbing to <code>4.20 s</code> walks three <code>stbl</code> tables to resolve concrete hex byte slices inside <code>mdat</code> — notice future reference <code>P #127</code> sits ahead of <code>B #126</code> on disk.
            </figcaption>
          </figure>

          <p>
            <strong>Step 3 — Handing packets to silicon (<code>AVCC</code> vs. <code>Annex B</code>).</strong>
            Now the demuxer slices compressed <strong>NAL units</strong> out of <code>mdat</code> — 100× to 300× smaller than raw pixels — and hands them to <code>VideoDecoder</code>. A sharp wire-format split sits directly across this boundary. Because MP4 already keeps <code>SPS</code> and <code>PPS</code> inside <code>moov</code>, it strips them from the video payload and prefixes each NAL in <code>mdat</code> with a 4-byte length in <strong>AVCC format</strong>, so you <em>must</em> supply <code>avcC</code> via <code>VideoDecoderConfig.description</code>. Raw bitstreams and live WebRTC feeds have no <code>moov</code> crate at all; instead, they delimit NALs with <code>0x00000001</code> start codes and repeat <code>SPS</code> and <code>PPS</code> inline before every keyframe in <strong>Annex B format</strong>, requiring you to <em>omit</em> <code>description</code>. Pair AVCC bytes with an Annex B configuration — or the reverse — and the decoder rejects the stream with <code>EncodingError</code> or halts without emitting frames.
          </p>

          <figure class="story-diagram-card">
            <svg class="story-svg-diagram" viewBox="0 0 840 206" role="img" aria-label="Full-width byte comparison of MP4 AVCC length-prefixed framing with out-of-band avcC versus WebRTC Annex B inline start codes">
              <defs>
                <marker id="kf-arr-ch1-p" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#664478" />
                </marker>
              </defs>

              <text x="18" y="20" class="dg-eyebrow" fill="#664478">PLATE 1.3 · TWO WIRE LANGUAGES — AVCC (MP4 HAS MOOV) VS. ANNEX B (NO MOOV)</text>

              <!-- Track A: AVCC -->
              <text x="18" y="46" class="dg-micro" fill="#1f5673">A. AVCC (clip.mp4 mdat) — 4-byte big-endian NAL lengths · SPS/PPS live out-of-band in moov.avcC</text>
              <rect x="18" y="56" width="144" height="36" rx="2" fill="rgba(102,68,120,0.10)" stroke="#664478" />
              <text x="90" y="72" text-anchor="middle" class="dg-micro" fill="#664478">moov.avcC</text>
              <text x="90" y="86" text-anchor="middle" class="dg-sub">[SPS] [PPS]</text>

              <path d="M162 74 L188 74" class="dg-wire" stroke="#664478" marker-end="url(#kf-arr-ch1-p)" />

              <rect x="192" y="56" width="76" height="36" rx="2" fill="rgba(150,96,26,0.10)" stroke="#96601a" />
              <text x="230" y="72" text-anchor="middle" class="dg-micro" fill="#96601a">00 02 38 00</text>
              <text x="230" y="86" text-anchor="middle" class="dg-sub">142 KB</text>

              <rect x="270" y="56" width="68" height="36" rx="2" fill="rgba(36,104,80,0.12)" stroke="#246850" />
              <text x="304" y="78" text-anchor="middle" class="dg-micro" fill="#246850">IDR #90</text>

              <rect x="344" y="56" width="76" height="36" rx="2" fill="rgba(150,96,26,0.10)" stroke="#96601a" />
              <text x="382" y="72" text-anchor="middle" class="dg-micro" fill="#96601a">00 00 4C 00</text>
              <text x="382" y="86" text-anchor="middle" class="dg-sub">19 KB</text>

              <rect x="422" y="56" width="62" height="36" rx="2" class="dg-box" stroke="#1f5673" />
              <text x="453" y="78" text-anchor="middle" class="dg-micro" fill="#1f5673">P #127</text>

              <rect x="490" y="56" width="76" height="36" rx="2" fill="rgba(150,96,26,0.10)" stroke="#96601a" />
              <text x="528" y="72" text-anchor="middle" class="dg-micro" fill="#96601a">00 00 1C 00</text>
              <text x="528" y="86" text-anchor="middle" class="dg-sub">7 KB</text>

              <rect x="568" y="56" width="62" height="36" rx="2" class="dg-box" stroke="#96601a" />
              <text x="599" y="78" text-anchor="middle" class="dg-micro" fill="#96601a">B #126</text>

              <rect x="642" y="56" width="180" height="36" rx="2" fill="rgba(31,86,115,0.08)" stroke="#1f5673" />
              <text x="732" y="72" text-anchor="middle" class="dg-micro" fill="#1f5673">config.description</text>
              <text x="732" y="86" text-anchor="middle" class="dg-sub">= avcCBytes ✓</text>

              <line x1="18" y1="112" x2="822" y2="112" stroke="#d5cfc2" stroke-width="1" />

              <!-- Track B: Annex B -->
              <text x="18" y="136" class="dg-micro" fill="#96601a">B. ANNEX B (WebRTC / raw stream) — No moov crate, so 0x00000001 start codes &amp; SPS/PPS travel inline</text>

              <rect x="18" y="146" width="80" height="36" rx="2" fill="rgba(182,56,43,0.10)" stroke="#b6382b" />
              <text x="58" y="168" text-anchor="middle" class="dg-micro" fill="#b6382b">00 00 00 01</text>
              <rect x="100" y="146" width="44" height="36" rx="2" fill="rgba(102,68,120,0.10)" stroke="#664478" />
              <text x="122" y="168" text-anchor="middle" class="dg-micro" fill="#664478">SPS</text>

              <rect x="150" y="146" width="80" height="36" rx="2" fill="rgba(182,56,43,0.10)" stroke="#b6382b" />
              <text x="190" y="168" text-anchor="middle" class="dg-micro" fill="#b6382b">00 00 00 01</text>
              <rect x="232" y="146" width="44" height="36" rx="2" fill="rgba(102,68,120,0.10)" stroke="#664478" />
              <text x="254" y="168" text-anchor="middle" class="dg-micro" fill="#664478">PPS</text>

              <rect x="282" y="146" width="80" height="36" rx="2" fill="rgba(182,56,43,0.10)" stroke="#b6382b" />
              <text x="322" y="168" text-anchor="middle" class="dg-micro" fill="#b6382b">00 00 00 01</text>
              <rect x="364" y="146" width="76" height="36" rx="2" fill="rgba(36,104,80,0.12)" stroke="#246850" />
              <text x="402" y="168" text-anchor="middle" class="dg-micro" fill="#246850">IDR NAL</text>

              <rect x="446" y="146" width="80" height="36" rx="2" fill="rgba(182,56,43,0.10)" stroke="#b6382b" />
              <text x="486" y="168" text-anchor="middle" class="dg-micro" fill="#b6382b">00 00 00 01</text>
              <rect x="528" y="146" width="66" height="36" rx="2" class="dg-box" stroke="#1f5673" />
              <text x="561" y="168" text-anchor="middle" class="dg-micro" fill="#1f5673">P NAL</text>

              <rect x="606" y="146" width="216" height="36" rx="2" fill="rgba(182,56,43,0.08)" stroke="#b6382b" stroke-dasharray="3 2" />
              <text x="714" y="162" text-anchor="middle" class="dg-micro" fill="#b6382b">Omit config.description</text>
              <text x="714" y="176" text-anchor="middle" class="dg-sub">(mismatch → EncodingError)</text>
            </svg>
            <figcaption>
              MP4’s <code>AVCC</code> uses 4-byte length prefixes (like <code>00 02 38 00</code> = 142 KB) and parks <code>SPS/PPS</code> in <code>moov.avcC</code>; live <code>Annex B</code> streams carry <code>00 00 00 01</code> start codes inline.
            </figcaption>
          </figure>

          <p>
            <strong>Step 4 — Why <code>t = 4.20 s</code> triggers 37 hidden decodes (GOP, <code>IDR</code> &amp; <code>DTS ≠ PTS</code>).</strong>
            Look back at the right column of Plate 1.2: frame <code>#126</code> is a <code>7 KB</code> <strong>B-frame</strong> storing only bi-directional motion residuals that reference both earlier frames and future frame <code>P #127</code>, so the decoder cannot reconstruct it in isolation. Instead, hardware rewinds to <strong><code>IDR #90</code></strong> — an <strong>Instantaneous Decoder Refresh</strong> keyframe and the only boundary guaranteed to flush the <strong>Decoded Picture Buffer (DPB)</strong> so nothing after it reaches back across the cut. An open-GOP plain <code>I</code>-frame provides no such wall, leaving trailing B-frames free to reference frames from the previous GOP. Starting at <code>IDR #90</code>, the silicon decodes 37 preceding frames in wire decode order (<strong>DTS</strong>) — <code>#90..#124</code>, <code>P #127</code>, and <code>B #125</code> — discarding them before frame <code>#126</code> emerges. Because <code>P #127</code> must decode <em>before</em> <code>B #125</code> and <code>B #126</code> reach presentation time (<strong>PTS</strong>), B-frame reordering adds <code>33–133 ms</code> of DPB latency — the reason WebRTC and cloud gaming strip B-frames so that <code>DTS == PTS</code>.
          </p>

          <figure class="story-diagram-card">
            <svg class="story-svg-diagram" viewBox="0 0 840 228" role="img" aria-label="Side-by-side seek timeline comparing a Closed-GOP IDR DPB flush wall with 37 hidden wire-order decodes against an Open-GOP plain I-frame where B91 reaches backwards to P89">
              <defs>
                <marker id="kf-arr-ch1-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#246850" />
                </marker>
                <marker id="kf-arr-ch1-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#1f5673" />
                </marker>
                <marker id="kf-arr-ch1-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#96601a" />
                </marker>
                <marker id="kf-arr-ch1-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#b6382b" />
                </marker>
              </defs>

              <text x="18" y="20" class="dg-eyebrow" fill="#246850">PLATE 1.4 · SCRUBBING TO t = 4.20 s — CLOSED-GOP IDR WALL VS. OPEN-GOP HAZARD</text>

              <!-- Left Card: Closed-GOP IDR -->
              <rect x="18" y="34" width="394" height="182" rx="2" class="dg-box" stroke="#246850" />
              <text x="32" y="54" class="dg-micro" fill="#246850">CLOSED GOP · IDR #90 FLUSHES DPB (SAFE SEEK)</text>

              <!-- Scrubber rewind bracket above frames -->
              <path d="M276 80 L276 70 L144 70 L144 104" fill="none" stroke="#96601a" stroke-width="1.3" stroke-dasharray="3 2" marker-end="url(#kf-arr-ch1-a)" />
              <rect x="164" y="62" width="104" height="15" rx="1" fill="#f9f6f0" />
              <text x="216" y="73" text-anchor="middle" class="dg-micro" fill="#96601a">← rewind 36 fr</text>
              <text x="276" y="96" text-anchor="middle" class="dg-micro" fill="#96601a">4.20 s ▼</text>

              <rect x="32" y="114" width="48" height="36" rx="2" fill="#efeae0" stroke="#cfc8ba" />
              <text x="56" y="136" text-anchor="middle" class="dg-micro" fill="#6c675d">P₈₉</text>

              <!-- Solid DPB Flush Bulkhead -->
              <line x1="98" y1="84" x2="98" y2="176" stroke="#246850" stroke-width="2.4" />
              <rect x="70" y="156" width="56" height="16" rx="1" fill="#f9f6f0" stroke="#246850" />
              <text x="98" y="168" text-anchor="middle" class="dg-micro" fill="#246850">FLUSH</text>

              <rect x="116" y="114" width="56" height="36" rx="2" fill="rgba(36,104,80,0.14)" stroke="#246850" stroke-width="1.5" />
              <text x="144" y="136" text-anchor="middle" class="dg-micro" fill="#246850">IDR₉₀</text>

              <text x="208" y="136" text-anchor="middle" class="dg-sub">· · ·</text>

              <rect x="248" y="114" width="56" height="36" rx="2" fill="rgba(150,96,26,0.14)" stroke="#96601a" stroke-width="1.5" />
              <text x="276" y="136" text-anchor="middle" class="dg-micro" fill="#96601a">B₁₂₆</text>

              <rect x="322" y="114" width="56" height="36" rx="2" fill="rgba(31,86,115,0.10)" stroke="#1f5673" />
              <text x="350" y="136" text-anchor="middle" class="dg-micro" fill="#1f5673">P₁₂₇</text>

              <!-- Clean right-side reference arcs -->
              <path d="M144 150 Q210 176, 270 152" class="dg-wire" stroke="#246850" marker-end="url(#kf-arr-ch1-g)" />
              <path d="M350 150 Q316 174, 282 152" class="dg-wire" stroke="#1f5673" stroke-dasharray="3 2" marker-end="url(#kf-arr-ch1-b)" />

              <text x="32" y="200" class="dg-sub">✓ 0 refs cross IDR wall — decode #90..#125 &amp; P₁₂₇, emit B₁₂₆.</text>

              <!-- Right Card: Open-GOP Plain I-Frame -->
              <rect x="428" y="34" width="394" height="182" rx="2" class="dg-box" stroke="#b6382b" />
              <text x="442" y="54" class="dg-micro" fill="#b6382b">OPEN GOP · PLAIN I #90 (DPB RETAINED)</text>

              <rect x="448" y="114" width="56" height="36" rx="2" fill="rgba(31,86,115,0.10)" stroke="#1f5673" />
              <text x="476" y="136" text-anchor="middle" class="dg-micro" fill="#1f5673">P₈₉</text>

              <!-- Permeable dashed boundary -->
              <line x1="526" y1="84" x2="526" y2="176" stroke="#96601a" stroke-width="1.5" stroke-dasharray="4 3" />
              <rect x="494" y="156" width="64" height="16" rx="1" fill="#f9f6f0" stroke="#96601a" />
              <text x="526" y="168" text-anchor="middle" class="dg-micro" fill="#96601a">NO FLUSH</text>

              <rect x="546" y="114" width="52" height="36" rx="2" fill="rgba(150,96,26,0.12)" stroke="#96601a" />
              <text x="572" y="136" text-anchor="middle" class="dg-micro" fill="#96601a">I₉₀</text>

              <rect x="618" y="114" width="56" height="36" rx="2" fill="rgba(182,56,43,0.14)" stroke="#b6382b" stroke-width="1.5" />
              <text x="646" y="136" text-anchor="middle" class="dg-micro" fill="#b6382b">B₉₁</text>

              <rect x="694" y="114" width="56" height="36" rx="2" fill="rgba(31,86,115,0.10)" stroke="#1f5673" />
              <text x="722" y="136" text-anchor="middle" class="dg-micro" fill="#1f5673">P₉₂</text>

              <!-- Bold red hazard arc leaping cleanly over I90 from P89 to B91 -->
              <path d="M476 114 Q561 60, 642 112" class="dg-wire" stroke="#b6382b" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#kf-arr-ch1-r)" />
              <rect x="509" y="74" width="104" height="17" rx="1" fill="#f9f6f0" stroke="rgba(182,56,43,0.5)" />
              <text x="561" y="86" text-anchor="middle" class="dg-micro" fill="#b6382b">B₉₁ refs P₈₉!</text>

              <text x="442" y="200" class="dg-sub">✗ Splicing at I #90 orphans B #91 (P #89 never decoded).</text>
            </svg>
            <figcaption>
              Only a Closed-GOP <strong>IDR</strong> flushes the hardware DPB; open-GOP <code>I</code>-frames allow trailing <code>B</code>-frames to reach backwards into the previous GOP.
            </figcaption>
          </figure>

          ${ch1SeekCodeHtml}

          <div class="story-specimen-row" aria-label="Chapter 01 interactive micro-programs">
            <a class="story-specimen-plate is-amber" href="./examples/01-mp4-box-inspector.html">
              <div class="story-specimen-kicker">
                <span>INTERACTIVE SPECIMEN 01 · MP4 CONTAINER</span>
                <span class="story-specimen-cta">Launch →</span>
              </div>
              <div class="story-specimen-title">ISO BMFF Byte-Map &amp; +faststart Inspector</div>
              <p class="story-specimen-desc">
                Drop any local <code>.mp4</code>—or toggle <code>+faststart</code> vs. EOF <code>moov</code>—to click through the proportional byte map and trace the live <code>stco → mdat</code> offset arc.
              </p>
            </a>

            <a class="story-specimen-plate is-amber" href="./examples/02-webcodecs-decode-lifecycle.html">
              <div class="story-specimen-kicker">
                <span>INTERACTIVE SPECIMEN 02 · HARDWARE CODEC</span>
                <span class="story-specimen-cta">Launch →</span>
              </div>
              <div class="story-specimen-title">GOP Rewind, VideoDecoder &amp; VideoFrame.close()</div>
              <p class="story-specimen-desc">
                Click any frame on a live 30-frame GOP strip to watch hardware IDR rewind, inspect the 8-slot NV12 VRAM surface pool, and simulate a bounded <code>VideoFrame</code> leak.
              </p>
            </a>
          </div>

          <h3 class="story-h3">2. Decoded Video Isn’t RGB — It’s YUV 4:2:0 (NV12)</h3>

          <p>
            At last, after decoding and discarding frames <code>#90</code> through <code>#125</code> plus <code>P #127</code> in wire order, hardware silicon — Apple VideoToolbox, Windows Media Foundation, or Linux VAAPI — hands back frame <code>#126</code> for <code>t = 4.20 s</code>. Even now, we have not reached an array of RGB pixels. The decoder writes <strong>YUV 4:2:0</strong>, usually in semi-planar <code>NV12</code> layout, built directly around a quirk of the human retina. Because our eyes pack far more luminance receptors than color receptors, the frame keeps a full <code>1920×1080</code> monochrome brightness plane, <strong>Y (Luma)</strong>, at <code>2.07 MB</code>, while sampling its two color-difference planes, <strong>U and V (Chroma)</strong>, at half width and half height — <code>960×540</code> each, or <code>1.04 MB</code> combined.
          </p>

          <p>
            To human vision, quartering chroma resolution looks virtually indistinguishable from full RGB while shrinking every frame from <code>4.0 B/px</code> (<code>8.29 MB</code>) down to <code>1.5 B/px</code> (<code>3.11 MB</code>) — <strong>62% less GPU memory</strong> before a single shader executes. Every stream also tags its color matrix — <code>BT.709</code> for HD, <code>BT.601</code> for SD, or <code>BT.2020</code> for HDR — along with its value range. Broadcast and web video normally encode in <strong>TV Limited Range (16–235)</strong>, an artifact of analog signal headroom and footroom, rather than <strong>Full Range (0–255)</strong>; read a limited-range buffer with a full-range formula and true black washes into muddy gray. Inspect the GOP decode chain in Tab 1 and the NV12 plane decomposition in Tab 2 below:
          </p>

          <div data-sim-host="frame-anatomy"></div>

          <h3 class="story-h3">3. Where a VideoFrame Actually Lives — and Two Hardware Traps</h3>

          <p>
            When the hardware decoder finishes a frame, that <code>NV12</code> image stays parked inside an <strong>OS-managed GPU surface</strong>: an <code>IOSurface</code> on macOS, a <code>D3D11Texture2D</code> on Windows, or a <code>DMA-BUF</code> on Linux.
            JavaScript receives a <code>VideoFrame</code> — a ~100-byte wrapper handle pointing at that surface, <em>not</em> a <code>Uint8Array</code> on the JS heap.
          </p>

          <div class="story-callout">
            <p>
              <strong>Trap 1 — Pool exhaustion (<code>videoFrame.close()</code>).</strong>
              Hardware decoders own a small, fixed pool of OS memory surfaces, often only 8–20 frames deep. Because V8’s garbage collector sees only the tiny ~100-byte JS wrapper rather than the 3 MB GPU surface pinned behind it, GC feels zero memory pressure. Fail to call <code>videoFrame.close()</code> explicitly and the pool fills; once every slot is held, the browser stops delivering frames without throwing an exception.
            </p>
            <p>
              <strong>Trap 2 — The 500 MB/s host readback detour &amp; expiring handles.</strong>
              Calling <code>ctx2d.drawImage()</code> followed by <code>getImageData()</code> forces the GPU to convert <code>NV12 → RGBA</code>, drain its command queue, and copy <strong>8.29 MB per 1080p frame</strong> — roughly <code>~498 MB/s</code> at 60 fps — into JS RAM, crossing PCIe on discrete GPUs or forcing a pipeline stall plus a tiled-YUV-to-linear-RGBA copy into the JS heap even on Apple Silicon unified memory (UMA).
              WebGPU’s <code>device.importExternalTexture()</code> avoids that copy by binding the <code>NV12</code> surface directly to a GPU sampler and executing BT.709 YUV→RGB conversion in hardware. That external handle is transient, however: for <code>&lt;video&gt;</code> sources it expires at the end of the current JavaScript task, and for <code>VideoFrame</code> sources it expires as soon as <code>frame.close()</code> runs, so multi-pass pipelines copy (“blit”) it into a persistent <code>GPUTexture</code> first.
            </p>
          </div>

          <p>
            Toggle the three modes below to watch what happens inside the browser’s decoder pool and GPU/CPU bus under each approach:
          </p>

          <div data-sim-host="frame-pipe"></div>

          <h3 class="story-h3">4. Five Browser APIs, One Pipeline Underneath</h3>

          <p>
            Web video feels fragmented because browsers expose five distinct APIs that look deceptively similar, yet each taps a completely different stage of the pipeline above.
            One cadence mismatch demands special care from the start: <strong>do not drive video ingest or ML inference directly from <code>requestAnimationFrame()</code></strong>.
            A 120 Hz display playing a 30 fps webcam or MP4 runs <code>rAF</code> four times per unique video frame, repeating 75% of your compute on identical pixels.
            Gate <em>new-frame ingest &amp; ML dispatch</em> on <code>video.requestVideoFrameCallback()</code> or a <code>VideoFrame</code> stream, while reserving <code>rAF</code> for continuous 120 Hz visual rendering and shader motion.
          </p>

          <div class="story-table-wrap">
            <table class="story-table" aria-label="Browser video API comparison">
              <thead>
                <tr>
                  <th>Browser API</th>
                  <th>Pipeline Layer</th>
                  <th>Data Unit</th>
                  <th>Worker</th>
                  <th>Key Gotcha</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><code>&lt;video&gt;</code> + <code>rVFC</code></td>
                  <td>Presentation</td>
                  <td><code>HTMLVideoElement</code> + <code>mediaTime</code></td>
                  <td>Main only</td>
                  <td>Syncs to real video cadence instead of duplicate rAF ticks; universal browser support.</td>
                </tr>
                <tr>
                  <td><code>MediaStreamTrackProcessor</code></td>
                  <td>Live capture</td>
                  <td><code>ReadableStream&lt;VideoFrame&gt;</code></td>
                  <td>Yes</td>
                  <td>Zero-main-thread camera/screen frames; must call <code>frame.close()</code>; Chromium + Safari 18+ (Worker only).</td>
                </tr>
                <tr>
                  <td>WebCodecs <code>VideoDecoder</code></td>
                  <td>Codec I/O</td>
                  <td><code>EncodedVideoChunk</code> ↔ <code>VideoFrame</code></td>
                  <td>Yes</td>
                  <td>Frame-accurate scrubbing &amp; editing, but <strong>no built-in demuxer</strong> and manual <code>decodeQueueSize</code> backpressure.</td>
                </tr>
                <tr>
                  <td><code>RTCRtpScriptTransform</code></td>
                  <td>Compressed wire</td>
                  <td><code>RTCEncodedVideoFrame</code> (NAL bytes)</td>
                  <td>Yes</td>
                  <td>Runs <em>before</em> decode (or <em>after</em> encode) on compressed bitstream packets — not pixels.</td>
                </tr>
                <tr>
                  <td>WebGPU <code>importExternalTexture</code></td>
                  <td>GPU Sampler</td>
                  <td><code>GPUExternalTexture</code> (HW NV12→RGB)</td>
                  <td>Yes</td>
                  <td>Zero-copy GPU ingest with automatic color-space handling; expires at end of task (<code>&lt;video&gt;</code>) or on <code>frame.close()</code> (<code>VideoFrame</code>).</td>
                </tr>
              </tbody>
            </table>
          </div>

          <p>
            Below are the three idiomatic browser patterns used in production. Chapter 04 unpacks WebGPU’s <code>CommandEncoder</code> and <code>BindGroup</code> objects; for now, watch the three-step lifetime — <strong>import → submit → close</strong> — and note that <code>meta.mediaTime</code> is measured in seconds whereas <code>VideoFrame.timestamp</code> is measured in microseconds:
          </p>

          ${ch1CodeHtml}

          <p>
            Here is what <em>your</em> browser currently exposes live on this machine:
          </p>

          <div class="story-probe-line" aria-live="polite">
            <span class="story-probe-badge" data-probe="browser">Probing browser…</span>
            <span class="story-probe-badge" data-probe="webgpu">WebGPU…</span>
            <span class="story-probe-badge" data-probe="codecs">WebCodecs…</span>
            <span class="story-probe-badge" data-probe="track">TrackProcessor</span>
            <span class="story-probe-badge" data-probe="transform">EncodedTransform</span>
            <a
              href="#reference"
              class="story-inline-link"
              data-action="open-reference"
            >Inspect full 12-stage browser API reference →</a>
          </div>

          <p>
            At this point in the pipeline, we hold a live <code>NV12</code> frame in GPU memory stamped with a presentation timestamp, <code>PTS</code>. Knowing <em>what</em> a frame is, however, still leaves the harder question open: <em>when</em> should it hit the glass?
          </p>
        </section>

        <!-- ===============================================================
             CHAPTER 02 — Time, Clocks & Audio/Video Sync (UNIVERSAL)
             =============================================================== -->
        <section class="story-chapter" id="story-ch2-av">
          <h2 class="story-h2">
            <span class="story-chapter-num">02</span>Time, Clocks &amp; Audio/Video Sync
          </h2>

          <p>
            If playback worked by calling <code>setInterval(drawNextFrame, 33)</code>, frames would march across the glass in lockstep by themselves. Every browser tab, however, runs at least <strong>three independent hardware clocks</strong>, and none of them ticks from the same oscillator.
          </p>

          <p>
            First comes the <strong>Display VSync Clock</strong>, driven by the monitor’s refresh crystal at <code>60 Hz</code> or <code>120 Hz</code>. Cinema footage runs at <code>24 fps</code> — or <code>23.976</code> — which does not divide evenly into a <code>60 Hz</code> refresh grid, forcing the panel to hold alternating frames for three refreshes (<code>50 ms</code>) and two refreshes (<code>33 ms</code>) in a <code>3:2</code> cadence that produces subtle motion judder. Only on a <code>120 Hz</code> panel does <code>24 fps</code> land evenly on a clean <code>5-VSync</code> lock of <code>41.7 ms/frame</code>.
          </p>

          <p>
            Second comes the <strong>Media Presentation Clock</strong> stored as microsecond <code>VideoFrame.timestamp</code> values by the camera or muxer. Phone cameras and screen recorders routinely switch into <strong>Variable Frame Rate (VFR)</strong> cadence when exposure or CPU load fluctuates, spacing consecutive frames <code>28 ms</code>, <code>34 ms</code>, and <code>41 ms</code> apart. Any fixed-step loop drifts away from those timestamps almost immediately.
          </p>

          <p>
            Third comes the <strong>Audio Hardware Crystal</strong> exposed through <code>AudioContext.currentTime</code> and paced by the sound card’s DAC sample counter, typically at <code>48,000 Hz</code>. Over a long playback session, that physical quartz oscillator drifts slightly against the CPU’s <code>performance.now()</code> timer, separating speech from lip movement if the two clocks are left uncoupled.
          </p>

          <h3 class="story-h3">Why Audio Is Always the Master Clock</h3>

          <p>
            Human hearing catches a <strong>10 ms audio pop or click</strong> instantly, whereas human vision barely registers a video frame held for one extra VSync or skipped altogether.
            Every serious media engine — Chrome’s native pipeline, VLC, and custom WebCodecs editors — therefore treats <strong>audio hardware time as ground truth</strong> and steers video to follow it: if a decoded frame arrives early, hold the current texture on screen; if it falls behind by more than ~45 ms, skip straight to the current frame and call <code>frame.close()</code> on the stale ones.
          </p>

          <p>
            Broadcast standards such as <strong>ITU-R BT.1359</strong> document an even subtler perceptual asymmetry. Measured relative to the picture, listeners barely notice sound arriving up to <strong>+125 ms late</strong> — a delay our brains expect because sound travels far slower than light in physical space — yet detect audio arriving just <strong>−45 ms early</strong>.
            Across live networks like WebRTC and HLS, browsers insert an adaptive <strong>jitter buffer</strong> of 40–120 ms ahead of the DAC to absorb packet arrival variance so Wi-Fi hiccups translate into small latency shifts rather than audible glitches.
          </p>

          <div data-sim-host="av-clock"></div>

          ${chAvCodeHtml}

          <p>
            Even with every hardware clock reconciled to the microsecond, a frame still has to reach the glass on schedule — and on the browser’s main thread, your clock-synced render loop shares its <code>8.33 ms</code> window with everything else on the page.
          </p>
        </section>

        <!-- ===============================================================
             CHAPTER 03 — Threads, Workers & Moving Bytes Across Boundaries (UNIVERSAL)
             =============================================================== -->
        <section class="story-chapter" id="story-ch3-threads">
          <h2 class="story-h2">
            <span class="story-chapter-num">03</span>Threads, Workers &amp; Moving Bytes Across Boundaries
          </h2>

          <p>
            One physical constraint governs every high-frame-rate web application:
            <strong>the browser’s main thread is one single queue shared by everything the user can feel</strong> — JavaScript execution, DOM mutations, CSS layout, paint, scroll input, and <code>requestAnimationFrame</code>.
          </p>

          <p>
            On a 60 Hz display, all of that work must finish inside <strong>16.67 ms</strong>. On a 120 Hz ProMotion display, the entire budget shrinks to <strong>8.33 ms</strong>.
            Miss that deadline even once every four frames and average FPS can still look respectable while <strong>p99 tail latency</strong> spikes past 40 ms — producing the uneven stutter human eyes catch immediately.
            Real-time video applications therefore track <strong>p95 / p99 frame time</strong>, never just average FPS.
          </p>

          <h3 class="story-h3">Web Workers — and the Four Ways Data Crosses Threads</h3>

          <p>
            A <strong>Web Worker</strong> moves heavy work onto a separate OS thread with its own JavaScript event loop and no DOM access, keeping layout and scroll responsive. Moving megabytes of pixel data across that thread boundary, however, carries starkly different costs depending on how you cross it. Calling plain <code>postMessage(data)</code> triggers <strong>Structured Clone</strong>, which serializes and deep-copies every byte onto the Worker’s heap — fine for tiny JSON control messages, but copying <code>8.29 MB</code> per 1080p frame quickly recreates the same stall on the sending thread.
          </p>

          <p>
            <strong>Transferables</strong> via <code>postMessage(msg, [handle])</code> avoid copying altogether by handing ownership across threads in <strong>O(1) time</strong>. That transfer list accepts <code>ArrayBuffer</code>, <code>ImageBitmap</code>, <code>VideoFrame</code>, and <code>OffscreenCanvas</code>; the instant the call completes, the sender’s handle detaches — an <code>ArrayBuffer</code> drops to <code>byteLength === 0</code> — so two threads can never race on the same memory.
          </p>

          <p>
            Multi-threaded WebAssembly modules, such as FFmpeg.wasm or multi-threaded CPU ML fallbacks, require true shared memory via <code>SharedArrayBuffer</code> and <code>Atomics</code>. Because of Spectre side-channel mitigations, browsers block <code>SharedArrayBuffer</code> unless the server sends two cross-origin isolation headers: <code>Cross-Origin-Opener-Policy: same-origin</code> and <code>Cross-Origin-Embedder-Policy: require-corp</code>. Default static hosts such as GitHub Pages run with <code>crossOriginIsolated === false</code>, which is one practical reason <strong>WebGPU</strong> matters so much on the web — WebGPU needs zero special <code>COOP</code> or <code>COEP</code> headers.
          </p>

          <p>
            When even main-thread frame presentation faces DOM stalls, <code>canvas.transferControlToOffscreen()</code> hands an <strong><code>OffscreenCanvas</code></strong> straight to a Worker so the Worker owns its own WebGL or WebGPU render loop completely off the main thread. Crossing into a Worker, though, introduces one strict GPU boundary.
          </p>

          <div class="story-callout">
            <p>
              <strong>Important WebGPU Thread Limitation:</strong> Every thread — main thread or Worker — calls <code>adapter.requestDevice()</code> independently, and <strong>two <code>GPUDevice</code> objects cannot directly share a <code>GPUTexture</code> or <code>GPUBuffer</code></strong>.
              When a Worker runs heavy WebGPU compute such as neural inference separately from your display thread, pass inputs across via transferable <code>VideoFrame</code> or <code>ImageBitmap</code> handles and return compact typed arrays or metadata buffers.
            </p>
          </div>

          <div data-sim-host="worker-bridge"></div>

          ${chWorkerCodeHtml}

          <div class="story-specimen-row is-single" aria-label="Chapter 03 interactive micro-program">
            <a class="story-specimen-plate" href="./examples/06-worker-transferable.html">
              <div class="story-specimen-kicker">
                <span>INTERACTIVE SPECIMEN 06 · THREAD BOUNDARY</span>
                <span class="story-specimen-cta">Launch Specimen →</span>
              </div>
              <div class="story-specimen-title">Structured Clone vs. Zero-Copy Transferable &amp; VideoFrame</div>
              <p class="story-specimen-desc">
                Watch a live 60 fps main-thread pendulum hitch during a 16 MB structured clone, then compare instant O(1) <code>ArrayBuffer</code> detachment (<code>byteLength → 0</code>) and zero-copy <code>VideoFrame</code> handoff into a Worker.
              </p>
            </a>
          </div>

          <p>
            The <code>VideoFrame</code> has now crossed cleanly into a Worker without blocking the page, yet its decoded pixels still sit inside an opaque OS surface on GPU silicon. To reshape those pixels — or run a neural model over them without hauling data back to CPU RAM — JavaScript must speak directly to the graphics processor.
          </p>
        </section>

        <!-- ===============================================================
             CHAPTER 04 — How the Browser Talks to Your GPU (UNIVERSAL)
             =============================================================== -->
        <section class="story-chapter" id="story-ch4-gpu">
          <h2 class="story-h2">
            <span class="story-chapter-num">04</span>How the Browser Talks to Your GPU
          </h2>

          <p>
            Canvas 2D encourages an imperative habit: call <code>ctx.drawImage()</code>, then read a pixel back right away.
            <strong>WebGPU</strong> operates like Metal, Vulkan, and Direct3D 12 beneath it: the CPU and GPU are <strong>two separate asynchronous processors</strong> communicating strictly through a command queue.
          </p>

          <p>
            Instead of executing drawing calls immediately, JavaScript records compute and render passes into a <code>GPUCommandEncoder</code>, seals the sequence with <code>encoder.finish()</code>, and hands it off with <code>device.queue.submit([cmd])</code>. That submission returns in microseconds while the GPU runs those passes milliseconds later on its own timeline. Calling <code>stagingBuffer.mapAsync()</code> or <code>getImageData()</code> shatters that overlap: the CPU stops and waits until the GPU drains every queued pass, opening an idle <em>pipeline bubble</em> where neither processor is working.
          </p>

          <p>
            Within that queue, WebGPU separates data into three hardware resource types. Filtered two- and three-dimensional images live in a <code>GPUTexture</code>. Flat typed arrays for compute kernels and neural network tensors live in a <code>GPUBuffer</code> tagged with <code>STORAGE</code> usage, while small read-only parameter structs travel inside <code>UNIFORM</code> buffers padded to 16-byte multiples.
          </p>

          <p>
            Writing a compute shader shifts your unit of thought from an entire frame to one thread. On a CPU, filtering a <code>1920×1080</code> frame loops serially across 2.07 million pixels; in <strong>WGSL</strong>, you write a function for one thread coordinate, <code>gid.xy</code>. Adding a half-texel offset via <code>(gid.xy + 0.5) / dims</code> maps each integer thread coordinate to normalized <code>UV ∈ [0.0, 1.0]</code> centered squarely on its texel, and dispatching <code>240 × 135 = 32,400</code> workgroups at <code>@workgroup_size(8, 8)</code> executes 64 threads per tile across the GPU’s cores in parallel.
          </p>

          <figure class="story-diagram-card">
            <svg class="story-svg-diagram" viewBox="0 0 840 348" role="img" aria-label="GPU 8x8 parallel workgroup tiling above asynchronous CPU to GPU command pipelining versus a readback stall bubble">
              <defs>
                <marker id="kf-arr-g-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#1f5673" />
                </marker>
                <marker id="kf-arr-g-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#b6382b" />
                </marker>
              </defs>

              <!-- BAND 1: Parallel 8x8 GPU Workgroup Tiling -->
              <text x="18" y="20" class="dg-eyebrow" fill="#1f5673">1. PARALLEL GPU TILING · @workgroup_size(8, 8)</text>

              <rect x="18" y="32" width="236" height="90" rx="2" class="dg-box" stroke="#cfc8ba" />
              <g stroke="rgba(31,86,115,0.34)" stroke-width="0.9" fill="rgba(31,86,115,0.06)">
                <rect x="28" y="42" width="32" height="20" rx="1" /><rect x="64" y="42" width="32" height="20" rx="1" />
                <rect x="100" y="42" width="32" height="20" rx="1" /><rect x="136" y="42" width="32" height="20" rx="1" />
                <rect x="172" y="42" width="32" height="20" rx="1" /><rect x="208" y="42" width="36" height="20" rx="1" />
                <rect x="28" y="66" width="32" height="20" rx="1" /><rect x="64" y="66" width="32" height="20" rx="1" />
                <rect x="100" y="66" width="32" height="20" rx="1" fill="rgba(36,104,80,0.18)" stroke="#246850" stroke-width="1.4" />
                <rect x="136" y="66" width="32" height="20" rx="1" /><rect x="172" y="66" width="32" height="20" rx="1" />
                <rect x="208" y="66" width="36" height="20" rx="1" />
                <rect x="28" y="90" width="32" height="20" rx="1" /><rect x="64" y="90" width="32" height="20" rx="1" />
                <rect x="100" y="90" width="32" height="20" rx="1" /><rect x="136" y="90" width="32" height="20" rx="1" />
                <rect x="172" y="90" width="32" height="20" rx="1" /><rect x="208" y="90" width="36" height="20" rx="1" />
              </g>
              <text x="116" y="79" text-anchor="middle" class="dg-micro" fill="#246850">8×8</text>

              <!-- Right-side clean explanation callout for Band 1 -->
              <rect x="274" y="32" width="548" height="90" rx="2" class="dg-box" stroke="#cfc8ba" />
              <text x="292" y="54" class="dg-title" fill="#171614">One WGSL function runs for every pixel simultaneously</text>
              <text x="292" y="74" class="dg-sub">• Each highlighted 8×8 tile launches 64 GPU threads in lockstep (no serial JS loop).</text>
              <text x="292" y="92" class="dg-sub">• For a 1920×1080 frame: 240 × 135 = 32,400 tiles execute across GPU cores in parallel.</text>
              <text x="292" y="111" class="dg-badge" fill="#246850">2.07M pixels processed in &lt;0.25 ms (vs. ~30 ms serial CPU loop)</text>

              <!-- Horizontal Band Divider -->
              <line x1="18" y1="138" x2="822" y2="138" stroke="#d5cfc2" stroke-width="1" />

              <!-- BAND 2A: Async CPU/GPU Command Pipelining -->
              <text x="18" y="158" class="dg-eyebrow" fill="#246850">2A. ASYNC PIPELINING (ZERO READBACK) — CPU &amp; GPU OVERLAP SMOOTHLY</text>
              <text x="18" y="185" class="dg-sub">CPU</text>
              <rect x="64" y="170" width="112" height="22" rx="2" class="dg-box" stroke="#1f5673" />
              <text x="120" y="185" text-anchor="middle" class="dg-micro" fill="#1f5673">Encode F1</text>
              <rect x="200" y="170" width="112" height="22" rx="2" class="dg-box" stroke="#1f5673" />
              <text x="256" y="185" text-anchor="middle" class="dg-micro" fill="#1f5673">Encode F2</text>
              <rect x="336" y="170" width="112" height="22" rx="2" class="dg-box" stroke="#1f5673" />
              <text x="392" y="185" text-anchor="middle" class="dg-micro" fill="#1f5673">Encode F3</text>
              <text x="472" y="185" class="dg-badge" fill="#246850">device.queue.submit() returns in &lt;0.1 ms</text>

              <text x="18" y="218" class="dg-sub">GPU</text>
              <rect x="132" y="203" width="132" height="22" rx="2" class="dg-box-accent" />
              <text x="198" y="218" text-anchor="middle" class="dg-micro" fill="#171614">Execute F1</text>
              <rect x="272" y="203" width="132" height="22" rx="2" class="dg-box-accent" />
              <text x="338" y="218" text-anchor="middle" class="dg-micro" fill="#171614">Execute F2</text>
              <rect x="412" y="203" width="132" height="22" rx="2" class="dg-box-accent" />
              <text x="478" y="218" text-anchor="middle" class="dg-micro" fill="#171614">Execute F3</text>
              <rect x="552" y="203" width="132" height="22" rx="2" class="dg-box-accent" />
              <text x="618" y="218" text-anchor="middle" class="dg-micro" fill="#171614">Execute F4</text>

              <path d="M120 192 L148 203" class="dg-wire" stroke="#1f5673" marker-end="url(#kf-arr-g-cyan)" />
              <path d="M256 192 L284 203" class="dg-wire" stroke="#1f5673" marker-end="url(#kf-arr-g-cyan)" />
              <path d="M392 192 L420 203" class="dg-wire" stroke="#1f5673" marker-end="url(#kf-arr-g-cyan)" />

              <!-- BAND 2B: Synchronous Readback Stall Bubble -->
              <text x="18" y="252" class="dg-eyebrow" fill="#b6382b">2B. SYNCHRONOUS READBACK (mapAsync / getImageData) — PIPELINE STALL BUBBLE</text>
              <text x="18" y="279" class="dg-sub">CPU</text>
              <rect x="64" y="264" width="112" height="22" rx="2" class="dg-box" stroke="#1f5673" />
              <text x="120" y="279" text-anchor="middle" class="dg-micro" fill="#1f5673">Encode F1</text>
              <rect x="184" y="264" width="248" height="22" rx="2" fill="rgba(182,56,43,0.10)" stroke="#b6382b" stroke-dasharray="4 3" />
              <text x="308" y="279" text-anchor="middle" class="dg-micro" fill="#b6382b">CPU STALLED WAITING FOR GPU…</text>
              <rect x="440" y="264" width="112" height="22" rx="2" class="dg-box" stroke="#1f5673" />
              <text x="496" y="279" text-anchor="middle" class="dg-micro" fill="#1f5673">Encode F2</text>

              <text x="18" y="331" class="dg-sub">GPU</text>
              <rect x="132" y="316" width="132" height="22" rx="2" class="dg-box-accent" />
              <text x="198" y="331" text-anchor="middle" class="dg-micro" fill="#171614">Execute F1</text>
              <rect x="272" y="316" width="222" height="22" rx="2" fill="rgba(182,56,43,0.07)" stroke="#b6382b" stroke-dasharray="4 3" />
              <text x="383" y="331" text-anchor="middle" class="dg-micro" fill="#b6382b">GPU IDLE (BUBBLE)</text>
              <rect x="502" y="316" width="132" height="22" rx="2" class="dg-box-accent" />
              <text x="568" y="331" text-anchor="middle" class="dg-micro" fill="#171614">Execute F2</text>

              <!-- Clean orthogonal-curved arrow + paper halo pill so arrow never cuts across text -->
              <path d="M264 316 C286 300, 412 302, 436 287" class="dg-wire" stroke="#b6382b" marker-end="url(#kf-arr-g-red)" />
              <rect x="292" y="292" width="124" height="16" rx="2" fill="#f9f6f0" stroke="rgba(182,56,43,0.45)" />
              <text x="354" y="303" text-anchor="middle" class="dg-micro" fill="#b6382b">mapAsync() resolves</text>
            </svg>
            <figcaption>
              Top: a WGSL compute shader dispatches thousands of 8×8 thread tiles simultaneously across pixels. Bottom: WebGPU sustains 120 fps by overlapping CPU encoding with GPU execution; reading pixels back drains both queues.
            </figcaption>
          </figure>

          <div class="story-specimen-row" aria-label="Chapter 04 interactive micro-programs">
            <a class="story-specimen-plate" href="./examples/03-gpu-external-texture.html">
              <div class="story-specimen-kicker">
                <span>INTERACTIVE SPECIMEN 03 · ZERO-COPY GPU</span>
                <span class="story-specimen-cta">Launch →</span>
              </div>
              <div class="story-specimen-title">GPUExternalTexture &amp; Single-Turn Lifetime</div>
              <p class="story-specimen-desc">
                Drag a live optical split curtain over hardware YUV→RGB sampling via <code>importExternalTexture()</code>, then intentionally reuse a cached <code>BindGroup</code> to trigger the WebGPU expiry error.
              </p>
            </a>

            <a class="story-specimen-plate is-crimson" href="./examples/04-readback-tax-bench.html">
              <div class="story-specimen-kicker">
                <span>INTERACTIVE SPECIMEN 04 · MEMORY BUS</span>
                <span class="story-specimen-cta">Launch →</span>
              </div>
              <div class="story-specimen-title">The Readback Tax: GPU-Only vs. 1080p getImageData()</div>
              <p class="story-specimen-desc">
                Flip between 0 MB/s GPU-resident rendering and synchronous 1080p <code>getImageData()</code> to watch the VRAM ↔ CPU bus saturate and <code>p99</code> frame time spike past 16.67 ms.
              </p>
            </a>
          </div>

          <h3 class="story-h3">What Local Browser AI Actually Is (ONNX, Pixels → Tensors &amp; Cold Starts)</h3>

          <p>
            Running a local neural network inside a browser tab relies on those exact same compute queues. An <code>.onnx</code> file packages a static compute graph together with binary weight constants — typically <code>12–50 MB</code> for fast vision models, fetched once over HTTPS and saved in the Cache API or OPFS. Runtimes such as <strong>ONNX Runtime Web</strong> compile that graph of convolutions, matrix multiplies, and layer norms into <strong>WGSL compute shaders</strong>. Before a single layer runs, however, every interleaved RGBA pixel must be unpacked into the layout the network expects. Follow one sky-blue pixel, <code>[56, 189, 248, 255]</code>: a preprocessing pass drops the alpha byte, divides by <code>255</code> into <code>[0.0, 1.0]</code> to produce <code>[0.22, 0.74, 0.97]</code>, normalizes each channel with ImageNet <code>(c − μ) / σ</code> to reach <code>[−1.16, +1.27, +2.52]</code>, and scatters the three values into separate contiguous R, G, and B planes inside a planar <code>NCHW</code> tensor of shape <code>[1, 3, H, W]</code>.
          </p>

          <p>
            The startup lifecycle also explains why benchmarking Frame 1 misleads. At session initialization, the runtime parses the graph, fuses adjacent operations like convolution, normalization, and activation, and allocates a VRAM arena. When Frame 1 arrives, the GPU driver must compile dozens of generated WGSL kernels down to Metal, DXIL, or SPIR-V machine code — causing a one-time stall of <strong>~1–3 seconds</strong> (often around <code>2,000 ms</code>). Once those pipelines are cached, Frame 2 and every tick thereafter reuse the compiled shaders in steady state, dropping per-frame latency to roughly <strong>~18 ms</strong> (typically <code>15–50 ms</code>) unless a dynamic input resize invalidates the shapes and triggers recompilation.
          </p>

          <figure class="story-diagram-card">
            <svg class="story-svg-diagram" viewBox="0 0 840 258" role="img" aria-label="Tracing one RGBA pixel into a normalized planar NCHW tensor, and the 4-stage browser ML cold-start to steady-state lifecycle">
              <defs>
                <marker id="kf-arr-ml-c" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#1f5673" />
                </marker>
                <marker id="kf-arr-ml-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#96601a" />
                </marker>
                <marker id="kf-arr-ml-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#246850" />
                </marker>
              </defs>

              <!-- BAND 1: Tracing 1 Concrete Pixel -> NCHW Tensor -->
              <text x="18" y="20" class="dg-eyebrow" fill="#1f5673">1. ONE PIXEL TRACED END-TO-END · INTERLEAVED RGBA → PLANAR NCHW (BATCH × CH × H × W)</text>

              <!-- Box 1: Raw Pixel -->
              <rect x="18" y="32" width="150" height="72" rx="2" class="dg-box" stroke="#1f5673" />
              <rect x="28" y="42" width="14" height="14" rx="2" fill="#38bdf8" stroke="#1f5673" stroke-width="0.7" />
              <text x="48" y="53" class="dg-title" fill="#171614">Raw Pixel</text>
              <text x="28" y="72" class="dg-micro" fill="#1f5673">[56, 189, 248, 255]</text>
              <text x="28" y="89" class="dg-sub">RGBA uint8 (0..255)</text>

              <path d="M168 68 L188 68" class="dg-wire" stroke="#1f5673" marker-end="url(#kf-arr-ml-c)" />

              <!-- Box 2: Drop Alpha & Scale -->
              <rect x="192" y="32" width="150" height="72" rx="2" class="dg-box" stroke="#cfc8ba" />
              <text x="202" y="52" class="dg-title" fill="#171614">Drop A &amp; ÷ 255</text>
              <text x="202" y="72" class="dg-micro" fill="#3a3731">[0.22, 0.74, 0.97]</text>
              <text x="202" y="89" class="dg-sub">f32 in [0.0, 1.0]</text>

              <path d="M342 68 L362 68" class="dg-wire" stroke="#1f5673" marker-end="url(#kf-arr-ml-c)" />

              <!-- Box 3: ImageNet Normalize -->
              <rect x="366" y="32" width="174" height="72" rx="2" class="dg-box" stroke="#96601a" />
              <text x="376" y="52" class="dg-title" fill="#96601a">(c − μ) / σ Norm</text>
              <text x="376" y="72" class="dg-micro" fill="#96601a">[−1.16, +1.27, +2.52]</text>
              <text x="376" y="89" class="dg-sub">ImageNet mean / std</text>

              <path d="M540 68 L560 68" class="dg-wire" stroke="#246850" marker-end="url(#kf-arr-ml-g)" />

              <!-- Box 4: Planar NCHW -->
              <rect x="564" y="32" width="258" height="72" rx="2" class="dg-box-accent" />
              <text x="576" y="50" class="dg-title" fill="#171614">Planar NCHW [1, 3, H, W]</text>
              <rect x="576" y="60" width="74" height="18" rx="2" fill="rgba(182,56,43,0.12)" stroke="#b6382b" />
              <text x="613" y="72" text-anchor="middle" class="dg-micro" fill="#b6382b">R plane</text>
              <rect x="656" y="60" width="74" height="18" rx="2" fill="rgba(36,104,80,0.12)" stroke="#246850" />
              <text x="693" y="72" text-anchor="middle" class="dg-micro" fill="#246850">G plane</text>
              <rect x="736" y="60" width="74" height="18" rx="2" fill="rgba(31,86,115,0.12)" stroke="#1f5673" />
              <text x="773" y="72" text-anchor="middle" class="dg-micro" fill="#1f5673">B plane</text>
              <text x="576" y="95" class="dg-sub">Contiguous per-channel f32 input buffer</text>

              <!-- Divider -->
              <line x1="18" y1="122" x2="822" y2="122" stroke="#d5cfc2" stroke-width="1" />

              <!-- BAND 2: Cold Start vs Steady State Lifecycle -->
              <text x="18" y="142" class="dg-eyebrow" fill="#96601a">2. LIFECYCLE — WHY FRAME 1 TAKES ~2,000 MS AND FRAME 2 TAKES ~18 MS</text>

              <rect x="18" y="156" width="178" height="82" rx="2" class="dg-box" stroke="#1f5673" />
              <text x="30" y="176" class="dg-title" fill="#1f5673">1. Fetch .onnx</text>
              <text x="30" y="194" class="dg-sub">12–50 MB over HTTPS</text>
              <text x="30" y="210" class="dg-sub">Cached in Cache / OPFS</text>
              <text x="30" y="228" class="dg-micro" fill="#6c675d">Once per model</text>

              <path d="M196 197 L218 197" class="dg-wire" stroke="#1f5673" marker-end="url(#kf-arr-ml-c)" />

              <rect x="222" y="156" width="180" height="82" rx="2" class="dg-box" stroke="#cfc8ba" />
              <text x="234" y="176" class="dg-title" fill="#171614">2. Parse &amp; Fuse</text>
              <text x="234" y="194" class="dg-sub">Conv + Norm + Act → 1 op</text>
              <text x="234" y="210" class="dg-sub">Allocates VRAM arena</text>
              <text x="234" y="228" class="dg-micro" fill="#6c675d">Once at session init</text>

              <path d="M402 197 L424 197" class="dg-wire" stroke="#96601a" marker-end="url(#kf-arr-ml-a)" />

              <rect x="428" y="156" width="194" height="82" rx="2" fill="rgba(150,96,26,0.09)" stroke="#96601a" stroke-width="1.2" />
              <text x="440" y="176" class="dg-title" fill="#96601a">3. Compile WGSL</text>
              <text x="440" y="194" class="dg-sub">Metal / DXIL / SPIR-V</text>
              <text x="440" y="210" class="dg-sub">Re-runs if shape changes!</text>
              <text x="440" y="228" class="dg-micro" fill="#96601a">Frame 1 spike (~1–3 s)</text>

              <path d="M622 197 L644 197" class="dg-wire" stroke="#246850" marker-end="url(#kf-arr-ml-g)" />

              <rect x="648" y="156" width="174" height="82" rx="2" fill="rgba(36,104,80,0.09)" stroke="#246850" stroke-width="1.2" />
              <text x="660" y="176" class="dg-title" fill="#246850">4. Steady Loop</text>
              <text x="660" y="194" class="dg-sub">Cached GPU pipelines</text>
              <text x="660" y="210" class="dg-sub">Async in Web Worker</text>
              <text x="660" y="228" class="dg-micro" fill="#246850">15–50 ms / tick (∞)</text>
            </svg>
            <figcaption>
              Top: every pixel is scaled, normalized (ImageNet mean/std for ViTs; simple <code>[0, 1]</code> scaling for models like YOLOv8n), and unpacked into planar channels. Bottom: always measure latency <em>after</em> Frame 1 — initial WGSL shader compilation (and any dynamic resolution change) triggers a one-time multi-second spike.
            </figcaption>
          </figure>

          <div class="story-callout">
            <p>
              <strong>Verify Scale and Channel Order First:</strong> Forget <code>÷ 255</code>, swap <code>RGB ↔ BGR</code>, or omit <code>(c − mean) / std</code> and the runtime will <strong>not throw an exception</strong>. It will execute 100 million multiply-adds without complaint and emit muddy depth maps or empty bounding boxes. Inspect the input tensor’s min/max range and channel layout first whenever predictions collapse.
            </p>
          </div>

          <p>
            Browser ML runtimes target four distinct execution backends, each routing the same compute graph through a different layer of the hardware stack:
          </p>

          <div class="story-table-wrap">
            <table class="story-table" aria-label="Browser ML execution backends comparison">
              <thead>
                <tr>
                  <th>Backend</th>
                  <th>Execution Engine</th>
                  <th>COOP/COEP</th>
                  <th>When To Use It</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><code>WebGPU</code></td>
                  <td>WGSL compute shaders</td>
                  <td>Not needed</td>
                  <td><strong>Today’s default for vision.</strong> 5×–20× faster than CPU; <code>shader-f16</code> doubles throughput on Apple Silicon &amp; modern GPUs.</td>
                </tr>
                <tr>
                  <td><code>WASM SIMD</code></td>
                  <td>CPU vector lanes</td>
                  <td>For threads</td>
                  <td>Universal fallback when WebGPU is absent. Multi-threaded pthreads need <code>COOP/COEP</code>; otherwise drops to 1 thread.</td>
                </tr>
                <tr>
                  <td><code>WebNN</code></td>
                  <td>OS NPU (CoreML / DirectML / NNAPI)</td>
                  <td>Not needed</td>
                  <td>Emerging hardware-delegated graph API; promising for power efficiency, but still early / behind flags across browsers.</td>
                </tr>
                <tr>
                  <td><code>WebGL2</code></td>
                  <td>Fragment-shader textures</td>
                  <td>Not needed</td>
                  <td>Legacy pre-WebGPU workaround that packs tensors into RGBA textures — no true compute shaders.</td>
                </tr>
              </tbody>
            </table>
          </div>

          <p>
            Browser tabs also enforce three GPU memory realities that never show up in Python on a server GPU. First, calling <code>adapter.requestDevice()</code> with bare defaults caps allocations tightly; pass explicit <code>requiredLimits</code> for <code>maxStorageBufferBindingSize</code> and <code>maxBufferSize</code> — up to the maxima in <code>adapter.limits</code> — so large weight buffers allocate cleanly.
          </p>

          <p>
            Second, GPU tensors require manual disposal. Just as an unclosed <code>VideoFrame</code> strands surfaces in the decoder pool, an undisposed tensor leaks VRAM out of reach of JavaScript’s garbage collector; call <code>tensor.dispose()</code> after every pass and attach a recovery handler to <code>device.lost</code> in case a mobile browser resets the GPU context or evicts the tab.
          </p>

          <p>
            Third, numeric precision — <code>FP16</code> versus <code>Q4</code> — is primarily a VRAM bandwidth trade. Consumer GPU inference spends far more time streaming weights out of memory than performing raw arithmetic. For activation-heavy vision models of <code>25–100 MB</code>, <strong><code>FP16</code> (2 B/weight)</strong> hits the sweet spot, halving both download size and VRAM reads with negligible visual loss, whereas 4-bit quantization (<code>Q4</code>) mainly pays off for multi-gigabyte language models.
          </p>

          <h3 class="story-h3">The O(N²) Vision Transformer Resolution Cliff</h3>

          <p>
            Even on WebGPU with <code>FP16</code> weights, dense vision networks rarely finish inside an <code>8.33 ms</code> display window. Unlike classic CNNs that slide a 3×3 filter locally across pixels, <strong>Vision Transformers (ViTs)</strong> such as DINOv2 slice a multiple-of-14 input — ranging from <code>224 px</code> (<code>16×14</code>) up to <code>518 px</code> (<code>37×14</code>) — into <code>14×14</code> pixel <strong>patches</strong>, treating each patch as a token and running global self-attention across every pair of tokens at <code>O(N²)</code> cost. Hover over any patch below to inspect the self-attention web, switch between <code>FP16</code> and <code>FP32</code> weights, and step resolution from <code>224px</code> up to <code>518px</code>:
          </p>

          <div data-sim-host="vit-patch"></div>

          <p>
            Look closely at the divergence between those two bars. Stepping from <code>224px</code> to <code>518px</code> multiplies the token count by <code>5.3×</code>, and MLP and projection layers grow at that same linear factor. Self-attention compares every token against every other token, so its cost grows quadratically by <code>28.6×</code>, driving overall inference latency roughly <strong>6×–8× higher</strong> — from <code>12 ms</code> to <code>82 ms</code>.
          </p>

          <p>
            Combining real-time video with local neural inference at display speed therefore calls for a <strong>two-lane architecture</strong>. The display render loop stays on a fast VSync lane executing less than <code>1 ms</code> of shaders per frame, while heavy model passes run asynchronously inside a dedicated Web Worker under <strong>latest-frame-wins backpressure</strong>: whenever the Worker is busy on an active pass, incoming frame snapshots are dropped rather than stacked into a growing queue. Toggle <strong>Single Queue</strong> vs. <strong>Dual-Lane</strong> below:
          </p>

          <div data-sim-host="frame-clock"></div>

          ${chGpuCodeHtml}

          <p>
            Up to this point, every stage has moved bytes inward — from compressed files or camera hardware into GPU memory. Once pixels have been shaded or analyzed, an application must reverse that zero-copy path and send finished frames back out of VRAM.
          </p>
        </section>

        <!-- ===============================================================
             CHAPTER 05 — Encoding, Recording & Shipping Video Back Out (UNIVERSAL)
             =============================================================== -->
        <section class="story-chapter" id="story-ch5-delivery">
          <h2 class="story-h2">
            <span class="story-chapter-num">05</span>Encoding, Recording &amp; Shipping Video Back Out
          </h2>

          <p>
            Moving frames back out of VRAM follows the same pipeline in reverse — closing the loop from container bytes on the way in to encoded packets, saved files, and live wire streams on the way out. Even on the inbound side, adaptive web players such as YouTube, Twitch, and Netflix complete the Chapter 01 container story with <strong>Media Source Extensions (<code>MSE</code>)</strong>. Rather than requesting one monolithic MP4 and issuing tail seeks over HTTP, JavaScript fetches 2–6 second <strong>fragmented MP4 (<code>fMP4</code>)</strong> segments guided by HLS or DASH manifests, switches smoothly between higher and lower bitrate rungs at segment boundaries, and appends each self-contained <code>moof</code> + <code>mdat</code> chapter directly into a <code>MediaSource</code> <code>SourceBuffer</code> for hardware decoding.
          </p>

          <p>
            When an application needs to record its own rendered canvas or camera feed, browsers offer two distinct outbound tiers. The high-level shortcut is <strong><code>MediaRecorder</code></strong>: hand it a camera track or <code>canvas.captureStream(60)</code> and collect compressed WebM or MP4 <code>Blob</code> chunks as the browser produces them. That works cleanly for quick screen grabs or short clips, yet <code>MediaRecorder</code> gives up frame-level control — it cannot step offline frame by frame, and under heavy GPU or CPU load it drops frames unpredictably without notifying your code.
          </p>

          <p>
            Frame-accurate movie export requires <strong><code>WebCodecs VideoEncoder</code></strong> running off the main thread. Your Worker feeds each rendered <code>VideoFrame</code> into the hardware encoder with an explicit microsecond timestamp while monitoring <code>encoder.encodeQueueSize</code> for backpressure so frames never accumulate faster than silicon can compress them. Because <code>VideoEncoder</code> outputs bare <code>EncodedVideoChunk</code> packets rather than a finished container, a compact JavaScript muxer — such as <code>mp4-muxer</code>, <code>webm-muxer</code>, or <code>mediabunny</code> — packs those chunks into MP4 boxes or WebM clusters while keeping audio and video microsecond <code>PTS</code> clocks aligned. Instead of holding a <code>2 GB</code> export in tab RAM until completion, the Worker streams finished bytes incrementally into the <strong>Origin Private File System (<code>OPFS</code>)</strong> through <code>FileSystemSyncAccessHandle</code>, keeping memory flat from frame 1 to the final <code>moov</code> table.
          </p>

          <p>
            When frames cross a live network link and end-to-end latency must stay below roughly <code>200 ms</code>, TCP’s head-of-line retransmissions create unacceptable stalls. Low-latency transport shifts to UDP-based <strong><code>WebRTC</code></strong> via <code>RTCPeerConnection</code> or <strong><code>WebTransport</code></strong>, pairing built-in congestion control with adaptive bitrate pacing so transient packet loss scales quality rather than freezing playback. Directly along that wire boundary, <strong><code>RTCRtpScriptTransform</code></strong> attaches a Worker stream to the compressed pipeline — after encode or before decode — giving code access to each <code>RTCEncodedVideoFrame</code> as raw compressed NAL unit bytes and frame dependency metadata rather than decoded pixels.
          </p>

          <figure class="story-diagram-card">
            <svg class="story-svg-diagram" viewBox="0 0 840 208" role="img" aria-label="Complete end-to-end browser video architecture from inbound sources through GPU processing to outbound export and transport">
              <defs>
                <marker id="kf-arr-d-c" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#1f5673" />
                </marker>
                <marker id="kf-arr-d-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#246850" />
                </marker>
                <marker id="kf-arr-d-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#96601a" />
                </marker>
                <marker id="kf-arr-d-v" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#664478" />
                </marker>
              </defs>

              <text x="20" y="20" class="dg-eyebrow">COMPLETE BROWSER VIDEO MAP — INBOUND · GPU COMPUTE · OUTBOUND</text>

              <!-- Column 1: Inbound -->
              <rect x="20" y="36" width="208" height="34" rx="2" class="dg-box" stroke="#1f5673" />
              <text x="32" y="51" class="dg-title" fill="#1f5673">MSE / HLS / &lt;video&gt;</text>
              <text x="32" y="64" class="dg-sub">Adaptive HTTP fMP4 segments</text>

              <rect x="20" y="80" width="208" height="34" rx="2" class="dg-box" stroke="#246850" />
              <text x="32" y="95" class="dg-title" fill="#246850">Camera / Screen Stream</text>
              <text x="32" y="108" class="dg-sub">TrackProcessor · VideoFrame</text>

              <rect x="20" y="124" width="208" height="34" rx="2" class="dg-box" stroke="#96601a" />
              <text x="32" y="139" class="dg-title" fill="#96601a">File Demux + VideoDecoder</text>
              <text x="32" y="152" class="dg-sub">Frame-accurate WebCodecs</text>

              <rect x="20" y="168" width="208" height="28" rx="2" class="dg-box" stroke="#664478" />
              <text x="32" y="186" class="dg-title" fill="#664478">WebRTC + EncodedTransform</text>

              <!-- Center: GPU Processing -->
              <rect x="304" y="54" width="232" height="114" rx="2" class="dg-box-accent" />
              <text x="320" y="77" class="dg-title" fill="#171614">Hardware Surface &amp; GPU</text>
              <text x="320" y="96" class="dg-sub">• NV12 OS Surface (Zero-Copy)</text>
              <text x="320" y="114" class="dg-sub">• WebGPU importExternalTexture</text>
              <text x="320" y="132" class="dg-sub">• WGSL Shaders + Worker ML</text>
              <text x="320" y="152" class="dg-badge" fill="#246850">Pixels stay in VRAM</text>

              <!-- Column 3: Outbound -->
              <rect x="612" y="36" width="208" height="34" rx="2" class="dg-box" stroke="#1f5673" />
              <text x="624" y="51" class="dg-title" fill="#1f5673">GPUCanvasContext</text>
              <text x="624" y="64" class="dg-sub">60 / 120 Hz live display</text>

              <rect x="612" y="80" width="208" height="34" rx="2" class="dg-box" stroke="#246850" />
              <text x="624" y="95" class="dg-title" fill="#246850">VideoEncoder → Mux → OPFS</text>
              <text x="624" y="108" class="dg-sub">Zero-OOM MP4/WebM export</text>

              <rect x="612" y="124" width="208" height="34" rx="2" class="dg-box" stroke="#96601a" />
              <text x="624" y="139" class="dg-title" fill="#96601a">MediaRecorder Blob</text>
              <text x="624" y="152" class="dg-sub">Quick captureStream() clips</text>

              <rect x="612" y="168" width="208" height="28" rx="2" class="dg-box" stroke="#664478" />
              <text x="624" y="186" class="dg-title" fill="#664478">WebRTC / WebTransport Out</text>

              <!-- Arrows In -->
              <path d="M228 53 C262 53, 266 86, 300 86" class="dg-wire" stroke="#1f5673" marker-end="url(#kf-arr-d-c)" />
              <path d="M228 97 L300 105" class="dg-wire" stroke="#246850" marker-end="url(#kf-arr-d-g)" />
              <path d="M228 141 L300 128" class="dg-wire" stroke="#96601a" marker-end="url(#kf-arr-d-a)" />
              <path d="M228 182 C262 182, 266 148, 300 148" class="dg-wire" stroke="#664478" marker-end="url(#kf-arr-d-v)" />

              <!-- Arrows Out -->
              <path d="M536 86 C572 86, 574 53, 608 53" class="dg-wire" stroke="#1f5673" marker-end="url(#kf-arr-d-c)" />
              <path d="M536 105 L608 97" class="dg-wire" stroke="#246850" marker-end="url(#kf-arr-d-g)" />
              <path d="M536 128 L608 141" class="dg-wire" stroke="#96601a" marker-end="url(#kf-arr-d-a)" />
              <path d="M536 148 C572 148, 574 182, 608 182" class="dg-wire" stroke="#664478" marker-end="url(#kf-arr-d-v)" />
            </svg>
            <figcaption>
              Every browser video app — players, editors, live filters, and vision tools — is just a different route through the same hardware surface and GPU center.
            </figcaption>
          </figure>

          ${chDeliveryCodeHtml}

          <div class="story-specimen-row is-single" aria-label="Chapter 05 interactive micro-program">
            <a class="story-specimen-plate is-green" href="./examples/07-webcodecs-encode-mp4.html">
              <div class="story-specimen-kicker">
                <span>INTERACTIVE SPECIMEN 07 · HARDWARE EXPORT + ROUND-TRIP</span>
                <span class="story-specimen-cta">Launch Specimen →</span>
              </div>
              <div class="story-specimen-title">Animated Canvas → Hardware VideoEncoder → +faststart .mp4</div>
              <p class="story-specimen-desc">
                Encode 180 live frames with H.264 IDR/Delta chunk-size plotting and <code>encodeQueueSize</code> backpressure, play the exported <code>.mp4</code> inline, and open its bytes right back inside Specimen 01 to close the loop.
              </p>
            </a>
          </div>
        </section>

        <!-- ===============================================================
             ACT BREAK — PART II: APPLIED CASE STUDY (KINOFORM)
             =============================================================== -->
        <div class="story-act-banner is-case-study" id="story-part2">
          <span class="story-act-kicker is-case">PART II · APPLIED CASE STUDY — KINOFORM</span>
          <h2 class="story-act-title">47 Milliseconds Inside an 8-Millisecond Window</h2>
          <p class="story-act-desc">
            Every stage from Chapters 01–05 now runs live inside this page, confronting one physical constraint: fitting a <code>47 ms</code> neural depth pass inside an <code>8.33 ms</code> VSync window.
          </p>
        </div>

        <!-- ===============================================================
             CHAPTER 06 — Breaking the 8-Millisecond Wall Live (KINOFORM)
             =============================================================== -->
        <section class="story-chapter" id="story-ch6-live">
          <h2 class="story-h2">
            <span class="story-chapter-num">06</span>Putting Dual-Lane Inference to the Test
          </h2>

          <p>
            Running <strong>Depth Anything V2 Small</strong> in a browser tab takes tens of milliseconds per pass, well past the <code>8.33 ms</code> deadline of a 120 Hz display. To keep pixels hitting the glass on schedule, Kinoform splits the machine across the two lanes built in Chapters 03 and 04: a dedicated WebGPU Worker runs depth inference asynchronously on its own clock while a fast render lane draws every frame on the main device in under <code>0.4 ms</code>. Because Kinoform drives continuous optical flow, particle trails, and shader motion even from a 30 fps webcam or procedural synth source, its fast display loop runs inside <code>requestAnimationFrame</code>, whereas a pure video-processing pipeline that transforms source frames only when new pictures arrive gates ingest and dispatch on <code>requestVideoFrameCallback</code>.
          </p>

          <p>
            Two engineering choices keep the slow depth lane practical without starving display pacing. In <strong>Worker-Isolated</strong> mode, shrinking the full frame to <code>252×252</code> cuts each inference payload to <code>0.25 MB</code> — <code>~1 ms</code> of off-thread transfer work at <code>15 Hz</code>, or <strong>~131× less bus traffic</strong> than moving 1080p60 pixels across the main thread — while keeping the Worker’s own <code>GPUDevice</code> completely isolated from 120 Hz rendering. By contrast, <strong>Shared-Device Zero-Copy IO Binding</strong> runs <code>packDepth.wgsl</code> and <code>fromGpuBuffer</code> on one shared device for <code>0</code> CPU readbacks, trading isolation for contention on the shared GPU command queue.
          </p>

          <p>
            Because monocular depth from a single lens predicts unitless <em>relative inverse depth</em> — where near surfaces read bright and distant backgrounds stay dark — raw model outputs stretch unpredictably whenever a hand crosses the frame. Kinoform smooths per-frame minimum and maximum bounds with an exponential moving average (EMA) so contrast holds steady as subjects move.
          </p>

          <p>
            Measure the two-lane trade-off live on your own GPU below. Click <strong>Load Depth Anything V2</strong>, step the resolution from <code>224px</code> up to <code>518px</code>, and toggle between <strong>Worker Isolated</strong> and <strong>Naive CPU</strong> host readbacks to watch real FPS and <code>p99</code> tail latency diverge:
          </p>

          ${ch2CodeHtml}

          <div class="story-stage-card" data-stage-figure="ch2">
            <div class="story-stage-viewport" data-stage-slot="ch2"></div>

            <div class="story-stage-bar">
              <div class="story-pill-group" role="group" aria-label="Video source">
                <button type="button" class="story-ctrl-btn active" data-source="synth" aria-pressed="true">Synth</button>
                <button type="button" class="story-ctrl-btn" data-source="webcam" aria-pressed="false">Webcam</button>
              </div>

              <button type="button" class="story-ctrl-btn primary" data-action="load-depth">
                Load Depth Anything V2
              </button>

              <div class="story-pill-group" role="group" aria-label="Inference IO mode">
                <button type="button" class="story-ctrl-btn active" data-io-mode="worker-isolated" aria-pressed="true">Worker Isolated</button>
                <button type="button" class="story-ctrl-btn" data-io-mode="naive-cpu" aria-pressed="false">Naive CPU</button>
              </div>
            </div>

            <div class="story-stage-bar">
              <div class="story-pill-group" role="group" aria-label="Depth ViT resolution">
                ${sizeButtonsHtml}
              </div>

              <div class="story-stage-metrics" data-metrics="ch2">
                -- fps  ·  p99 -- ms  ·  Fast GPU -- ms  ·  Depth -- ms
              </div>
            </div>

            <div class="story-status-note" data-status="ch2">
              252px · 324 patches (1.6× attention vs 224px) — Click Load Depth Anything V2, then compare Worker Isolated vs. Naive CPU.
            </div>
          </div>
        </section>

        <!-- ===============================================================
             CHAPTER 07 — The Time-Travel Bug (KINOFORM)
             =============================================================== -->
        <section class="story-chapter" id="story-ch7-sync">
          <h2 class="story-h2">
            <span class="story-chapter-num">07</span>The Time-Travel Bug
          </h2>

          <p>
            Flipping the Chapter 06 stage to <strong>Worker Isolated</strong> locks the frame counter to 120 fps, yet waving a hand quickly across the lens exposes a subtler flaw: the depth silhouette lags behind your fingers and snaps forward in jagged steps.
          </p>

          <h3 class="story-h3">1. Why Late Predictions Teleport Backwards</h3>

          <p>
            Suppose the Worker captures a snapshot of frame <code>T₀</code> and finishes its forward pass <code>35 ms</code> later — four 120 Hz refresh ticks into the future at <code>T₄</code>. While the neural network was evaluating <code>T₀</code>, every moving object in the scene kept traveling across the sensor. Writing that arriving texture straight onto the screen pulls the depth silhouette backwards to where the subject stood four frames ago, creating a rhythmic snap-back jitter along moving edges.
          </p>

          <h3 class="story-h3">2. Coarse-to-Fine Optical Flow in &lt;0.2 ms</h3>

          <p>
            Keeping a 15–30 Hz model locked onto a 120 Hz video stream requires a per-pixel velocity vector <code>(u, v)</code> recording how brightness shifted since the previous frame. <strong>Lucas-Kanade optical flow</strong> starts from brightness constancy: a patch keeps roughly the same luminance across consecutive frames, tying its spatial and temporal intensity changes together via <code>Iₓ·u + Iᵧ·v + Iₜ = 0</code>. At a single pixel, one linear equation leaves two velocity unknowns unconstrained — looking along a uniform moving edge reveals motion across the line, never motion sliding parallel to it, the classic <strong>aperture problem</strong>.
          </p>

          <p>
            Aggregating spatial derivatives <code>∂I/∂x</code> and <code>∂I/∂y</code> against the temporal difference <code>∂I/∂t</code> across a weighted <code>5×5</code> Gaussian neighborhood closes that gap, forming an overdetermined <code>2×2</code> linear system solved in parallel at every pixel for <code>(u, v)</code>. That local linear model still breaks down whenever fast motion jumps 16 pixels in a single frame, far wider than a <code>5×5</code> window. Kinoform therefore downsamples luminance into a <strong>3-level Gaussian pyramid</strong> — <code>256×144 → 128×72 → 64×36</code> — where a 16 px leap shrinks to just <strong>4 px</strong> at ¼ scale; each finer level doubles that coarse guess and refines only the remaining sub-pixel residual, finishing all three scales in <strong>&lt;0.2 ms</strong> on the GPU:
          </p>

          <figure class="story-diagram-card">
            <svg class="story-svg-diagram" viewBox="0 0 840 202" role="img" aria-label="3-level coarse-to-fine optical flow pyramid shrinking a 16-pixel jump to 4 pixels at Level 2 then refining up to 16.2 pixels at Level 0">
              <defs>
                <marker id="kf-arr-pyr-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#96601a" />
                </marker>
                <marker id="kf-arr-pyr-c" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#1f5673" />
                </marker>
                <marker id="kf-arr-pyr-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#246850" />
                </marker>
              </defs>

              <text x="18" y="20" class="dg-eyebrow">COARSE-TO-FINE LUCAS-KANADE PYRAMID · TRACKING A FAST 16 PX MOVE IN &lt;0.2 MS</text>

              <!-- Level 2: 64x36 (Coarse) -->
              <rect x="20" y="40" width="218" height="122" rx="2" class="dg-box" stroke="#96601a" />
              <text x="32" y="58" class="dg-title" fill="#96601a">LEVEL 2 · 64×36 (¼ Scale)</text>
              <text x="32" y="73" class="dg-sub">16 px move shrinks to 4.0 px</text>
              <rect x="36" y="86" width="184" height="58" rx="2" fill="#efeae0" stroke="#cfc8ba" />
              <rect x="74" y="96" width="44" height="38" rx="1" fill="rgba(150,96,26,0.12)" stroke="#96601a" stroke-dasharray="3 2" />
              <circle cx="88" cy="115" r="4" fill="#6c675d" />
              <circle cx="110" cy="115" r="4" fill="#96601a" />
              <path d="M93 115 L105 115" class="dg-wire" stroke="#96601a" marker-end="url(#kf-arr-pyr-a)" />
              <text x="122" y="113" class="dg-micro" fill="#96601a">Δ = 4.0 px</text>
              <text x="122" y="126" class="dg-sub">fits 5×5 ✓</text>

              <!-- Arrow L2 -> L1 -->
              <path d="M238 101 L296 101" class="dg-wire" stroke="#96601a" marker-end="url(#kf-arr-pyr-a)" />
              <text x="270" y="91" text-anchor="middle" class="dg-micro" fill="#96601a">×2 scale</text>

              <!-- Level 1: 128x72 (Mid) -->
              <rect x="302" y="40" width="218" height="122" rx="2" class="dg-box" stroke="#1f5673" />
              <text x="314" y="58" class="dg-title" fill="#1f5673">LEVEL 1 · 128×72 (½ Scale)</text>
              <text x="314" y="73" class="dg-sub">Pre-warp 8.0 px + 0.1 residual</text>
              <rect x="318" y="86" width="184" height="58" rx="2" fill="#efeae0" stroke="#cfc8ba" />
              <path d="M336 115 L392 115" class="dg-wire" stroke="#96601a" stroke-dasharray="3 2" />
              <path d="M392 115 L414 110" class="dg-wire" stroke="#1f5673" marker-end="url(#kf-arr-pyr-c)" />
              <circle cx="336" cy="115" r="3.5" fill="#6c675d" />
              <circle cx="418" cy="109" r="4" fill="#1f5673" />
              <text x="428" y="112" class="dg-micro" fill="#1f5673">8.1 px</text>
              <text x="428" y="125" class="dg-sub">+0.1 resid</text>

              <!-- Arrow L1 -> L0 -->
              <path d="M520 101 L578 101" class="dg-wire" stroke="#1f5673" marker-end="url(#kf-arr-pyr-c)" />
              <text x="552" y="91" text-anchor="middle" class="dg-micro" fill="#1f5673">×2 scale</text>

              <!-- Level 0: 256x144 (Fine) -->
              <rect x="584" y="40" width="236" height="122" rx="2" class="dg-box-accent" />
              <text x="596" y="58" class="dg-title" fill="#246850">LEVEL 0 · 256×144 (Fine Flow)</text>
              <text x="596" y="73" class="dg-sub">Sub-pixel lock + temporal blend</text>
              <rect x="600" y="86" width="204" height="58" rx="2" fill="#efeae0" stroke="rgba(36,104,80,0.38)" />
              <path d="M616 115 L686 108" class="dg-wire" stroke="#1f5673" stroke-dasharray="3 2" />
              <path d="M686 108 L704 106" class="dg-wire" stroke="#246850" marker-end="url(#kf-arr-pyr-g)" />
              <circle cx="616" cy="115" r="3.5" fill="#6c675d" />
              <circle cx="708" cy="106" r="4.5" fill="#246850" />
              <text x="720" y="109" class="dg-micro" fill="#246850">16.2 px</text>
              <text x="720" y="123" class="dg-sub">sub-pixel</text>

              <text x="20" y="186" class="dg-sub">Result: dense rgba16float velocity field (vx, vy, magnitude, confidence) feeds both flow accumulators every frame.</text>
            </svg>
            <figcaption>
              Why a pyramid beats single-scale flow: shrinking the image 4× turns a fast 16 px jump into a 4 px step inside a 5×5 Lucas-Kanade window, then two ×2 refinement passes restore crisp silhouette boundaries.
            </figcaption>
          </figure>

          <h3 class="story-h3">3. Why Naive Warping Melts — and the Dual-Accumulator Fix</h3>

          <p>
            With velocity known at every pixel, a tempting shortcut is to warp <code>displayDepth[t−1]</code> forward by optical flow on every frame. Run that loop for half a second and sharp boundaries dissolve into fog: bilinear filtering slightly blurs every texture lookup, and feeding an already-interpolated texture back into the next pass compounds that blur exponentially. Every warp must also sample in reverse using <strong>backward pull sampling</strong>, computing <code>srcUv = uv − flow</code> so each output GPU thread asks where its own texel arrived from instead of scattering forward into holes and write-race collisions.
          </p>

          <p>
            Kinoform avoids both snap-back and recursive blur using <strong>two persistent GPU flow accumulators</strong>. The first accumulator, <code>inFlightAccum</code>, resets the moment a snapshot leaves for the Worker at <code>T₀</code> and sums frame-by-frame motion while inference runs. As soon as late <code>Depth(T₀)</code> lands at <code>T₄</code>, <code>catchUpAnchor()</code> warps it forward once by <code>inFlightAccum</code> to build a sharp <code>anchorDepth</code> aligned with the current frame.
          </p>

          <p>
            From <code>T₄</code> forward, a second accumulator, <code>sinceAnchorAccum</code>, tracks total displacement since that anchor was created. On every 120 Hz tick, <code>projectDepth()</code> warps the crisp <code>anchorDepth</code> directly by <code>sinceAnchorAccum</code> in one non-recursive hop, using edge-preserving sampling so sharp depth cliffs never sprout blurry mid-air halos.
          </p>

          <div data-sim-host="temporal-sync"></div>

          ${ch3CodeHtml}

          <p>
            Inspect the real shaders live below. The center seam splits raw video on the left against depth contours and edges on the right — toggle between <strong>Raw Stale Depth (Pop)</strong> and <strong>Optical-Flow Catch-Up</strong> as objects cross the seam.
          </p>

          <div class="story-stage-card" data-stage-figure="ch3">
            <div class="story-stage-viewport" data-stage-slot="ch3"></div>

            <div class="story-stage-bar">
              <div class="story-pill-group" role="group" aria-label="Optical-flow depth alignment">
                <button type="button" class="story-ctrl-btn" data-warp="off" aria-pressed="false">
                  Raw Stale Depth (Pop)
                </button>
                <button type="button" class="story-ctrl-btn active" data-warp="on" aria-pressed="true">
                  Optical-Flow Catch-Up
                </button>
              </div>

              <div class="sim-group">
                <button type="button" class="story-ctrl-btn" data-action="toggle-pause" aria-pressed="false">
                  Pause
                </button>
                <button type="button" class="story-ctrl-btn primary" data-action="ch3-load-depth">
                  Load Depth
                </button>
              </div>
            </div>

            <div class="story-status-note" data-status="ch3">
              Split Alignment (left: raw video, right: depth contours &amp; edges). Toggle between stale depth and optical-flow catch-up as objects cross the seam.
            </div>
          </div>
        </section>

        <!-- ===============================================================
             CHAPTER 08 — Shaping Light With Phase (KINOFORM)
             =============================================================== -->
        <section class="story-chapter" id="story-ch8-optics">
          <h2 class="story-h2">
            <span class="story-chapter-num">08</span>Shaping Light With Phase
          </h2>

          <p>
            Once optical flow pins every depth edge onto live motion at 120 Hz, the depth map stops acting like a lagging debug overlay and starts behaving like physical geometry capable of bending the video’s own light. That principle gave the <strong>kinoform</strong> its name at IBM in 1969, when L. B. Lesem, P. M. Hirsch, and J. A. Jordan built a computer-generated optical element that steers an image without throwing light away. Darkening an amplitude mask absorbs ~70% of incoming light to carve brightness patterns; etching microscopic thickness steps into transparent glass instead refracts every wavefront cleanly according to its local phase slope <code>∇φ</code>.
          </p>

          <p>
            Inside VRAM, four typed fields now stay locked to the 120 Hz clock: <code>DepthField</code> for elevation, <code>VectorField</code> for pixel velocity, <code>MaskField</code> for foreground silhouette boundaries, and <code>PointBuffer</code> for pose landmarks. Treating <code>DepthField</code> as a continuous thickness profile, <code>render.wgsl</code> computes a <code>3×3</code> Sobel depth gradient <code>∇d</code> in a single <code>~0.12 ms</code> pass to tilt a virtual glass normal, splitting red, green, and blue texture samples along steep depth cliffs instead of drawing flat UI overlays across the picture.
          </p>

          <figure class="story-diagram-card">
            <svg class="story-svg-diagram" viewBox="0 0 840 248" role="img" aria-label="1969 IBM phase-only kinoform optics contrasted with amplitude masks, and digital Sobel depth-gradient refraction into RGB chromatic dispersion">
              <defs>
                <marker id="kf-arr-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#1f5673" />
                </marker>
                <marker id="kf-arr-ok" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#246850" />
                </marker>
                <marker id="kf-arr-red-p" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#b6382b" />
                </marker>
                <marker id="kf-arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#96601a" />
                </marker>
              </defs>

              <!-- LEFT PANEL: 1969 Physical Optics (Amplitude Mask vs Phase Kinoform) -->
              <text x="18" y="20" class="dg-eyebrow" fill="#246850">1. IBM 1969: AMPLITUDE MASK VS. PHASE KINOFORM</text>

              <!-- Top sub-box: Amplitude Mask -->
              <rect x="18" y="32" width="380" height="84" rx="2" class="dg-box" stroke="#cfc8ba" />
              <text x="30" y="48" class="dg-micro" fill="#b6382b">AMPLITUDE MASK (BLOCKS LIGHT)</text>
              <!-- Incoming rays -->
              <line x1="34" y1="68" x2="152" y2="68" stroke="#857f74" stroke-width="1.4" />
              <line x1="34" y1="84" x2="152" y2="84" stroke="#857f74" stroke-width="1.4" />
              <line x1="34" y1="100" x2="152" y2="100" stroke="#857f74" stroke-width="1.4" />
              <!-- Opaque blocker bars -->
              <rect x="154" y="58" width="12" height="18" fill="#b6382b" opacity="0.88" />
              <rect x="154" y="92" width="12" height="18" fill="#b6382b" opacity="0.88" />
              <!-- Only center ray passes -->
              <line x1="166" y1="84" x2="290" y2="84" stroke="#1f5673" stroke-width="1.4" marker-end="url(#kf-arr-cyan)" />
              <text x="298" y="79" class="dg-sub">~70% light</text>
              <text x="298" y="93" class="dg-sub">thrown away</text>

              <!-- Bottom sub-box: Phase Kinoform -->
              <rect x="18" y="128" width="380" height="102" rx="2" class="dg-box-accent" />
              <text x="30" y="145" class="dg-micro" fill="#246850">PHASE KINOFORM (BENDS WAVEFRONT — 100% TRANSMISSION)</text>
              <!-- Incoming parallel wavefronts -->
              <line x1="34" y1="168" x2="146" y2="168" stroke="#1f5673" stroke-width="1.4" />
              <line x1="34" y1="186" x2="146" y2="186" stroke="#1f5673" stroke-width="1.4" />
              <line x1="34" y1="204" x2="146" y2="204" stroke="#1f5673" stroke-width="1.4" />
              <!-- Etched transparent staircase phase profile -->
              <path d="M150 156 L160 156 L160 172 L168 172 L168 188 L176 188 L176 208 L166 208 L166 218 L150 218 Z" fill="rgba(31,86,115,0.16)" stroke="#1f5673" stroke-width="1.3" />
              <!-- Bent focusing rays attached directly to each etched step -->
              <path d="M160 168 L288 184" class="dg-wire" stroke="#246850" marker-end="url(#kf-arr-ok)" />
              <path d="M168 186 L288 186" class="dg-wire" stroke="#246850" marker-end="url(#kf-arr-ok)" />
              <path d="M176 204 L288 188" class="dg-wire" stroke="#246850" marker-end="url(#kf-arr-ok)" />
              <circle cx="295" cy="186" r="5" fill="#246850" opacity="0.9" />
              <text x="308" y="182" class="dg-sub">Phase gradient</text>
              <text x="308" y="196" class="dg-sub">steers light</text>

              <!-- Vertical Divider -->
              <line x1="418" y1="12" x2="418" y2="234" stroke="#d5cfc2" stroke-width="1" />

              <!-- RIGHT PANEL: Digital Kinoform (Depth Slope -> Normal -> RGB Dispersion) -->
              <text x="438" y="20" class="dg-eyebrow" fill="#1f5673">2. DIGITAL KINOFORM: DEPTH SLOPE → NORMAL</text>

              <rect x="438" y="32" width="384" height="198" rx="2" class="dg-box" stroke="#cfc8ba" />
              <!-- 1D Depth height profile curve -->
              <text x="454" y="52" class="dg-sub">DepthField(x) height profile across a foreground edge:</text>
              <path d="M454 152 L564 152 C600 152, 610 88, 656 88 L802 88" fill="none" stroke="#246850" stroke-width="2.2" />
              <path d="M454 152 L564 152 C600 152, 610 88, 656 88 L802 88 L802 164 L454 164 Z" fill="rgba(36,104,80,0.09)" />
              <text x="458" y="144" class="dg-micro" fill="#6c675d">background (far)</text>
              <text x="694" y="80" class="dg-micro" fill="#246850">foreground (near)</text>

              <!-- Tangent slope & tilted surface normal N at inflection point (606, 120) -->
              <circle cx="606" cy="120" r="4.5" fill="#171614" />
              <path d="M606 120 L566 94" class="dg-wire" stroke="#96601a" marker-end="url(#kf-arr-amber)" />
              <text x="454" y="74" class="dg-micro" fill="#96601a">3×3 Sobel Normal N</text>
              <text x="454" y="87" class="dg-sub">tilts at steep slope</text>

              <!-- Chromatic R/G/B refracted UV sample offsets -->
              <path d="M606 120 L674 124" class="dg-wire" stroke="#b6382b" marker-end="url(#kf-arr-red-p)" />
              <path d="M606 120 L676 136" class="dg-wire" stroke="#246850" marker-end="url(#kf-arr-ok)" />
              <path d="M606 120 L674 148" class="dg-wire" stroke="#1f5673" marker-end="url(#kf-arr-cyan)" />
              <text x="684" y="128" class="dg-micro" fill="#b6382b">uvR (+disp)</text>
              <text x="684" y="140" class="dg-micro" fill="#246850">uvG (base)</text>
              <text x="684" y="152" class="dg-micro" fill="#1f5673">uvB (−disp)</text>

              <!-- Bottom 4-field VRAM summary strip -->
              <rect x="454" y="176" width="352" height="40" rx="2" fill="#efeae0" stroke="rgba(31,86,115,0.34)" />
              <text x="466" y="193" class="dg-micro" fill="#171614">render.wgsl · 1 pass · draw(3) · ~0.12 ms @ 120 Hz</text>
              <text x="466" y="208" class="dg-sub">Samples frameTex + depthTex + flowTex + mask/feedback in VRAM</text>
            </svg>
            <figcaption>
              Left: Lesem, Hirsch &amp; Jordan’s 1969 phase-only optical element steers light by gradient instead of blocking it. Right: <code>render.wgsl</code> turns 3×3 Sobel depth slopes into tilted surface normals that refract R, G, and B channels in one fullscreen pass.
            </figcaption>
          </figure>

          <h3 class="story-h3">Three GPU Shader Primitives</h3>

          <p>
            <strong>One oversized triangle via <code>draw(3)</code>.</strong> Hardware GPUs always shade fragments in <code>2×2</code> pixel quads so neighboring lanes can exchange finite differences in registers. Covering the viewport with two triangles splits the screen along an invisible diagonal where helper pixels along the seam waste half their shader work; issuing a single clipped triangle over <code>[-1, 3]</code> covers every pixel cleanly with zero diagonal seam.
          </p>

          <p>
            <strong>Scale-invariant lines with <code>fwidth()</code>.</strong> Because fragments already run inside <code>2×2</code> hardware quads, the screen-space derivative <code>fwidth(v)</code> — <code>|∂v/∂x| + |∂v/∂y|</code> — comes nearly free. Dividing isoline distance by <code>fwidth(depth * freq)</code> converts depth elevation straight into screen pixels, keeping topographic contour lines razor-crisp at 1 px across both 1× monitors and Retina displays.
          </p>

          <p>
            <strong>Ping-pong HDR feedback in VRAM.</strong> To leave persistent fluid wakes behind moving subjects, a compute pass samples <code>feedbackTex[prev]</code> at <code>uv − flow</code>, attenuates brightness by a <code>0.93</code> decay factor, injects luminous energy along moving MODNet silhouettes, and stores the result into <code>feedbackTex[curr]</code> in <code>&lt;0.08 ms</code>.
          </p>

          ${ch4CodeHtml}

          <p>
            Switch between <strong>Refraction</strong>, <strong>Contours</strong>, and <strong>Flow Trails</strong> below, scrub the optical gain, or load <strong>MODNet Matte</strong> to carve the foreground silhouette cleanly out of the background.
          </p>

          <div class="story-stage-card" data-stage-figure="ch4">
            <div class="story-stage-viewport" data-stage-slot="ch4"></div>

            <div class="story-stage-bar">
              <div class="story-pill-group" role="group" aria-label="Digital kinoform view mode">
                ${ch4ViewButtonsHtml}
              </div>

              <label class="story-slider-inline">
                <span>Gain</span>
                <input
                  type="range"
                  data-input="ch4-intensity"
                  min="0"
                  max="1.5"
                  step="0.05"
                  value="0.70"
                />
                <span data-readout="ch4-intensity">0.70</span>
              </label>

              <div class="sim-group">
                <button type="button" class="story-ctrl-btn primary" data-action="ch4-load-depth">
                  Load Depth
                </button>
                <button type="button" class="story-ctrl-btn" data-action="load-mask">
                  Load MODNet Matte
                </button>
              </div>
            </div>

            <div class="story-status-note" data-status="ch4">
              Optional: load MODNet Matte for silhouette-masked flow trails.
            </div>
          </div>
        </section>

        <!-- ===============================================================
             CHAPTER 09 — Cascading Models Without Leaving VRAM (KINOFORM)
             =============================================================== -->
        <section class="story-chapter" id="story-ch9-cascade">
          <h2 class="story-h2">
            <span class="story-chapter-num">09</span>Cascading Models Without Leaving VRAM
          </h2>

          <p>
            Crushing a 1080p frame down to a <code>252 px</code> depth grid leaves small or distant subjects only a handful of patches tall. Aiming a second specialist network or sharp optical lensing at one moving subject without dragging megabytes of pixels back into JavaScript demands a <strong>multi-model cascade</strong> whose region search and cropping stay strictly inside VRAM.
          </p>

          <h3 class="story-h3">1. Why Cascades Usually Break Zero-Copy Twice</h3>

          <p>
            In a conventional browser cascade, Stage 1 pulls bounding boxes back into JavaScript, draws the full video frame onto a 2D <code>&lt;canvas&gt;</code>, calls <code>drawImage()</code> and <code>getImageData()</code> to slice out the crop, and uploads those pixels back to the GPU for Stage 2. Every cascade tick pays the GPU↔CPU memory stall twice.
          </p>

          <figure class="story-diagram-card">
            <svg class="story-svg-diagram" viewBox="0 0 840 264" role="img" aria-label="YOLOv8n raw box cloud suppressed via IoU NMS into a 16-byte aligned 256-byte GPU BoxBuffer that drives a VRAM-only ROI crop">
              <defs>
                <marker id="kf-arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#b6382b" />
                </marker>
                <marker id="kf-arr-em" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#246850" />
                </marker>
              </defs>

              <!-- BAND 1: Raw YOLO 8400 Boxes -> IoU NMS -> Top 8 -->
              <text x="18" y="20" class="dg-eyebrow" fill="#96601a">1. WORKER POST-PROCESSING: 8,400 CANDIDATES → IoU NMS → TOP 8 BOXES</text>

              <!-- Mini visual of overlapping candidate boxes -->
              <rect x="18" y="30" width="174" height="72" rx="2" class="dg-box" stroke="#cfc8ba" />
              <rect x="44" y="40" width="62" height="44" fill="none" stroke="rgba(150,96,26,0.4)" stroke-dasharray="2 2" />
              <rect x="50" y="44" width="60" height="42" fill="none" stroke="rgba(150,96,26,0.5)" stroke-dasharray="2 2" />
              <rect x="47" y="42" width="62" height="44" fill="none" stroke="#96601a" stroke-width="1.5" />
              <rect x="122" y="52" width="44" height="36" fill="none" stroke="rgba(150,96,26,0.45)" stroke-dasharray="2 2" />
              <rect x="126" y="54" width="42" height="34" fill="none" stroke="#96601a" stroke-width="1.3" />
              <text x="26" y="96" class="dg-micro" fill="#96601a">[1, 84, 8400] raw</text>

              <path d="M192 66 L248 66" class="dg-wire" stroke="#246850" marker-end="url(#kf-arr-em)" />
              <text x="220" y="57" text-anchor="middle" class="dg-micro" fill="#246850">IoU NMS</text>

              <!-- Clean single winner boxes -->
              <rect x="252" y="30" width="166" height="72" rx="2" class="dg-box" stroke="#246850" />
              <rect x="276" y="42" width="62" height="44" fill="rgba(31,86,115,0.10)" stroke="#1f5673" stroke-width="1.5" />
              <text x="280" y="53" class="dg-micro" fill="#1f5673">#0 · 0.91</text>
              <rect x="352" y="54" width="42" height="32" fill="rgba(150,96,26,0.10)" stroke="#96601a" stroke-width="1.3" />
              <text x="355" y="65" class="dg-micro" fill="#96601a">#1</text>
              <text x="262" y="96" class="dg-micro" fill="#246850">≤ 8 crisp boxes</text>

              <!-- Contrast pill on right: Naive vs Kinoform -->
              <rect x="442" y="30" width="380" height="72" rx="2" fill="rgba(182,56,43,0.07)" stroke="rgba(182,56,43,0.45)" stroke-dasharray="4 3" />
              <text x="456" y="49" class="dg-micro" fill="#b6382b">NAIVE CASCADE: 8.3 MB GPU→CPU + Canvas2D crop + re-upload</text>
              <text x="456" y="66" class="dg-sub">2× full bus copies · GC pressure · breaks 120 Hz pacing</text>
              <text x="456" y="88" class="dg-badge" fill="#246850">KINOFORM: upload 256 B coords (32,000× smaller)</text>

              <!-- BAND 2: Exact 256-Byte GPU Storage Buffer Layout -->
              <text x="18" y="126" class="dg-eyebrow" fill="#246850">2. EXACT 256-BYTE GPU BOXBUFFER MEMORY LAYOUT (16-BYTE WGSL ALIGNED)</text>

              <rect x="18" y="136" width="236" height="44" rx="2" class="dg-box" stroke="#1f5673" />
              <text x="28" y="153" class="dg-micro" fill="#1f5673">bytes 0..15 · boxes[0] (vec4&lt;f32&gt;)</text>
              <text x="28" y="169" class="dg-sub">x0, y0, x1, y1 (normalized UV rect)</text>

              <rect x="260" y="136" width="236" height="44" rx="2" class="dg-box" stroke="#246850" />
              <text x="270" y="153" class="dg-micro" fill="#246850">bytes 16..31 · boxes[1] (vec4&lt;f32&gt;)</text>
              <text x="270" y="169" class="dg-sub">score, classId, 0.0, 0.0 (pad)</text>

              <rect x="502" y="136" width="154" height="44" rx="2" class="dg-box" stroke="#cfc8ba" />
              <text x="514" y="153" class="dg-micro" fill="#6c675d">bytes 32..223</text>
              <text x="514" y="169" class="dg-sub">boxes[2..13] (#1..#6)</text>

              <rect x="662" y="136" width="160" height="44" rx="2" class="dg-box" stroke="#96601a" />
              <text x="672" y="153" class="dg-micro" fill="#96601a">bytes 224..255</text>
              <text x="672" y="169" class="dg-sub">boxes[14..15] (#7)</text>

              <!-- BAND 3: VRAM Affine Crop Execution -->
              <path d="M136 180 L136 212 L214 212" class="dg-wire" stroke="#1f5673" marker-end="url(#kf-arr-em)" />
              <path d="M366 180 L366 188" class="dg-wire" stroke="#246850" marker-end="url(#kf-arr-em)" />
              <rect x="220" y="192" width="292" height="54" rx="2" class="dg-box-accent" />
              <text x="234" y="212" class="dg-title" fill="#171614">roiCrop.wgsl · @workgroup_size(8, 8)</text>
              <text x="234" y="230" class="dg-sub">Reads boxes[0..1] + samples frameTex · 0.04 ms</text>

              <path d="M512 219 L574 219" class="dg-wire" stroke="#246850" marker-end="url(#kf-arr-em)" />
              <rect x="580" y="192" width="242" height="54" rx="2" class="dg-box" stroke="#1f5673" />
              <text x="594" y="212" class="dg-title" fill="#1f5673">roiTex · 320×320 rgba8unorm</text>
              <text x="594" y="230" class="dg-sub">Zero CPU copy → PiP / Stage 2 ML</text>
            </svg>
            <figcaption>
              NMS collapses 8,400 overlapping YOLO guesses into at most 8 boxes packed at exact 16-byte WGSL boundaries (256 bytes total); <code>roiCrop.wgsl</code> slices pixels directly inside VRAM.
            </figcaption>
          </figure>

          <h3 class="story-h3">2. How NMS &amp; 16-Byte GPU Struct Alignment Work</h3>

          <p>
            At <code>640×640</code> resolution, raw <strong>YOLOv8n</strong> emits a dense tensor of shape <code>[1, 84, 8400]</code> spanning three multi-scale feature grids — <code>80² + 40² + 20² = 8,400</code> candidate rectangles, each carrying 4 coordinates plus 80 COCO class confidence scores. Because dozens of overlapping candidates fire across the same subject, the Worker applies <strong>Non-Maximum Suppression (NMS)</strong> to keep the strongest rectangle and discard lower-scoring neighbors whose overlap satisfies <code>IoU &gt; 0.45</code>, distilling the entire grid down to at most the top <code>8</code> boxes.
          </p>

          <p>
            Those surviving boxes pack cleanly into <code>2 × vec4&lt;f32&gt;</code> each — <code>16 × 16 B = 256 bytes</code> in total, matching WGSL’s <code>16-byte</code> struct alignment and sitting <strong>32,000× smaller</strong> than an <code>8.3 MB</code> 1080p frame. Inside VRAM, <code>roiCrop.wgsl</code> reads that tiny storage buffer and slices the primary target straight into a <code>320×320 rgba8unorm</code> texture in <code>0.04 ms</code>, driving both the live bottom-left picture-in-picture crop and selective box refraction below without touching CPU memory:
          </p>

          ${ch5CodeHtml}

          <div class="story-stage-card" data-stage-figure="ch5">
            <div class="story-stage-viewport" data-stage-slot="ch5"></div>

            <div class="story-stage-bar">
              <button
                type="button"
                class="story-ctrl-btn primary"
                data-action="load-detect"
                title="Load YOLOv8n ONNX (${escapeHtml(YOLOV8N_URL)})"
              >
                Load YOLOv8n
              </button>

              <div class="story-pill-group" role="group" aria-label="COCO class filter">
                ${ch5ClassButtonsHtml}
              </div>

              <div class="story-stage-metrics" data-metrics="ch5">
                YOLO -- ms  ·  0 boxes
              </div>
            </div>

            <div class="story-status-note" data-status="ch5">
              Load YOLOv8n to populate the 256-byte GPU BoxBuffer and watch crisp corner brackets plus the bottom-left 320×320 GPU ROI crop PiP.
            </div>
          </div>
        </section>

        <!-- ===============================================================
             CHAPTER 10 — Open the Cabinet (KINOFORM)
             =============================================================== -->
        <section class="story-chapter" id="story-ch10-cabinet">
          <h2 class="story-h2">
            <span class="story-chapter-num">10</span>Open the Cabinet
          </h2>

          <p>
            Four asynchronous neural workers — <strong>Depth Anything V2</strong>, <strong>MODNet</strong>, <strong>MoveNet</strong> pose feeding <code>PointBuffer</code>, and <strong>YOLOv8n</strong> — now share one browser tab alongside the 120 Hz shader passes. Rather than firing every model on the same VSync and crowding submission queues, Kinoform spaces their dispatches across alternating frames using staggered offsets via <code>(frameCounter + offset) % cadence</code>.
          </p>

          <p>
            Verifying that the fast render lane genuinely clears its budget brings the pipeline full circle back to the asynchronous queue of Chapter 04: waiting synchronously on <code>mapAsync()</code> would block the CPU and recreate the readback stall we eliminated. Instead, Kinoform records hardware start and end timestamps into a <strong>3-slot <code>GPUQuerySet</code> ring</strong> — aligned on a <strong>256-byte</strong> stride to satisfy <code>resolveQuerySet</code> — resolving each slot asynchronously across a three-frame buffer without ever pausing the active frame. Specimen 05 and the five-second capture below show those hardware timings live:
          </p>

          <div class="story-specimen-row is-single" aria-label="Chapter 10 interactive micro-program">
            <a class="story-specimen-plate is-green" href="./examples/05-gpu-queryset-ring.html">
              <div class="story-specimen-kicker">
                <span>INTERACTIVE SPECIMEN 05 · HARDWARE GPU PROFILING</span>
                <span class="story-specimen-cta">Launch Specimen →</span>
              </div>
              <div class="story-specimen-title">Non-Blocking 3-Slot GPUQuerySet Ring (256 B Alignment)</div>
              <p class="story-specimen-desc">
                See all three timestamp slots rotate live across the 256-byte aligned resolve buffer while a hardware oscilloscope plots real WGSL compute-pass microseconds across workloads.
              </p>
            </a>
          </div>

          <div class="story-bench-card" aria-label="Verified 120 fps live benchmark results">
            <div class="story-bench-head">
              <span>REFERENCE 5-SECOND CAPTURE · APPLE SILICON 120 HZ PROMOTION DISPLAY · LIVE WEBCAM</span>
              <span class="story-bench-models">Depth Anything V2 (392px) + MODNet + MoveNet</span>
            </div>
            <div class="story-bench-grid">
              <div class="story-bench-stat">
                <span class="k">Display Rate</span>
                <span class="v is-ok">120.0 fps</span>
                <span class="s">600 / 600 frames</span>
              </div>
              <div class="story-bench-stat">
                <span class="k">Frame Time (p50 / p99)</span>
                <span class="v">8.33 / 9.33 ms</span>
                <span class="s">σ = 0.48 ms jitter</span>
              </div>
              <div class="story-bench-stat">
                <span class="k">Fast-Lane GPU</span>
                <span class="v is-accent">0.38 ms</span>
                <span class="s">p95 = 0.57 ms (GPUQuerySet)</span>
              </div>
              <div class="story-bench-stat">
                <span class="k">Dropped / Readbacks</span>
                <span class="v is-ok">0 / 0</span>
                <span class="s">Slow lane: 47.2 ms async</span>
              </div>
            </div>
          </div>

          <div class="story-climax">
            <p>
              From the first eight bytes of an MP4 header to optical-flow-warped geometry on a 120 Hz display, every live figure in Part II ran on one unified 120 Hz typed GPU graph. Open the cabinet inside the Workbench below to inspect, time, and rewire that machine live: pooled <code>rgba16float</code> textures profiled per node via <code>GPUQuerySet</code>, live-editable WGSL passes, GPU particle and fluid motion steered by the scene’s own depth and flow fields, Lesem, Hirsch &amp; Jordan’s 1969 two-pass Fresnel diffraction optics, two-stage ROI→Depth cascades, and hardware <code>WebCodecs</code> export back out to a <code>+faststart</code> MP4 file.
            </p>
            <div class="story-climax-actions">
              <button
                type="button"
                class="story-cta-primary"
                data-action="open-workbench"
                data-preset="layered-optics"
              >
                Open Layered Shader Workbench →
              </button>
              <button
                type="button"
                class="story-cta-secondary"
                data-action="open-workbench"
                data-preset="fresnel-kinoform"
              >
                Try Fresnel Kinoform (1969)
              </button>
              <button
                type="button"
                class="story-cta-secondary"
                data-action="open-workbench"
                data-preset="custom-wgsl-lab"
              >
                Live Custom WGSL Lab
              </button>
              <button
                type="button"
                class="story-cta-secondary"
                data-action="open-reference"
              >
                Open 12-Stage Reference
              </button>
              <a
                class="story-cta-secondary"
                href="./examples/index.html"
                style="text-decoration:none;display:inline-flex;align-items:center;"
              >
                Open 7-Specimen Visual Atlas →
              </a>
            </div>
          </div>

          <section class="story-references" aria-label="Primary Sources and Specifications">
            <h3 class="story-ref-heading">Primary Sources &amp; Specifications</h3>
            <div class="story-ref-grid">
              <div class="story-ref-group">
                <div class="story-ref-label">Browser Video &amp; GPU Standards</div>
                <ul class="story-ref-list">
                  <li>
                    <a href="https://www.w3.org/TR/webcodecs/" target="_blank" rel="noopener noreferrer">W3C WebCodecs Specification</a>
                    &amp;
                    <a href="https://www.w3.org/TR/webcodecs-codec-registry/" target="_blank" rel="noopener noreferrer">Codec Registry</a>
                  </li>
                  <li>
                    <a href="https://www.w3.org/TR/webgpu/" target="_blank" rel="noopener noreferrer">W3C WebGPU</a>
                    &amp;
                    <a href="https://www.w3.org/TR/WGSL/" target="_blank" rel="noopener noreferrer">WGSL Shading Language</a>
                  </li>
                  <li>
                    <a href="https://developer.mozilla.org/en-US/docs/Web/API/GPUExternalTexture" target="_blank" rel="noopener noreferrer">MDN: GPUExternalTexture</a>
                    ·
                    <a href="https://developer.mozilla.org/en-US/docs/Web/API/HTMLVideoElement/requestVideoFrameCallback" target="_blank" rel="noopener noreferrer">requestVideoFrameCallback</a>
                  </li>
                  <li>
                    <a href="https://developer.mozilla.org/en-US/docs/Web/API/RTCRtpScriptTransform" target="_blank" rel="noopener noreferrer">MDN: RTCRtpScriptTransform</a>
                    ·
                    <a href="https://developer.mozilla.org/en-US/docs/Web/API/MediaStreamTrackProcessor" target="_blank" rel="noopener noreferrer">MediaStreamTrackProcessor</a>
                  </li>
                  <li>
                    <a href="https://developer.mozilla.org/en-US/docs/Web/API/Web_Workers_API/Transferable_objects" target="_blank" rel="noopener noreferrer">MDN: Transferable Objects</a>
                    ·
                    <a href="https://www.iso.org/standard/83102.html" target="_blank" rel="noopener noreferrer">ISO/IEC 14496-12 (ISO BMFF)</a>
                  </li>
                  <li>
                    <a href="https://github.com/gpac/mp4box.js" target="_blank" rel="noopener noreferrer">MP4Box.js</a>
                    ·
                    <a href="https://github.com/Vanilagy/mp4-muxer" target="_blank" rel="noopener noreferrer">mp4-muxer</a>
                  </li>
                </ul>
              </div>

              <div class="story-ref-group">
                <div class="story-ref-label">Optics, Vision Models &amp; Runtime</div>
                <ul class="story-ref-list">
                  <li>
                    <a href="https://doi.org/10.1147/rd.132.0150" target="_blank" rel="noopener noreferrer">Lesem, Hirsch &amp; Jordan (1969) — The Kinoform (IBM JRD)</a>
                  </li>
                  <li>
                    <a href="https://arxiv.org/abs/2406.09414" target="_blank" rel="noopener noreferrer">Depth Anything V2 (Yang et al., 2024)</a>
                    ·
                    <a href="https://huggingface.co/onnx-community/depth-anything-v2-small" target="_blank" rel="noopener noreferrer">ONNX weights</a>
                  </li>
                  <li>
                    <a href="https://arxiv.org/abs/2011.11961" target="_blank" rel="noopener noreferrer">MODNet (Ke et al., AAAI 2022)</a>
                    ·
                    <a href="https://huggingface.co/Xenova/modnet" target="_blank" rel="noopener noreferrer">ONNX weights</a>
                  </li>
                  <li>
                    <a href="https://blog.tensorflow.org/2021/05/next-generation-pose-detection-with-movenet-and-tensorflowjs.html" target="_blank" rel="noopener noreferrer">MoveNet SinglePose Lightning</a>
                    ·
                    <a href="https://huggingface.co/onnx-community/movenet-lightning-web" target="_blank" rel="noopener noreferrer">ONNX weights</a>
                  </li>
                  <li>
                    <a href="https://docs.ultralytics.com/models/yolov8/" target="_blank" rel="noopener noreferrer">Ultralytics YOLOv8</a>
                    ·
                    <a href="https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html" target="_blank" rel="noopener noreferrer">ONNX Runtime Web (WebGPU EP)</a>
                  </li>
                </ul>
              </div>
            </div>
          </section>

          <footer class="story-colophon">
            <p>
              Kinoform · Named after L. B. Lesem, P. M. Hirsch, and J. A. Jordan, Jr.,
              <a href="https://doi.org/10.1147/rd.132.0150" target="_blank" rel="noopener noreferrer"><em>“The Kinoform: A New Wavefront Reconstruction Device,”</em></a>
              IBM Journal of Research and Development, Vol. 13, No. 2, pp. 150–155 (March 1969).
            </p>
          </footer>
        </section>
      </article>
    `;
  }
}
