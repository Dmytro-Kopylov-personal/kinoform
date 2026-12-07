import { SimFramePipe } from './simFramePipe';
import { SimFrameClock } from './simFrameClock';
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

  setProbeBadge(
    refs.probeTrack,
    'TrackProcessor',
    caps.mediaStreamTrackProcessor ? 'ok' : 'no',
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

  // Chapter 04 controls
  ch4ViewBtns: Map<'refract' | 'contours' | 'trails', HTMLButtonElement>;
  ch4IntensitySlider: HTMLInputElement;
  ch4IntensityVal: HTMLElement;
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
  private readonly simPipe: SimFramePipe;
  private readonly simClock: SimFrameClock;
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

  constructor(
    container: HTMLElement,
    adapter: GPUAdapter | null,
    callbacks: StoryCallbacks,
  ) {
    this.container = container;
    this.callbacks = callbacks;

    this.container.innerHTML = this.buildMarkup();
    this.refs = this.collectRefs();

    const simPipeHost = this.must<HTMLElement>('[data-sim-host="frame-pipe"]');
    const simClockHost = this.must<HTMLElement>('[data-sim-host="frame-clock"]');
    this.simPipe = new SimFramePipe(simPipeHost);
    this.simClock = new SimFrameClock(simClockHost);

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

    r.ch2LoadDepth.disabled = state.depthLoading || state.depthReady;
    r.ch2LoadDepth.classList.toggle('primary', !state.depthReady);
    setTextIfChanged(
      r.ch2LoadDepth,
      state.depthLoading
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
        : 'Fast GPU -- ms';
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

    r.ch3LoadDepthHint.hidden = state.depthReady;
    r.ch3LoadDepthHint.disabled = state.depthLoading;
    setTextIfChanged(
      r.ch3LoadDepthHint,
      state.depthLoading ? 'Loading Depth…' : 'Load Depth',
    );

    const ch3Text = state.depthReady
      ? state.warpEnabled
        ? 'Split Alignment (left: raw video, right: depth contours) · Optical-Flow Catch-Up ON — contours stay pinned to moving edges.'
        : 'Split Alignment (left: raw video, right: depth contours) · Raw Stale Depth ON — watch silhouettes lag and snap back on each worker tick.'
      : 'Split Alignment · Load Depth Anything V2 (here or in Chapter 02) to observe stale depth snap-back vs. optical-flow catch-up live.';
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

    r.ch4LoadMask.disabled = state.maskLoading || state.maskReady;
    setTextIfChanged(
      r.ch4LoadMask,
      state.maskLoading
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
    r.ch5LoadDetect.disabled = state.detectLoading || state.detectReady;
    r.ch5LoadDetect.classList.toggle('primary', !state.detectReady);
    setTextIfChanged(
      r.ch5LoadDetect,
      state.detectLoading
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
    this.simPipe.destroy();
    this.simClock.destroy();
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

    // Workbench CTA (Chapter 06)
    this.must<HTMLButtonElement>('[data-action="open-workbench"]').addEventListener(
      'click',
      () => {
        this.callbacks.onOpenWorkbench('full-studio');
      },
      { signal },
    );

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

    return `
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
            <span>KINOFORM · AN INTERACTIVE FIELD GUIDE</span>
          </div>

          <h1 class="story-title">47 Milliseconds Inside an 8-Millisecond Window</h1>

          <p class="story-lead">
            How a web browser turns compressed video bytes into 120 fps real-time vision —
            explained from first principles, live on your own GPU.
          </p>

          <div class="story-prose" style="margin-top: 24px;">
            <p>
              Most developers treat <code>&lt;video&gt;</code> as a black box: point it at a stream, press play, and let the browser figure it out.
              The moment you try to run computer vision on those frames, everything freezes to 14 fps, overlays jitter backwards in time, and tabs mysteriously stall without throwing an error.
              Let’s open the box one layer at a time.
            </p>
          </div>
        </header>

        <!-- ===============================================================
             CHAPTER 01 — A Frame Is Not an Image
             =============================================================== -->
        <section class="story-chapter" id="story-ch1">
          <h2 class="story-h2">
            <span class="story-chapter-num">01</span>A Frame Is Not an Image
          </h2>

          <p>
            If you have never worked with video in the browser, the single most useful mental model is also the simplest:
            a video file is <strong>not</strong> a stack of PNGs waiting for JavaScript to read.
            Before a pixel ever reaches your screen, video passes through three completely different layers:
          </p>

          <ul class="story-list">
            <li>
              <strong>Container (MP4, WebM):</strong> an outer envelope holding timestamps, audio tracks, and keyframe tables so seeking doesn’t scan the file from byte zero. It knows nothing about pixels.
            </li>
            <li>
              <strong>Compressed Bitstream (H.264, VP9, AV1):</strong> raw 1080p video at 60 fps is roughly 500 MB/s. Codecs shrink it by 100×–300× by storing occasional full pictures (<em>keyframes</em>) and describing every frame in between as motion deltas from earlier frames.
            </li>
            <li>
              <strong>Decoded Surface (<code>VideoFrame</code>):</strong> dedicated hardware silicon expands those chunks into a <code>VideoFrame</code> — a handle pointing to a surface in <strong>hardware GPU memory</strong>, not a JavaScript byte array.
            </li>
          </ul>

          <p>
            Browsers expose three distinct entry hooks into this pipeline. Newcomers often confuse them because they all sit under “web video,” yet each taps a different stage:
          </p>

          <ol class="story-list">
            <li>
              <strong>WebCodecs (<code>VideoDecoder</code>):</strong> low-level hardware decode of compressed file or stream chunks into <code>VideoFrame</code> handles. Importantly, WebCodecs has <strong>no built-in demuxer</strong> — you still parse the MP4/WebM container first before feeding encoded chunks in.
            </li>
            <li>
              <strong><code>MediaStreamTrackProcessor</code> / <code>&lt;video&gt;</code>:</strong> the direct path for live cameras, screen capture, and media elements, handing you decoded <code>VideoFrame</code> surfaces as they arrive.
            </li>
            <li>
              <strong>WebRTC Encoded Transform (<code>RTCRtpScriptTransform</code>):</strong> operates <em>earlier</em>, on <strong>compressed bitstream frames</strong> before decode (or after encode). You inspect NAL units, headers, and transport metadata — not pixels.
            </li>
          </ol>

          <div class="story-callout">
            <p>
              <strong>Trap 1 — The silent tab freeze (<code>videoFrame.close()</code>).</strong>
              Hardware decoders own a small fixed pool of OS memory buffers (often 8–20 frames deep). If you wait for JavaScript garbage collection instead of calling <code>videoFrame.close()</code> explicitly, the pool drains and the browser stops delivering frames without throwing an exception.
            </p>
            <p>
              <strong>Trap 2 — The 500 MB/s CPU bus detour.</strong>
              Calling <code>ctx2d.drawImage()</code> + <code>getImageData()</code> drags <strong>8.3 MB per 1080p frame</strong> (<code>~500 MB/s</code> at 60 fps) across the GPU/CPU bus. Instead, WebGPU’s <code>device.importExternalTexture()</code> binds the frame directly on the GPU — with one catch: it <strong>expires at the end of the current JavaScript task</strong>, so you blit it once in WGSL into a persistent <code>GPUTexture</code>.
            </p>
          </div>

          <div data-sim-host="frame-pipe"></div>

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
        </section>

        <!-- ===============================================================
             CHAPTER 02 — Breaking the 8-Millisecond Clock
             =============================================================== -->
        <section class="story-chapter" id="story-ch2">
          <h2 class="story-h2">
            <span class="story-chapter-num">02</span>Breaking the 8-Millisecond Clock
          </h2>

          <p>
            Keeping frames in GPU memory solves the bandwidth trap, only to hit a harder wall: the display clock.
            A 60 Hz display gives you <strong>16.7 ms</strong> to prepare each frame. On a 120 Hz ProMotion display, that window drops to <strong>8.3 ms</strong>.
          </p>

          <p>
            A real neural depth network — <strong>Depth Anything V2 Small</strong> — takes <strong>15–47 ms</strong> per inference even on WebGPU.
            If your render loop waits for the network to finish before presenting the next frame, your display immediately collapses to ~20 fps.
          </p>

          <p>
            Resolution makes the cliff even steeper. Depth Anything V2 is a <strong>Vision Transformer (ViT)</strong>: it slices the image into <code>14×14</code> patches and runs self-attention comparing <em>every patch against every other patch</em> (O(N²)).
            Moving from <code>224px</code> (<strong>256 patches</strong>) to <code>518px</code> (<strong>1,369 patches</strong>) isn’t 2.3× more work — it is <strong>~28× more attention comparisons</strong>.
          </p>

          <div data-sim-host="frame-clock"></div>

          <p>
            Now test the real pipeline live on your own GPU. Click <strong>Load Depth Anything V2</strong> below, step across the ViT resolutions, and flip between <strong>Worker Isolated</strong> and <strong>Naive CPU</strong> to watch frame rate and p99 latency diverge in real time.
          </p>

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
             CHAPTER 03 — The Time-Travel Bug
             =============================================================== -->
        <section class="story-chapter" id="story-ch3">
          <h2 class="story-h2">
            <span class="story-chapter-num">03</span>The Time-Travel Bug
          </h2>

          <p>
            Decoupling depth inference into a Web Worker restores a smooth 120 fps display — and exposes a subtle temporal bug that surprises even seasoned graphics engineers.
          </p>

          <p>
            Suppose the worker starts analyzing frame <code>T</code>, and finishes four display frames later at <code>T + 4</code>.
            By the time that depth map arrives, objects in the scene have moved. If you overwrite the display directly with the arriving texture, the depth map <strong>teleports backwards into the past</strong> on every inference tick, creating a rhythmic snap-back jitter along moving silhouettes.
          </p>

          <p>
            The fix stays entirely on the GPU. Every display frame, Kinoform runs a tiny <strong>3-level pyramidal optical-flow shader</strong> (<code>&lt; 0.2 ms</code>) to measure how pixels moved since the previous frame.
            While the model is thinking, a shader accumulates that motion into <code>inFlightAccum</code>. The moment the late depth map lands, one pass warps it forward to <em>now</em> — and between ticks, each frame projects smoothly from the latest settled depth field rather than recursively warping an already-warped texture into blur.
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
             CHAPTER 04 — Shaping Light With Phase
             =============================================================== -->
        <section class="story-chapter" id="story-ch4">
          <h2 class="story-h2">
            <span class="story-chapter-num">04</span>Shaping Light With Phase
          </h2>

          <p>
            In 1969, L. B. Lesem, P. M. Hirsch, and J. A. Jordan at IBM invented the <strong>kinoform</strong> — a computer-generated optical element etched with microscopic phase steps that bends light purely through phase instead of blocking it with dark masks.
          </p>

          <p>
            Once perception models output GPU-resident fields — <code>DepthField</code>, <code>VectorField</code>, <code>MaskField</code>, and <code>PointBuffer</code> — at 120 fps instead of JSON arrays on the CPU, they stop being slow debug overlays.
            They become <strong>digital kinoforms</strong>, driving glassy refraction, topographic depth contours, and fluid advection trails directly in WGSL.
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

              <button type="button" class="story-ctrl-btn" data-action="load-mask">
                Load MODNet Matte
              </button>
            </div>

            <div class="story-status-note" data-status="ch4">
              Optional: load MODNet Matte for silhouette-masked flow trails.
            </div>
          </div>
        </section>

        <!-- ===============================================================
             CHAPTER 05 — Cascading Models Without Leaving VRAM
             =============================================================== -->
        <section class="story-chapter" id="story-ch5">
          <h2 class="story-h2">
            <span class="story-chapter-num">05</span>Cascading Models Without Leaving VRAM
          </h2>

          <p>
            Real-world vision apps rarely stop at a single network. A common production pattern is a cascade:
            <strong>Object Detector → Crop Region of Interest → Secondary Model or Effect</strong>.
            Normally, you read bounding boxes back to JavaScript, slice pixels out of a 2D <code>&lt;canvas&gt;</code>, and re-upload that crop to the GPU — breaking zero-copy twice.
          </p>

          <p>
            Instead, Kinoform uploads only the top 8 boxes into a <strong>256-byte GPU storage buffer</strong> (<code>BoxBuffer</code>) and lets a compact WGSL compute kernel crop the primary region straight inside VRAM into a <code>320×320 rgba8unorm</code> texture:
          </p>

          <pre class="story-code-block"><code>${escapeHtml(shaderSource)}</code></pre>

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
             CHAPTER 06 — Open the Cabinet
             =============================================================== -->
        <section class="story-chapter" id="story-ch6">
          <h2 class="story-h2">
            <span class="story-chapter-num">06</span>Open the Cabinet
          </h2>

          <div class="story-climax">
            <p>
              Every live figure in this essay ran on one unified 120 fps typed GPU graph — reusing the same WebGPU device and the same models you just loaded.
            </p>
            <div class="story-climax-actions">
              <button
                type="button"
                class="story-cta-primary"
                data-action="open-workbench"
              >
                Open the Kinoform Workbench →
              </button>
              <button
                type="button"
                class="story-cta-secondary"
                data-action="open-reference"
              >
                Open 12-Stage Browser Video Reference
              </button>
            </div>
          </div>

          <footer class="story-colophon">
            <p>
              Kinoform · Named after L. B. Lesem, P. M. Hirsch, and J. A. Jordan, Jr.,
              <em>“The Kinoform: A New Wavefront Reconstruction Device,”</em>
              IBM Journal of Research and Development, Vol. 13, No. 2, pp. 150–155 (March 1969).
            </p>
          </footer>
        </section>
      </article>
    `;
  }
}
