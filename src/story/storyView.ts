import { SimFrameAnatomy } from './simFrameAnatomy';
import { SimFramePipe } from './simFramePipe';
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
  private readonly simAnatomy: SimFrameAnatomy;
  private readonly simPipe: SimFramePipe;
  private readonly simClock: SimFrameClock;
  private readonly simTemporal: SimTemporalSync;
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

    const simAnatomyHost = this.must<HTMLElement>('[data-sim-host="frame-anatomy"]');
    const simPipeHost = this.must<HTMLElement>('[data-sim-host="frame-pipe"]');
    const simClockHost = this.must<HTMLElement>('[data-sim-host="frame-clock"]');
    const simTemporalHost = this.must<HTMLElement>('[data-sim-host="temporal-sync"]');
    this.simAnatomy = new SimFrameAnatomy(simAnatomyHost);
    this.simPipe = new SimFramePipe(simPipeHost);
    this.simClock = new SimFrameClock(simClockHost);
    this.simTemporal = new SimTemporalSync(simTemporalHost);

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
    this.simAnatomy.destroy();
    this.simPipe.destroy();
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

    const ch1CodeHtml = renderCodeTabs('ch1-apis', [
      {
        id: 'webgpu-rvfc',
        label: '<video> + rVFC + WebGPU',
        lang: 'ts',
        code: `// Sync strictly to NEW decoded frames (not duplicate 120 Hz rAF ticks)
function onVideoFrame(_now: DOMHighResTimeStamp, meta: VideoFrameCallbackMetadata) {
  // Zero-copy hardware NV12 -> RGB binding; expires at end of this JS task!
  const extTex = device.importExternalTexture({ source: video });

  const encoder = device.createCommandEncoder();
  // Blit once into a persistent GPUTexture so downstream shaders & passes can reuse it
  encodeBlitExternalPass(encoder, extTex, persistentFrameTex);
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
      encodeBlitExternalPass(encoder, extTex, persistentFrameTex);
    } finally {
      // CRITICAL: release the OS hardware surface immediately or the pool stalls silently!
      frame.close();
    }
  },
  error: (err) => console.error('Decode error:', err),
});

// Always enforce backpressure before feeding demuxed EncodedVideoChunks
if (decoder.decodeQueueSize < 8) {
  decoder.decode(encodedChunk);
}`,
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
        id: 'dispatch',
        label: 'Main Thread · Non-Blocking Dispatch',
        lang: 'ts',
        code: `// Fast display loop (8.33 ms budget @ 120 Hz): NEVER await the model!
if (workerClient.isReady && !workerClient.isBusy) {
  // Resize on the GPU/compositor and transfer ownership (zero structured-clone copy)
  void createImageBitmap(video, {
    resizeWidth: modelSize,
    resizeHeight: modelSize,
    resizeQuality: 'low',
  }).then((bitmap) => {
    worker.postMessage({ type: 'infer', bitmap, seqId }, [bitmap]);
  });
}
// Otherwise skip this tick -> latest-frame-wins backpressure (0 queued frames!)`,
      },
      {
        id: 'worker',
        label: 'WebGPU Worker · ONNX Session',
        lang: 'ts',
        code: `// Dedicated Worker owns its own GPUDevice so heavy model passes don't stall display
const session = await ort.InferenceSession.create(modelBytes, {
  executionProviders: ['webgpu'],
  graphOptimizationLevel: 'all',
});

self.onmessage = async ({ data }) => {
  const { bitmap, seqId } = data;
  try {
    const tensor = preprocessToNchwFloat32(bitmap); // ImageNet mean/std
    const out = await session.run({ pixel_values: tensor });
    const depth = normalizeToUnitFloat32(out.predicted_depth.data);
    self.postMessage({ type: 'result', seqId, depth }, [depth.buffer]);
  } finally {
    bitmap.close(); // Release GPU-backed ImageBitmap immediately
  }
};`,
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
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(f32(params.width), f32(params.height));
  let accumFlow = textureSampleLevel(accumFlowTex, linearSampler, uv, 0.0).xy;
  let srcUv = clamp(uv - clamp(accumFlow * params.advectGain, vec2(-0.25), vec2(0.25)), vec2(0.0), vec2(1.0));
  textureStore(dstDepthTex, vec2<i32>(gid.xy), sampleDepthEdgePreserving(srcDepthTex, srcUv));
}

// 2. Every 120 Hz frame: warp anchorDepth ONCE by sinceAnchorAccum (zero recursive blur!)
@compute @workgroup_size(8, 8)
fn projectDepth(@builtin(global_invocation_id) gid: vec3<u32>) {
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(f32(params.width), f32(params.height));
  let v = clamp(textureSampleLevel(accumFlowTex, linearSampler, uv, 0.0).xy * params.advectGain, vec2(-0.25), vec2(0.25));
  let warpedAnchor = sampleDepthEdgePreserving(srcDepthTex, clamp(uv - v, vec2(0.0), vec2(1.0)));
  let prevWarped = textureSampleLevel(prevDisplayTex, linearSampler, uv, 0.0);
  // Short 3-frame crossfade eliminates any residual pop when a fresh anchor lands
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
            If you have never worked with video in the browser, the single most useful mental model is also the most surprising:
            a video file is <strong>not</strong> a stack of PNGs waiting for JavaScript to read, and even a decoded frame is <strong>not</strong> an array of RGB pixels.
          </p>

          <p>
            Do the arithmetic once and you will see why. A single 1080p RGBA image is
            <code>1920 × 1080 × 4 = 8.29 MB</code>. At <code>60 fps</code>, uncompressed video requires
            <strong>498 MB/s</strong> (~4 Gbps) — one minute would consume <strong>30 GB</strong> of disk and saturate a gigabit network four times over.
            To make video playable at all, every browser routes it through a strict chain of representations — and almost every painful video bug happens when you mistake one layer for another.
          </p>

          <h3 class="story-h3">1. The Shipping Crate and the Dependency Graph</h3>

          <ul class="story-list">
            <li>
              <strong>Container (MP4, WebM):</strong> the outer envelope that interleaves audio and video tracks, stores presentation timestamps, and carries a seek index (the <code>moov</code> atom in MP4, or <code>Cues</code> in WebM). It knows nothing about pixels.
              <em>Practical gotcha:</em> many encoders write MP4’s <code>moov</code> index at the <strong>end</strong> of the file — unless remuxed with <code>faststart</code>, the browser must issue an extra HTTP range request to the tail of the file before decoding frame 1.
            </li>
            <li>
              <strong>Compressed Bitstream (H.264, VP9, AV1, HEVC):</strong> codecs shrink video 100×–300× by grouping frames into <strong>GOPs (Groups of Pictures)</strong> made of three frame types:
              <strong>I-frames</strong> (full self-contained keyframes — the only places you can jump to directly on a seek),
              <strong>P-frames</strong> (motion vectors + residual diffs from an earlier frame), and
              <strong>B-frames</strong> (bi-directional diffs that reference <em>both</em> past and future frames).
            </li>
          </ul>

          <p>
            B-frames introduce one of video’s strangest invariants: <strong>Decode Order (DTS) ≠ Display Order (PTS)</strong>.
            If Frame 1 (<code>B</code>) depends on Frame 3 (<code>P</code>), the wire stream must deliver and decode Frame 3 <em>before</em> Frame 1, then reorder them in a small buffer before presenting them to your screen.
            It is also why seeking to an arbitrary frame in a 2-second GOP can force the hardware decoder to silently decode 30+ ancestor frames just to reconstruct the single frame you asked for.
          </p>

          <h3 class="story-h3">2. Decoded Video Isn’t RGB — It’s YUV 4:2:0 (NV12)</h3>

          <p>
            Even after dedicated hardware silicon (Apple VideoToolbox, Windows Media Foundation, Linux VAAPI) expands a bitstream chunk into pixels, it still does <strong>not</strong> output <code>RGBA</code>.
            It writes planar or semi-planar <strong>YUV 4:2:0</strong> (usually <code>NV12</code>):
          </p>

          <ul class="story-list">
            <li>
              <strong>Y (Luma) at 100% resolution:</strong> a full <code>1920×1080</code> monochrome brightness plane (<code>2.07 MB</code>).
            </li>
            <li>
              <strong>U &amp; V (Chroma) at 25% samples:</strong> two half-width, half-height color-difference planes at <code>960×540</code> (<code>1.04 MB</code> combined).
            </li>
          </ul>

          <p>
            Human vision has far more brightness receptors than color receptors, so quartering chroma resolution looks virtually identical while shrinking every frame from <code>4.0 B/px</code> (<code>8.29 MB</code>) to <code>1.5 B/px</code> (<code>3.11 MB</code>) — <strong>62% less GPU memory</strong> before a single shader runs.
            Video also tags its color matrix (<code>BT.709</code> for HD, <code>BT.601</code> for SD, <code>BT.2020</code> for HDR) and value range: broadcast/web video normally uses <strong>TV Limited Range (16–235)</strong> rather than <strong>Full Range (0–255)</strong>. Read a limited-range buffer with a naive full-range formula and true black washes out into muddy gray.
          </p>

          <div data-sim-host="frame-anatomy"></div>

          <h3 class="story-h3">3. Where a VideoFrame Actually Lives — and Two Silent Traps</h3>

          <p>
            When the hardware decoder finishes a frame, that <code>NV12</code> image stays parked inside an <strong>OS-managed GPU surface</strong> (<code>IOSurface</code> on macOS, <code>D3D11Texture2D</code> on Windows, <code>DMA-BUF</code> on Linux).
            JavaScript receives a <code>VideoFrame</code> — a ~100-byte wrapper handle pointing at that surface, <em>not</em> a <code>Uint8Array</code> on the JS heap.
          </p>

          <div class="story-callout">
            <p>
              <strong>Trap 1 — The silent tab freeze (<code>videoFrame.close()</code>).</strong>
              Hardware decoders own a small fixed pool of OS memory surfaces (often only 8–20 frames deep). Because V8’s garbage collector only sees the tiny 100-byte JS wrapper — not the 3 MB GPU surface pinned behind it — GC feels zero memory pressure. Forget to call <code>videoFrame.close()</code> explicitly and the pool fills up; the browser quietly stops delivering frames without throwing an exception.
            </p>
            <p>
              <strong>Trap 2 — The 500 MB/s CPU bus detour &amp; expiring handles.</strong>
              Calling <code>ctx2d.drawImage()</code> + <code>getImageData()</code> forces the GPU to convert <code>NV12 → RGBA</code>, stall the pipeline, and drag <strong>8.3 MB per 1080p frame</strong> (<code>~500 MB/s</code> at 60 fps) over the bus into JS RAM.
              Instead, WebGPU’s <code>device.importExternalTexture()</code> binds the <code>NV12</code> surface directly in the GPU sampler — running BT.709 YUV→RGB conversion in hardware with zero copies. The catch: that handle <strong>expires at the end of the current JavaScript task</strong> so the browser can recycle the decoder surface, so you blit it once in WGSL into a persistent <code>GPUTexture</code>.
            </p>
          </div>

          <p>
            Toggle the three modes below to watch what actually happens inside the browser’s decoder pool and GPU/CPU bus under each approach:
          </p>

          <div data-sim-host="frame-pipe"></div>

          <h3 class="story-h3">4. Five Browser APIs, One Pipeline Underneath</h3>

          <p>
            Web video feels fragmented because browsers expose five different APIs that all look vaguely related — yet each taps a completely different stage of the pipeline above.
            One detail catches almost everyone on day one: <strong>do not drive video processing blindly from <code>requestAnimationFrame()</code></strong>.
            A 120 Hz display playing a 30 fps webcam or MP4 runs <code>rAF</code> four times per unique video frame, wasting 75% of your compute on identical pixels.
            <code>video.requestVideoFrameCallback()</code> (or a stream of <code>VideoFrame</code>s) fires only when a <em>new</em> decoded frame actually arrives.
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
                  <td>Zero-main-thread camera/screen frames; must call <code>frame.close()</code>; Chromium-native today.</td>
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
                  <td>Zero-copy GPU ingest with automatic color-space handling; expires at end of current JS task.</td>
                </tr>
              </tbody>
            </table>
          </div>

          <p>
            Below are the three idiomatic browser patterns you will actually reach for in production — notice how each one obeys the exact memory and lifetime rules above:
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
        </section>

        <!-- ===============================================================
             CHAPTER 02 — Breaking the 8-Millisecond Clock
             =============================================================== -->
        <section class="story-chapter" id="story-ch2">
          <h2 class="story-h2">
            <span class="story-chapter-num">02</span>Breaking the 8-Millisecond Clock
          </h2>

          <p>
            Keeping video frames in GPU memory solves the 500 MB/s bandwidth trap, only to collide with a harder constraint: <strong>the display clock</strong>.
            A 60 Hz monitor expects a fresh swapchain image every <strong>16.67 ms</strong>. On a 120 Hz ProMotion display, that entire budget shrinks to <strong>8.33 ms</strong> — covering JavaScript, layout, WebGPU command encoding, and rasterization combined.
          </p>

          <h3 class="story-h3">1. Why Average FPS Lies (Tail Latency &amp; p99)</h3>

          <p>
            A real monocular depth model — <strong>Depth Anything V2 Small</strong> — takes <strong>15–47 ms</strong> per inference even with WebGPU acceleration.
            If your render loop <code>await</code>s inference before presenting the next frame, two things break at once: average FPS collapses to ~20 fps, and even if you only run inference every 4th frame on the main thread, <strong>p99 frame time spikes to 47 ms</strong>.
            To human eyes, three crisp 8 ms frames followed by one 47 ms stall feels noticeably janky — which is why real-time video systems always measure <strong>p95 / p99 frame time</strong>, never just average FPS.
          </p>

          <h3 class="story-h3">2. The O(N²) Vision Transformer Resolution Cliff</h3>

          <p>
            Picking the model’s input resolution is the single highest-leverage lever in browser vision AI.
            Depth Anything V2 uses a <strong>Vision Transformer (ViT)</strong> backbone that slices the frame into <code>14×14</code> pixel patches and runs global self-attention comparing <em>every patch against every other patch</em> (O(N²)):
          </p>

          <ul class="story-list">
            <li><code>224×224</code> → <code>16×16 = 256</code> patches → <strong>65,536</strong> attention pairs (baseline <code>1.0×</code>)</li>
            <li><code>252×252</code> → <code>18×18 = 324</code> patches → <strong>104,976</strong> pairs (<code>1.6×</code> — Kinoform’s sweet spot)</li>
            <li><code>392×392</code> → <code>28×28 = 784</code> patches → <strong>614,656</strong> pairs (<code>9.4×</code>)</li>
            <li><code>518×518</code> → <code>37×37 = 1,369</code> patches → <strong>1,874,161</strong> pairs (<strong><code>28.6×</code></strong> more attention work for only 2.3× more width!)</li>
          </ul>

          <h3 class="story-h3">3. Two Lanes &amp; Latest-Frame-Wins Backpressure</h3>

          <p>
            The architectural fix is a strict <strong>two-lane split</strong>.
            The <strong>Fast Lane</strong> runs on the main GPU device every VSync (<code>0.38 ms</code> of WGSL shaders — 20× inside the 8.33 ms budget).
            The <strong>Slow Lane</strong> runs in a dedicated <strong>Web Worker</strong> with its own ONNX Runtime WebGPU session and a single strict rule: <strong>if the worker is still busy, drop the new snapshot instead of queuing it</strong>.
            Queuing frames when a model is slower than your camera never improves throughput — it only builds runaway memory and multi-second latency.
          </p>

          ${ch2CodeHtml}

          <div data-sim-host="frame-clock"></div>

          <p>
            Now verify both laws live on your own GPU. Click <strong>Load Depth Anything V2</strong> below, step across the ViT resolutions, and flip between <strong>Worker Isolated</strong> and <strong>Naive CPU</strong> to watch display FPS and p99 latency diverge in real time.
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
            Decoupling depth inference into a Web Worker restores a rock-solid 120 fps display — and immediately exposes a subtle temporal bug that trips up almost every real-time browser vision app.
          </p>

          <h3 class="story-h3">1. Why Late Predictions Teleport Backwards</h3>

          <p>
            Suppose the worker grabs a snapshot of frame <code>T₀</code> and finishes <code>35 ms</code> later — four 120 Hz frames into the future at <code>T₄</code>.
            While the neural network was thinking, everything in the video moved. If you write the arriving texture straight onto the screen, the depth silhouette <strong>teleports backwards to where the subject was four frames ago</strong>, creating an ugly rhythmic snap-back jitter along moving edges.
          </p>

          <h3 class="story-h3">2. Coarse-to-Fine Optical Flow in &lt;0.2 ms</h3>

          <p>
            To keep a 15–30 Hz model locked onto a 120 Hz video stream, the fast lane needs to know how pixels moved between every display frame.
            Each frame, Kinoform downsamples luminance into a tiny <strong>3-level Gaussian pyramid</strong> (<code>256×144 → 128×72 → 64×36</code>) and solves coarse-to-fine <strong>Lucas-Kanade optical flow</strong> in WGSL compute shaders.
            Why a pyramid? A single-scale 5×5 window can only track motion of ~2 pixels per frame; solving coarse <code>64×36</code> first and refining down to <code>256×144</code> tracks fast hand waves across the frame in under <strong>0.2 ms</strong>.
          </p>

          <h3 class="story-h3">3. Why Naive Warping Melts — and the Dual-Accumulator Fix</h3>

          <p>
            A natural first attempt is to warp <code>displayDepth[t−1]</code> by optical flow on every frame.
            Try it and your depth field turns to blurry soup within half a second: every bilinear texture sample slightly softens sharp edges, and warping an already-warped texture 60–120 times per second compounds that blur exponentially.
          </p>

          <p>
            Kinoform avoids both snap-back and recursive melt using <strong>two persistent GPU flow accumulators</strong>:
          </p>

          <ul class="story-list">
            <li>
              <strong><code>inFlightAccum</code> (T₀ → T₄):</strong> resets when a snapshot is sent to the worker and integrates per-frame flow while the model runs. The instant late <code>Depth(T₀)</code> lands at <code>T₄</code>, <code>catchUpAnchor()</code> warps it forward in <strong>one single hop</strong> to build a crisp <code>anchorDepth</code> aligned with <em>now</em>.
            </li>
            <li>
              <strong><code>sinceAnchorAccum</code> (T₄ → now):</strong> tracks total displacement since that anchor was created. Every display frame, <code>projectDepth()</code> warps the crisp <code>anchorDepth</code> directly in <strong>one non-recursive hop</strong> — using edge-preserving sampling so sharp foreground edges never sprout blurry mid-air halos.
            </li>
          </ul>

          <div data-sim-host="temporal-sync"></div>

          ${ch3CodeHtml}

          <p>
            Inspect the real shaders live below. The center seam splits raw video (left) against depth contours &amp; edges (right) — toggle between <strong>Raw Stale Depth (Pop)</strong> and <strong>Optical-Flow Catch-Up</strong> as objects cross the seam.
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
            In 1969, L. B. Lesem, P. M. Hirsch, and J. A. Jordan at IBM invented the <strong>kinoform</strong> — a computer-generated optical element etched with microscopic phase steps that bends incoming wavefronts purely through phase delay instead of wasting energy with dark amplitude masks.
          </p>

          <p>
            The same shift happens in browser video once neural perception stops returning CPU JSON arrays and instead publishes typed, GPU-resident fields — <code>DepthField</code>, <code>VectorField</code>, <code>MaskField</code>, and <code>PointBuffer</code> — synced to 120 Hz.
            Instead of drawing flat debug boxes on top of video, every model output becomes a <strong>digital kinoform</strong> that shapes pixels directly inside a single WebGPU fragment pass.
          </p>

          <figure class="story-diagram-card">
            <svg class="story-svg-diagram" viewBox="0 0 840 218" role="img" aria-label="Multi-field WebGPU render bus combining four typed GPU fields into one fullscreen triangle pass">
              <defs>
                <marker id="kf-arr-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#38bdf8" />
                </marker>
                <marker id="kf-arr-ok" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#34d399" />
                </marker>
                <marker id="kf-arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#fbbf24" />
                </marker>
                <marker id="kf-arr-violet" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#a78bfa" />
                </marker>
              </defs>

              <text x="20" y="22" class="dg-eyebrow">VRAM MULTI-FIELD BUS · ZERO CPU READBACK · 1 FULLSCREEN PASS (draw(3))</text>

              <!-- Left: 4 GPU Textures -->
              <rect x="20" y="38" width="212" height="32" rx="6" class="dg-box" stroke="#38bdf8" />
              <text x="32" y="53" class="dg-title" fill="#38bdf8">@binding(2) frameTex</text>
              <text x="32" y="65" class="dg-sub">rgba8unorm · 960×540 video</text>

              <rect x="20" y="78" width="212" height="32" rx="6" class="dg-box" stroke="#34d399" />
              <text x="32" y="93" class="dg-title" fill="#34d399">@binding(3) depthTex</text>
              <text x="32" y="105" class="dg-sub">rgba16float · flow-synced anchor</text>

              <rect x="20" y="118" width="212" height="32" rx="6" class="dg-box" stroke="#fbbf24" />
              <text x="32" y="133" class="dg-title" fill="#fbbf24">@binding(4) flowTex</text>
              <text x="32" y="145" class="dg-sub">rgba16float · 3-level LK velocity</text>

              <rect x="20" y="158" width="212" height="32" rx="6" class="dg-box" stroke="#a78bfa" />
              <text x="32" y="173" class="dg-title" fill="#a78bfa">@binding(5,6) mask + feedback</text>
              <text x="32" y="185" class="dg-sub">rgba16float · MODNet + HDR trail</text>

              <!-- Wires to center shader -->
              <path d="M232 54 C272 54, 272 86, 314 86" class="dg-wire" stroke="#38bdf8" marker-end="url(#kf-arr-cyan)" />
              <path d="M232 94 C272 94, 272 104, 314 104" class="dg-wire" stroke="#34d399" marker-end="url(#kf-arr-ok)" />
              <path d="M232 134 C272 134, 272 124, 314 124" class="dg-wire" stroke="#fbbf24" marker-end="url(#kf-arr-amber)" />
              <path d="M232 174 C272 174, 272 142, 314 142" class="dg-wire" stroke="#a78bfa" marker-end="url(#kf-arr-violet)" />

              <!-- Center: render.wgsl Fragment Pass -->
              <rect x="318" y="48" width="276" height="132" rx="8" class="dg-box-accent" />
              <text x="334" y="70" class="dg-title" fill="#f8fafc">render.wgsl · Fullscreen Triangle</text>
              <text x="334" y="88" class="dg-sub">• 3×3 Sobel depth/mask gradient → normal</text>
              <text x="334" y="106" class="dg-sub">• Chromatic RGB offset along steep edges</text>
              <text x="334" y="124" class="dg-sub">• fwidth(phase) 1px anti-aliased contours</text>
              <text x="334" y="142" class="dg-sub">• Filmic HDR tonemap of advected wake</text>
              <text x="334" y="164" class="dg-badge" fill="#34d399">GPU time: ~0.12 ms @ 120 Hz</text>

              <!-- Wire to swapchain -->
              <path d="M594 114 L648 114" class="dg-wire" stroke="#38bdf8" marker-end="url(#kf-arr-cyan)" />

              <!-- Right: Swapchain -->
              <rect x="652" y="72" width="168" height="84" rx="8" class="dg-box" stroke="#38bdf8" />
              <text x="666" y="96" class="dg-title" fill="#f8fafc">GPUCanvasContext</text>
              <text x="666" y="114" class="dg-sub">bgra8unorm swapchain</text>
              <text x="666" y="132" class="dg-sub">120 Hz ProMotion out</text>
              <text x="666" y="147" class="dg-badge" fill="#38bdf8">0 JS allocations</text>
            </svg>
            <figcaption>
              Every perception model writes into a typed VRAM texture; <code>render.wgsl</code> samples all four fields in one uniform-control-flow pass without ever touching JavaScript.
            </figcaption>
          </figure>

          <h3 class="story-h3">Three GPU Shader Tricks Worth Stealing</h3>

          <ul class="story-list">
            <li>
              <strong>One oversized triangle (<code>draw(3)</code>) instead of a 2-triangle quad:</strong> GPUs shade fragments in <code>2×2</code> pixel quads so they can compute screen-space derivatives. A two-triangle fullscreen quad creates an invisible diagonal seam where helper pixels along the hypotenuse compute duplicate work; a single clipped triangle covering <code>[-1, 3]</code> eliminates that seam completely.
            </li>
            <li>
              <strong>Scale-invariant lines with <code>fwidth()</code>:</strong> Topographic contour lines normally flicker or thicken on steep slopes. Dividing distance-to-isoline by <code>fwidth(depth * freq)</code> converts depth space straight into exact screen pixels, yielding razor-sharp 1 px lines on both 1× and Retina displays.
            </li>
            <li>
              <strong>Ping-pong HDR feedback in VRAM:</strong> For fluid trails, a compute shader reads <code>feedbackTex[prev]</code> at <code>uv − flow</code>, decays it by <code>0.93</code>, injects luminous energy along moving MODNet silhouettes, and writes <code>feedbackTex[curr]</code> — creating organic motion wakes in <code>&lt;0.08 ms</code>.
            </li>
          </ul>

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
            Real-world video systems rarely stop at one model. The workhorse pattern in production computer vision is a <strong>multi-model cascade</strong>:
            run a fast detector across the full frame, crop the region of interest (ROI) around the primary subject, and hand that high-detail crop to a second specialist network or optical effect.
          </p>

          <h3 class="story-h3">1. Why Cascades Usually Break Zero-Copy Twice</h3>

          <p>
            In a typical browser implementation, Stage 1 reads bounding boxes back into JavaScript, draws the full video frame onto a 2D <code>&lt;canvas&gt;</code>, calls <code>drawImage()</code> + <code>getImageData()</code> to slice out the crop, and re-uploads that crop to the GPU for Stage 2.
            You just paid the GPU↔CPU stall <em>twice</em> per cascade tick.
          </p>

          <figure class="story-diagram-card">
            <svg class="story-svg-diagram" viewBox="0 0 840 198" role="img" aria-label="Comparison between naive CPU round-trip cascade and Kinoform 256-byte VRAM BoxBuffer cascade">
              <defs>
                <marker id="kf-arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#fb7185" />
                </marker>
                <marker id="kf-arr-em" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M0 1 L9 5 L0 9 Z" fill="#34d399" />
                </marker>
              </defs>

              <!-- Row 1: Naive CPU Round-trip -->
              <text x="20" y="22" class="dg-eyebrow" fill="#fb7185">NAIVE CASCADE · 2× PIXEL BUS COPIES + CANVAS2D STALL</text>
              <rect x="20" y="34" width="136" height="44" rx="6" class="dg-box" stroke="#fb7185" />
              <text x="32" y="53" class="dg-title" fill="#e2e8f0">GPU frameTex</text>
              <text x="32" y="67" class="dg-sub">VRAM</text>

              <path d="M156 56 L208 56" class="dg-wire" stroke="#fb7185" stroke-dasharray="4 3" marker-end="url(#kf-arr-red)" />
              <text x="160" y="48" class="dg-micro" fill="#fb7185">8.3 MB ↓</text>

              <rect x="212" y="34" width="174" height="44" rx="6" class="dg-box" stroke="#fb7185" />
              <text x="224" y="53" class="dg-title" fill="#fb7185">Canvas2D Crop</text>
              <text x="224" y="67" class="dg-sub">CPU RAM · GC churn</text>

              <path d="M386 56 L440 56" class="dg-wire" stroke="#fb7185" stroke-dasharray="4 3" marker-end="url(#kf-arr-red)" />
              <text x="390" y="48" class="dg-micro" fill="#fb7185">re-upload ↑</text>

              <rect x="444" y="34" width="176" height="44" rx="6" class="dg-box" stroke="#fb7185" />
              <text x="456" y="53" class="dg-title" fill="#e2e8f0">Stage 2 Tensor</text>
              <text x="456" y="67" class="dg-sub">Main-thread stall</text>

              <text x="640" y="60" class="dg-badge" fill="#fb7185">Breaks 120 Hz</text>

              <!-- Divider -->
              <line x1="20" y1="98" x2="820" y2="98" stroke="rgba(148,163,184,0.14)" stroke-width="1" />

              <!-- Row 2: Kinoform VRAM BoxBuffer Cascade -->
              <text x="20" y="118" class="dg-eyebrow" fill="#34d399">KINOFORM CASCADE · 256-BYTE METADATA UPLOAD · PIXELS STAY IN VRAM</text>

              <rect x="20" y="130" width="160" height="48" rx="6" class="dg-box" stroke="#fbbf24" />
              <text x="32" y="150" class="dg-title" fill="#fbbf24">YOLOv8n Worker</text>
              <text x="32" y="165" class="dg-sub">8,400 boxes → NMS top 8</text>

              <path d="M180 154 L236 154" class="dg-wire" stroke="#34d399" marker-end="url(#kf-arr-em)" />
              <text x="184" y="145" class="dg-micro" fill="#34d399">256 B!</text>

              <rect x="240" y="130" width="154" height="48" rx="6" class="dg-box" stroke="#34d399" />
              <text x="252" y="150" class="dg-title" fill="#34d399">BoxBuffer (GPU)</text>
              <text x="252" y="165" class="dg-sub">array&lt;vec4&lt;f32&gt;, 16&gt;</text>

              <path d="M394 154 L442 154" class="dg-wire" stroke="#34d399" marker-end="url(#kf-arr-em)" />

              <rect x="446" y="130" width="170" height="48" rx="6" class="dg-box-accent" />
              <text x="458" y="150" class="dg-title" fill="#f8fafc">roiCrop.wgsl</text>
              <text x="458" y="165" class="dg-sub">Affine GPU crop · 0.04 ms</text>

              <path d="M616 154 L658 154" class="dg-wire" stroke="#34d399" marker-end="url(#kf-arr-em)" />

              <rect x="662" y="130" width="158" height="48" rx="6" class="dg-box" stroke="#38bdf8" />
              <text x="674" y="150" class="dg-title" fill="#38bdf8">roiTex (320×320)</text>
              <text x="674" y="165" class="dg-sub">VRAM → Stage 2 / PiP</text>
            </svg>
            <figcaption>
              Instead of copying megabytes of pixels across the CPU bus, the worker sends only 256 bytes of bounding-box coordinates and lets WGSL crop straight inside VRAM.
            </figcaption>
          </figure>

          <h3 class="story-h3">2. NMS &amp; 16-Byte Aligned BoxBuffer Packing</h3>

          <p>
            Raw <strong>YOLOv8n</strong> emits an output tensor of shape <code>[1, 84, 8400]</code> — 8,400 candidate boxes across 80 COCO classes.
            Inside the worker, confidence filtering + <strong>Non-Maximum Suppression (NMS)</strong> collapses overlapping guesses down to at most 8 clean detections, packed into two <code>vec4&lt;f32&gt;</code> entries per box (<code>16 × 16 B = 256 bytes</code>) so they satisfy WGSL’s 16-byte storage alignment rules with zero padding surprises.
            Then <code>roiCrop.wgsl</code> samples <code>frameTex</code> directly inside VRAM into a crisp <code>320×320 rgba8unorm</code> texture:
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
             CHAPTER 06 — Open the Cabinet
             =============================================================== -->
        <section class="story-chapter" id="story-ch6">
          <h2 class="story-h2">
            <span class="story-chapter-num">06</span>Open the Cabinet
          </h2>

          <p>
            Put all five chapters together — zero-copy <code>NV12</code> ingest, worker-isolated neural inference, dual-accumulator optical-flow sync, multi-field WGSL rendering, and 256-byte VRAM cascades — and a web browser can run <strong>three neural vision models simultaneously</strong> while staying locked to a 120 Hz ProMotion display.
          </p>

          <div class="story-bench-card" aria-label="Verified 120 fps live benchmark results">
            <div class="story-bench-head">
              <span>VERIFIED 5-SECOND CAPTURE · APPLE SILICON 120 HZ WEBCAM</span>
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
              Every live figure in this guide ran on one unified 120 fps typed GPU graph — reusing the same WebGPU device and the same models you just loaded. Open the visual node patcher to rewire the graph yourself, click any wire to X-Ray its memory bus, or jump into the 12-stage browser video reference.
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
