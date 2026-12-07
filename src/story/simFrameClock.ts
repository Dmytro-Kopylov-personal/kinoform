export type ClockArchMode = 'single-queue' | 'dual-lane';

type ModelPresetKey = '224' | '392' | '518';

interface ModelPreset {
  readonly key: ModelPresetKey;
  readonly resolution: number;
  readonly inferenceMs: number;
  readonly patches: number;
  readonly attentionMultiplier: string;
  readonly attentionRatio: number;
  readonly buttonLabel: string;
  readonly tone: 'ok' | 'amber' | 'warn';
}

const MODEL_PRESETS: ReadonlyArray<ModelPreset> = [
  {
    key: '224',
    resolution: 224,
    inferenceMs: 12,
    patches: 256,
    attentionMultiplier: '1×',
    attentionRatio: 1 / 28.6,
    buttonLabel: '224px (12ms · 256 patches)',
    tone: 'ok',
  },
  {
    key: '392',
    resolution: 392,
    inferenceMs: 47,
    patches: 784,
    attentionMultiplier: '9.4×',
    attentionRatio: 9.4 / 28.6,
    buttonLabel: '392px (47ms · 784 patches)',
    tone: 'amber',
  },
  {
    key: '518',
    resolution: 518,
    inferenceMs: 82,
    patches: 1369,
    attentionMultiplier: '28.6×',
    attentionRatio: 1,
    buttonLabel: '518px (82ms · 1,369 patches)',
    tone: 'warn',
  },
];

const PALETTE = {
  bg: '#07080c',
  card: '#0f172a',
  cardDeep: '#090e1a',
  border: '#1e293b',
  text: '#e2e8f0',
  muted: '#8b9bb4',
  cyan: '#38bdf8',
  emerald: '#34d399',
  amber: '#fbbf24',
  crimson: '#fb7185',
} as const;

const FONT_UI = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
const FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace";

const STYLE_ELEMENT_ID = 'kinoform-sim-card-styles';

function ensureSimStyles(): void {
  if (typeof document === 'undefined') return;
  if (document.getElementById(STYLE_ELEMENT_ID)) return;
  const style = document.createElement('style');
  style.id = STYLE_ELEMENT_ID;
  style.textContent = `
:where(.sim-card) {
  background: #07080c;
  border: 1px solid #1e293b;
  border-radius: 10px;
  overflow: hidden;
  display: flex;
  flex-direction: column;
  box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
  color: #e2e8f0;
  font-family: ${FONT_UI};
}
:where(.sim-controls) {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 10px 12px;
  background: #0b101d;
  border-bottom: 1px solid #1e293b;
}
:where(.sim-btn-group) {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}
:where(.sim-btn) {
  appearance: none;
  border: 1px solid #1e293b;
  background: #0f172a;
  color: #8b9bb4;
  font-family: ${FONT_MONO};
  font-size: 11px;
  line-height: 1;
  padding: 6px 10px;
  border-radius: 6px;
  cursor: pointer;
  transition: background 140ms ease, color 140ms ease, border-color 140ms ease, box-shadow 140ms ease;
}
:where(.sim-btn:hover) {
  color: #e2e8f0;
  border-color: rgba(148, 163, 184, 0.4);
  background: #162033;
}
:where(.sim-btn.active) {
  color: #f8fafc;
  background: rgba(56, 189, 248, 0.14);
  border-color: rgba(56, 189, 248, 0.65);
  box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.18) inset;
}
:where(.sim-btn.active[data-tone="warn"]) {
  background: rgba(251, 113, 133, 0.14);
  border-color: rgba(251, 113, 133, 0.7);
  box-shadow: 0 0 0 1px rgba(251, 113, 133, 0.18) inset;
}
:where(.sim-btn.active[data-tone="amber"]) {
  background: rgba(251, 191, 36, 0.14);
  border-color: rgba(251, 191, 36, 0.7);
  box-shadow: 0 0 0 1px rgba(251, 191, 36, 0.18) inset;
}
:where(.sim-btn.active[data-tone="ok"]) {
  background: rgba(52, 211, 153, 0.14);
  border-color: rgba(52, 211, 153, 0.65);
  box-shadow: 0 0 0 1px rgba(52, 211, 153, 0.18) inset;
}
:where(.sim-canvas-wrap) {
  position: relative;
  width: 100%;
  background: #07080c;
  line-height: 0;
}
:where(.sim-canvas) {
  display: block;
  width: 100%;
}
:where(.sim-caption) {
  margin: 0;
  padding: 9px 14px;
  background: #090d16;
  border-top: 1px solid #1e293b;
  font-family: ${FONT_MONO};
  font-size: 11px;
  line-height: 1.45;
  color: #8b9bb4;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
:where(.sim-caption strong) {
  color: #e2e8f0;
  font-weight: 600;
}
`;
  document.head.appendChild(style);
}

function roundedRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const radius = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.lineTo(x + w - radius, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
  ctx.lineTo(x + w, y + h - radius);
  ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
  ctx.lineTo(x + radius, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
  ctx.lineTo(x, y + radius);
  ctx.quadraticCurveTo(x, y, x + radius, y);
  ctx.closePath();
}

interface VSyncTick {
  timeMs: number;
  dropped: boolean;
  receivedHandoff: boolean;
}

interface InferenceBlock {
  startMs: number;
  endMs: number;
  durationMs: number;
  lane: 'main' | 'worker';
  label: string;
  handoffScheduled: boolean;
}

interface HandoffArrow {
  fromMs: number;
  toMs: number;
}

interface ClockLayout {
  w: number;
  h: number;
  timelineLeft: number;
  timelineRight: number;
  playheadX: number;
  pxPerMs: number;
  track1Y: number;
  track1H: number;
  track2Y: number;
  track2H: number;
  hudX: number;
  hudY: number;
  hudW: number;
  hudH: number;
}

const VSYNC_MS = 1000 / 120; // 8.3333 ms (120 Hz display vsync clock)
const FAST_SHADER_MS = 0.4;
const SIM_MS_PER_REAL_SEC = 54; // Smooth slow-motion timeline so every 8.3ms beat is legible
const CANVAS_CSS_HEIGHT = 214;

export class SimFrameClock {
  private readonly container: HTMLElement;
  private readonly root: HTMLDivElement;
  private readonly canvasWrap: HTMLDivElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly captionEl: HTMLParagraphElement;

  private readonly modeButtons = new Map<ClockArchMode, HTMLButtonElement>();
  private readonly modelButtons = new Map<ModelPresetKey, HTMLButtonElement>();
  private readonly buttonHandlers = new Map<HTMLButtonElement, () => void>();

  private readonly resizeObserver: ResizeObserver | null;
  private readonly intersectionObserver: IntersectionObserver | null;
  private readonly onVisibilityChange: () => void;

  // Starts on Single Queue + 392px so the user feels the frame drop first
  private mode: ClockArchMode = 'single-queue';
  private model: ModelPreset = MODEL_PRESETS[1];

  private cssWidth = 820;
  private readonly cssHeight = CANVAS_CSS_HEIGHT;
  private dpr = 1;

  private rafId: number | null = null;
  private lastTimestamp = 0;
  private isVisible = true;
  private destroyed = false;

  // Simulation timeline state (all timestamps in sim milliseconds)
  private simTimeMs = 0;
  private nextVsyncIndex = 0;
  private mainThreadBusyUntilMs = 0;
  private singleQueueCycleCount = 0;
  private workerBusyUntilMs = 0;
  private pendingHandoffFromMs: number | null = null;

  private vsyncTicks: VSyncTick[] = [];
  private blocks: InferenceBlock[] = [];
  private handoffs: HandoffArrow[] = [];

  private missedVsyncCount = 0;
  private displayedFps = 18;
  private dropFlash = 0;

  constructor(container: HTMLElement) {
    ensureSimStyles();
    this.container = container;

    this.root = document.createElement('div');
    this.root.className = 'sim-card sim-frame-clock';

    // Top control strip: Mode toggle + Model size selector
    const controls = document.createElement('div');
    controls.className = 'sim-controls';

    const modeGroup = document.createElement('div');
    modeGroup.className = 'sim-btn-group';
    modeGroup.setAttribute('role', 'tablist');
    modeGroup.setAttribute('aria-label', 'Frame clock threading architecture');

    const modeDefs: ReadonlyArray<{
      mode: ClockArchMode;
      label: string;
      tone: 'warn' | 'ok';
    }> = [
      { mode: 'single-queue', label: 'Single Queue (Main Thread)', tone: 'warn' },
      { mode: 'dual-lane', label: 'Dual Lane (Isolated Worker)', tone: 'ok' },
    ];

    for (const def of modeDefs) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sim-btn';
      btn.textContent = def.label;
      btn.dataset.mode = def.mode;
      btn.dataset.tone = def.tone;
      btn.setAttribute('role', 'tab');
      const handler = (): void => {
        this.setMode(def.mode);
      };
      btn.addEventListener('click', handler);
      this.modeButtons.set(def.mode, btn);
      this.buttonHandlers.set(btn, handler);
      modeGroup.appendChild(btn);
    }

    const modelGroup = document.createElement('div');
    modelGroup.className = 'sim-btn-group';
    modelGroup.setAttribute('role', 'group');
    modelGroup.setAttribute('aria-label', 'Vision model input size');

    for (const preset of MODEL_PRESETS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sim-btn';
      btn.textContent = preset.buttonLabel;
      btn.dataset.model = preset.key;
      btn.dataset.tone = preset.tone;
      const handler = (): void => {
        this.setModelPreset(preset.key);
      };
      btn.addEventListener('click', handler);
      this.modelButtons.set(preset.key, btn);
      this.buttonHandlers.set(btn, handler);
      modelGroup.appendChild(btn);
    }

    controls.appendChild(modeGroup);
    controls.appendChild(modelGroup);
    this.root.appendChild(controls);

    // Canvas
    this.canvasWrap = document.createElement('div');
    this.canvasWrap.className = 'sim-canvas-wrap';

    this.canvas = document.createElement('canvas');
    this.canvas.className = 'sim-canvas';
    this.canvas.setAttribute(
      'aria-label',
      'Interactive 120 Hz display vsync and neural inference frame-clock timeline',
    );
    this.canvasWrap.appendChild(this.canvas);
    this.root.appendChild(this.canvasWrap);

    const ctx = this.canvas.getContext('2d');
    if (!ctx) {
      throw new Error('SimFrameClock: failed to initialize 2D canvas context.');
    }
    this.ctx = ctx;

    // Bottom 1-line dynamic caption
    this.captionEl = document.createElement('p');
    this.captionEl.className = 'sim-caption';
    this.root.appendChild(this.captionEl);

    this.container.appendChild(this.root);

    this.syncButtonStates();
    this.updateCaption();
    this.measureAndResize();
    this.prewarmTimeline(220);

    // Responsive sizing
    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => {
        this.measureAndResize();
        this.render();
      });
      this.resizeObserver.observe(this.canvasWrap);
    } else {
      this.resizeObserver = null;
    }

    // Auto-pause offscreen
    if (typeof IntersectionObserver !== 'undefined') {
      this.intersectionObserver = new IntersectionObserver(
        (entries) => {
          const entry = entries[0];
          if (!entry) return;
          this.setVisibility(entry.isIntersecting);
        },
        { threshold: 0.04 },
      );
      this.intersectionObserver.observe(this.root);
    } else {
      this.intersectionObserver = null;
    }

    this.onVisibilityChange = (): void => {
      if (document.hidden) {
        this.stopLoop();
      } else if (this.isVisible && !this.destroyed) {
        this.startLoop();
      }
    };
    document.addEventListener('visibilitychange', this.onVisibilityChange);

    this.render();
    this.startLoop();
  }

  public setMode(mode: ClockArchMode): void {
    if (this.destroyed || this.mode === mode) return;
    this.mode = mode;
    this.missedVsyncCount = 0;

    if (mode === 'dual-lane') {
      // Immediately free the main thread so clean 120 Hz cyan ticks stream in live!
      this.mainThreadBusyUntilMs = this.simTimeMs;
      this.workerBusyUntilMs = this.simTimeMs;
      this.pendingHandoffFromMs = null;
      this.spawnWorkerBlock(this.simTimeMs + 1.5);
    } else {
      // Switching back to single-queue immediately demonstrates main-thread contention
      this.pendingHandoffFromMs = null;
      this.mainThreadBusyUntilMs = this.simTimeMs;
      this.singleQueueCycleCount = 0;
    }

    this.syncButtonStates();
    this.updateCaption();
    this.render();
  }

  public destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.stopLoop();

    if (this.resizeObserver) {
      this.resizeObserver.disconnect();
    }
    if (this.intersectionObserver) {
      this.intersectionObserver.disconnect();
    }
    document.removeEventListener('visibilitychange', this.onVisibilityChange);

    for (const [btn, handler] of this.buttonHandlers) {
      btn.removeEventListener('click', handler);
    }
    this.buttonHandlers.clear();
    this.modeButtons.clear();
    this.modelButtons.clear();

    this.root.remove();
  }

  private setModelPreset(key: ModelPresetKey): void {
    if (this.destroyed || this.model.key === key) return;
    const found = MODEL_PRESETS.find((p) => p.key === key);
    if (!found) return;
    this.model = found;
    this.missedVsyncCount = 0;

    // Reset active schedule boundaries cleanly at now so the new block width is felt immediately
    this.mainThreadBusyUntilMs = Math.min(this.mainThreadBusyUntilMs, this.simTimeMs + 4);
    this.workerBusyUntilMs = Math.min(this.workerBusyUntilMs, this.simTimeMs + 4);
    this.singleQueueCycleCount = 0;

    this.syncButtonStates();
    this.updateCaption();
    this.render();
  }

  private setVisibility(visible: boolean): void {
    this.isVisible = visible;
    if (visible && !document.hidden && !this.destroyed) {
      this.startLoop();
    } else {
      this.stopLoop();
    }
  }

  private startLoop(): void {
    if (this.rafId !== null || this.destroyed) return;
    this.lastTimestamp = 0;
    this.rafId = window.requestAnimationFrame(this.tick);
  }

  private stopLoop(): void {
    if (this.rafId !== null) {
      window.cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  private readonly tick = (timestamp: number): void => {
    if (this.destroyed) return;
    this.rafId = null;

    if (this.lastTimestamp === 0) {
      this.lastTimestamp = timestamp;
    }
    const dt = Math.min((timestamp - this.lastTimestamp) / 1000, 0.05);
    this.lastTimestamp = timestamp;

    this.advanceSim(dt * SIM_MS_PER_REAL_SEC, dt);
    this.render();

    if (this.isVisible && !document.hidden && !this.destroyed) {
      this.rafId = window.requestAnimationFrame(this.tick);
    }
  };

  private measureAndResize(): void {
    const rect = this.canvasWrap.getBoundingClientRect();
    const measuredW = rect.width > 60 ? rect.width : 820;
    this.cssWidth = Math.round(measuredW);
    this.dpr = Math.max(1, Math.min(window.devicePixelRatio || 1, 2.5));

    const pixelW = Math.round(this.cssWidth * this.dpr);
    const pixelH = Math.round(this.cssHeight * this.dpr);
    if (this.canvas.width !== pixelW || this.canvas.height !== pixelH) {
      this.canvas.width = pixelW;
      this.canvas.height = pixelH;
    }
    this.canvas.style.height = `${this.cssHeight}px`;
  }

  private syncButtonStates(): void {
    for (const [mode, btn] of this.modeButtons) {
      const active = mode === this.mode;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
    }
    for (const [key, btn] of this.modelButtons) {
      const active = key === this.model.key;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    }
  }

  private getExpectedSingleQueueFps(): number {
    if (this.model.key === '224') return 56;
    if (this.model.key === '392') return 18;
    return 11;
  }

  private getDropsPerInference(): number {
    return Math.floor(this.model.inferenceMs / VSYNC_MS);
  }

  private updateCaption(): void {
    const ms = this.model.inferenceMs;
    const drops = this.getDropsPerInference();
    if (this.mode === 'single-queue') {
      const fps = this.getExpectedSingleQueueFps();
      this.captionEl.innerHTML = `<strong>Single Queue (Main Thread):</strong> each <strong>${ms} ms</strong> inference blocks the 8.3 ms display loop, dropping <strong>${drops} vsyncs</strong> in a row (~${fps} fps). Click <strong>Dual Lane</strong> to decouple.`;
    } else {
      this.captionEl.innerHTML = `<strong>Dual Lane (Isolated Worker):</strong> 0.4 ms fast-lane shaders lock cleanly to <strong>120 fps · 0 drops</strong> while <strong>${ms} ms</strong> inference runs off-thread and hands off asynchronously.`;
    }
  }

  private prewarmTimeline(durationMs: number): void {
    const stepMs = 2;
    let remaining = durationMs;
    while (remaining > 0) {
      const delta = Math.min(stepMs, remaining);
      this.advanceSim(delta, delta / SIM_MS_PER_REAL_SEC);
      remaining -= delta;
    }
    // Keep initial missed-vsync readout crisp and immediate
    if (this.mode === 'single-queue') {
      this.displayedFps = this.getExpectedSingleQueueFps();
    } else {
      this.displayedFps = 120;
      this.missedVsyncCount = 0;
    }
  }

  private spawnWorkerBlock(startMs: number): void {
    const duration = this.model.inferenceMs;
    const endMs = startMs + duration;
    this.blocks.push({
      startMs,
      endMs,
      durationMs: duration,
      lane: 'worker',
      label: `INFERENCE ${duration}ms · ${this.model.patches}p`,
      handoffScheduled: false,
    });
    this.workerBusyUntilMs = endMs;
  }

  private advanceSim(deltaSimMs: number, realDt: number): void {
    this.simTimeMs += deltaSimMs;
    this.dropFlash = Math.max(0, this.dropFlash - realDt * 2.8);

    // In dual-lane mode, check if any worker block just finished and queue a handoff arrow
    if (this.mode === 'dual-lane') {
      for (const b of this.blocks) {
        if (b.lane === 'worker' && !b.handoffScheduled && this.simTimeMs >= b.endMs) {
          b.handoffScheduled = true;
          this.pendingHandoffFromMs = b.endMs;
        }
      }
      if (this.simTimeMs >= this.workerBusyUntilMs + 2.5) {
        this.spawnWorkerBlock(this.simTimeMs);
      }
    }

    // Process every 120 Hz vsync boundary crossed since last tick
    while (this.nextVsyncIndex * VSYNC_MS <= this.simTimeMs) {
      const vsyncTime = this.nextVsyncIndex * VSYNC_MS;
      this.nextVsyncIndex++;

      if (this.mode === 'single-queue') {
        if (vsyncTime < this.mainThreadBusyUntilMs) {
          // Display missed its 8.33ms deadline because inference is occupying the lane
          this.vsyncTicks.push({
            timeMs: vsyncTime,
            dropped: true,
            receivedHandoff: false,
          });
          this.missedVsyncCount++;
          this.dropFlash = 1;
        } else {
          // Main thread finally renders a frame, then immediately stalls on next inference
          this.vsyncTicks.push({
            timeMs: vsyncTime,
            dropped: false,
            receivedHandoff: false,
          });
          const startMs = vsyncTime + FAST_SHADER_MS + 0.9;
          const duration = this.model.inferenceMs;
          // Realistic subtle main-thread composite/GC jitter (~2.8ms every 3rd cycle)
          // yields 5 drops per 47ms block and an authentic ~18 fps average.
          const jitterMs = this.singleQueueCycleCount % 3 === 2 ? 2.4 : 0;
          this.singleQueueCycleCount++;
          const endMs = startMs + duration;

          this.blocks.push({
            startMs,
            endMs,
            durationMs: duration,
            lane: 'main',
            label: `INFERENCE ${duration}ms (BLOCKING)`,
            handoffScheduled: true,
          });
          this.mainThreadBusyUntilMs = endMs + jitterMs;
        }
      } else {
        // Dual lane: Display lane NEVER drops a beat!
        let receivedHandoff = false;
        if (this.pendingHandoffFromMs !== null && vsyncTime >= this.pendingHandoffFromMs) {
          this.handoffs.push({
            fromMs: this.pendingHandoffFromMs,
            toMs: vsyncTime,
          });
          this.pendingHandoffFromMs = null;
          receivedHandoff = true;
        }
        this.vsyncTicks.push({
          timeMs: vsyncTime,
          dropped: false,
          receivedHandoff,
        });
      }
    }

    // Smoothly converge displayed FPS toward active mode's live rate
    const targetFps =
      this.mode === 'dual-lane' ? 120 : this.getExpectedSingleQueueFps();
    this.displayedFps += (targetFps - this.displayedFps) * Math.min(1, realDt * 6.5);

    // Prune ancient history far off the left edge of the viewport
    const cutoffMs = this.simTimeMs - 340;
    if (this.vsyncTicks.length > 0 && this.vsyncTicks[0].timeMs < cutoffMs) {
      this.vsyncTicks = this.vsyncTicks.filter((t) => t.timeMs >= cutoffMs);
    }
    if (this.blocks.length > 0 && this.blocks[0].endMs < cutoffMs) {
      this.blocks = this.blocks.filter((b) => b.endMs >= cutoffMs);
    }
    if (this.handoffs.length > 0 && this.handoffs[0].toMs < cutoffMs) {
      this.handoffs = this.handoffs.filter((h) => h.toMs >= cutoffMs);
    }
  }

  private computeLayout(): ClockLayout {
    const w = this.cssWidth;
    const h = this.cssHeight;
    const padX = 12;
    const hudW = Math.max(152, Math.min(182, Math.round(w * 0.225)));
    const hudGap = 12;

    const timelineLeft = padX;
    const timelineRight = Math.max(timelineLeft + 180, w - padX - hudW - hudGap);
    const playheadX = timelineRight - 14;

    // ~24–28px per 8.33ms vsync tick so 5 consecutive drops are clearly spaced
    const timelineW = timelineRight - timelineLeft;
    const pxPerMs = Math.max(2.1, Math.min(3.3, timelineW / 195));

    const track1Y = 28;
    const track1H = 84;
    const track2Y = 120;
    const track2H = 82;

    const hudX = timelineRight + hudGap;
    const hudY = 10;
    const hudH = h - 20;

    return {
      w,
      h,
      timelineLeft,
      timelineRight,
      playheadX,
      pxPerMs,
      track1Y,
      track1H,
      track2Y,
      track2H,
      hudX,
      hudY,
      hudW,
      hudH,
    };
  }

  private timeToX(timeMs: number, layout: ClockLayout): number {
    return layout.playheadX - (this.simTimeMs - timeMs) * layout.pxPerMs;
  }

  private render(): void {
    const ctx = this.ctx;
    const layout = this.computeLayout();
    const { w, h } = layout;

    ctx.save();
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);

    // Background
    ctx.fillStyle = PALETTE.bg;
    ctx.fillRect(0, 0, w, h);

    this.drawRulerHeader(ctx, layout);
    this.drawTrackShells(ctx, layout);
    this.drawScrollingTimeline(ctx, layout);
    this.drawRightHud(ctx, layout);

    ctx.restore();
  }

  private drawRulerHeader(ctx: CanvasRenderingContext2D, layout: ClockLayout): void {
    ctx.font = `600 9.5px ${FONT_MONO}`;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.fillStyle = PALETTE.muted;
    ctx.fillText(
      '120 Hz VSYNC TIMELINE · 8.33 ms / beat',
      layout.timelineLeft + 2,
      15,
    );

    ctx.textAlign = 'right';
    ctx.fillStyle = 'rgba(139, 155, 180, 0.55)';
    ctx.fillText('NOW ▼', layout.playheadX + 4, 15);
  }

  private drawTrackShells(ctx: CanvasRenderingContext2D, layout: ClockLayout): void {
    const { timelineLeft, timelineRight, track1Y, track1H, track2Y, track2H } = layout;
    const trackW = timelineRight - timelineLeft;
    const isDual = this.mode === 'dual-lane';

    // Track 1: Display Lane (120 Hz, 8.3 ms budget)
    roundedRectPath(ctx, timelineLeft, track1Y, trackW, track1H, 7);
    ctx.fillStyle = 'rgba(15, 23, 42, 0.62)';
    ctx.fill();
    ctx.strokeStyle =
      !isDual && this.dropFlash > 0.25
        ? 'rgba(251, 113, 133, 0.55)'
        : isDual
          ? 'rgba(56, 189, 248, 0.34)'
          : PALETTE.border;
    ctx.lineWidth = 1;
    ctx.stroke();

    // Track 2: Worker Lane
    ctx.save();
    roundedRectPath(ctx, timelineLeft, track2Y, trackW, track2H, 7);
    ctx.fillStyle = isDual ? 'rgba(15, 23, 42, 0.62)' : 'rgba(11, 15, 26, 0.45)';
    ctx.fill();
    if (!isDual) {
      ctx.setLineDash([4, 4]);
    }
    ctx.strokeStyle = isDual
      ? 'rgba(251, 191, 36, 0.32)'
      : 'rgba(139, 155, 180, 0.16)';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.restore();
  }

  private drawScrollingTimeline(ctx: CanvasRenderingContext2D, layout: ClockLayout): void {
    const {
      timelineLeft,
      timelineRight,
      playheadX,
      pxPerMs,
      track1Y,
      track1H,
      track2Y,
      track2H,
    } = layout;

    const track1BarY = track1Y + 40;
    const track1BarH = 36;
    const track2BarY = track2Y + 32;
    const track2BarH = 38;

    ctx.save();
    // Clip scrolling content strictly inside the timeline frame
    ctx.beginPath();
    ctx.rect(timelineLeft + 1, track1Y + 1, timelineRight - timelineLeft - 2, track2Y + track2H - track1Y - 2);
    ctx.clip();

    // 1. Vertical 8.33 ms vsync hairline gridlines scrolling leftward
    const visibleMsSpan = (playheadX - timelineLeft) / pxPerMs + 16;
    const firstIndex = Math.max(0, Math.floor((this.simTimeMs - visibleMsSpan) / VSYNC_MS));
    const lastIndex = Math.ceil((this.simTimeMs + 14) / VSYNC_MS);

    ctx.lineWidth = 1;
    for (let idx = firstIndex; idx <= lastIndex; idx++) {
      const tMs = idx * VSYNC_MS;
      const x = this.timeToX(tMs, layout);
      if (x < timelineLeft || x > timelineRight) continue;

      ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
      ctx.beginPath();
      ctx.moveTo(Math.round(x) + 0.5, track1Y + 2);
      ctx.lineTo(Math.round(x) + 0.5, track1Y + track1H - 2);
      ctx.stroke();

      ctx.strokeStyle = 'rgba(148, 163, 184, 0.065)';
      ctx.beginPath();
      ctx.moveTo(Math.round(x) + 0.5, track2Y + 2);
      ctx.lineTo(Math.round(x) + 0.5, track2Y + track2H - 2);
      ctx.stroke();
    }

    // 2. Dotted vertical handoff arrows from Track 2 (Worker finish) -> Track 1 (next VSync)
    for (const h of this.handoffs) {
      const xFrom = this.timeToX(h.fromMs, layout);
      const xTo = this.timeToX(h.toMs, layout);
      if (xTo < timelineLeft - 12 || xFrom > timelineRight + 12) continue;

      const midX = xTo;
      const yBottom = track2BarY;
      const yTop = track1BarY + track1BarH + 3;

      ctx.save();
      ctx.strokeStyle = 'rgba(52, 211, 153, 0.72)';
      ctx.lineWidth = 1.25;
      ctx.setLineDash([2.5, 3]);
      ctx.beginPath();
      ctx.moveTo(xFrom, yBottom);
      ctx.lineTo(midX, yTop + 4);
      ctx.stroke();
      ctx.setLineDash([]);

      // Tiny upward emerald arrowhead into Display Lane
      ctx.fillStyle = PALETTE.emerald;
      ctx.beginPath();
      ctx.moveTo(midX, yTop);
      ctx.lineTo(midX - 3.2, yTop + 5.5);
      ctx.lineTo(midX + 3.2, yTop + 5.5);
      ctx.closePath();
      ctx.fill();

      // Origin dot on Worker block finish
      ctx.beginPath();
      ctx.arc(xFrom, yBottom, 2.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // 3. Inference blocks (either choking Track 1 in single-queue, or smoothly running in Track 2)
    for (const block of this.blocks) {
      const visibleEndMs = Math.min(block.endMs, this.simTimeMs);
      if (visibleEndMs <= block.startMs) continue;

      const x0 = this.timeToX(block.startMs, layout);
      const x1 = this.timeToX(visibleEndMs, layout);
      if (x1 < timelineLeft - 8 || x0 > timelineRight + 8) continue;

      const bw = Math.max(4, x1 - x0);
      const by = block.lane === 'main' ? track1BarY + 2 : track2BarY;
      const bh = block.lane === 'main' ? track1BarH - 4 : track2BarH;

      roundedRectPath(ctx, x0, by, bw, bh, 4.5);
      ctx.fillStyle =
        block.lane === 'main'
          ? 'rgba(251, 191, 36, 0.24)'
          : 'rgba(251, 191, 36, 0.19)';
      ctx.fill();
      ctx.strokeStyle =
        block.lane === 'main'
          ? 'rgba(251, 191, 36, 0.9)'
          : 'rgba(251, 191, 36, 0.75)';
      ctx.lineWidth = 1.25;
      ctx.stroke();

      // Subtle diagonal progress texture inside the inference block
      ctx.save();
      roundedRectPath(ctx, x0, by, bw, bh, 4.5);
      ctx.clip();
      ctx.strokeStyle = 'rgba(251, 191, 36, 0.12)';
      ctx.lineWidth = 1;
      for (let sx = x0 - bh; sx < x0 + bw + bh; sx += 11) {
        ctx.beginPath();
        ctx.moveTo(sx, by + bh);
        ctx.lineTo(sx + bh * 0.65, by);
        ctx.stroke();
      }
      ctx.restore();

      // Label inside block if wide enough
      if (bw > 44) {
        ctx.font = `700 9.5px ${FONT_MONO}`;
        ctx.fillStyle = PALETTE.amber;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        const shortLabel = bw > 142 ? block.label : `${block.durationMs}ms`;
        ctx.fillText(shortLabel, x0 + bw * 0.5, by + bh * 0.5 + 0.5);
      }
    }

    // 4. VSync ticks in Track 1 (either clean cyan 0.4ms ticks or bright crimson DROP beats!)
    for (const tick of this.vsyncTicks) {
      const x = this.timeToX(tick.timeMs, layout);
      if (x < timelineLeft - 10 || x > timelineRight + 10) continue;

      if (tick.dropped) {
        // Bright crimson vertical vsync drop line + DROP badge (cleanly below track header)
        ctx.save();
        ctx.strokeStyle = 'rgba(251, 113, 133, 0.92)';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(x, track1Y + 34);
        ctx.lineTo(x, track1Y + track1H - 4);
        ctx.stroke();

        // Crimson warning beacon at top of bar
        ctx.fillStyle = PALETTE.crimson;
        ctx.beginPath();
        ctx.arc(x, track1Y + 35, 2.8, 0, Math.PI * 2);
        ctx.fill();

        // Crisp DROP micro-label in dedicated band below Track 1 header pill
        ctx.font = `700 7.5px ${FONT_MONO}`;
        ctx.fillStyle = PALETTE.crimson;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        ctx.fillText('DROP', x, track1Y + 23);
        ctx.restore();
      } else {
        // Crisp cyan 0.4ms fast-lane shader/optical-flow tick
        const tickW = Math.max(3.5, FAST_SHADER_MS * pxPerMs + 2.2);
        const tickColor = tick.receivedHandoff ? PALETTE.emerald : PALETTE.cyan;

        ctx.save();
        // Soft vertical glow behind tick
        ctx.fillStyle = tick.receivedHandoff
          ? 'rgba(52, 211, 153, 0.25)'
          : 'rgba(56, 189, 248, 0.2)';
        ctx.fillRect(x - 2, track1BarY - 1, tickW + 4, track1BarH + 2);

        // Solid crisp tick pill
        roundedRectPath(ctx, x, track1BarY, tickW, track1BarH, 1.8);
        ctx.fillStyle = tickColor;
        ctx.fill();

        // Bright top highlight dot
        ctx.fillStyle = '#f8fafc';
        ctx.fillRect(x + 0.5, track1BarY + 1, Math.max(1.5, tickW - 1), 2.5);
        ctx.restore();
      }
    }

    // 5. Left-edge obsidian fade-out mask for graceful Sam Rose scrolling decay
    const fadeGrad = ctx.createLinearGradient(timelineLeft, 0, timelineLeft + 34, 0);
    fadeGrad.addColorStop(0, PALETTE.bg);
    fadeGrad.addColorStop(1, 'rgba(7, 8, 12, 0)');
    ctx.fillStyle = fadeGrad;
    ctx.fillRect(timelineLeft, track1Y, 36, track2Y + track2H - track1Y);

    // 6. Live NOW playhead cursor
    ctx.strokeStyle =
      this.mode === 'single-queue' && this.dropFlash > 0.25
        ? 'rgba(251, 113, 133, 0.85)'
        : 'rgba(56, 189, 248, 0.72)';
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(playheadX, track1Y + 1);
    ctx.lineTo(playheadX, track2Y + track2H - 1);
    ctx.stroke();

    ctx.restore();

    // 7. Track header pills (drawn cleanly on top of the fade so always legible)
    this.drawTrackBadge(
      ctx,
      timelineLeft + 8,
      track1Y + 5,
      'TRACK 1 · DISPLAY LANE (120 Hz · 8.3ms budget)',
      this.mode === 'dual-lane' ? PALETTE.cyan : PALETTE.crimson,
    );

    this.drawTrackBadge(
      ctx,
      timelineLeft + 8,
      track2Y + 6,
      this.mode === 'dual-lane'
        ? 'TRACK 2 · WORKER LANE (Off-Thread Neural Inference)'
        : 'TRACK 2 · WORKER LANE (IDLE — Main thread blocked)',
      this.mode === 'dual-lane' ? PALETTE.amber : PALETTE.muted,
    );

    if (this.mode === 'single-queue') {
      ctx.font = `500 10px ${FONT_MONO}`;
      ctx.fillStyle = 'rgba(139, 155, 180, 0.42)';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(
        'Worker thread sitting idle — toggle Dual Lane to offload inference',
        (timelineLeft + timelineRight) * 0.5,
        track2BarY + track2BarH * 0.5,
      );
    }
  }

  private drawTrackBadge(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    text: string,
    dotColor: string,
  ): void {
    ctx.save();
    ctx.font = `700 9px ${FONT_MONO}`;
    const textW = ctx.measureText(text).width;
    const padL = 14;
    const padR = 7;
    const h = 16;
    const w = padL + textW + padR;

    roundedRectPath(ctx, x, y, w, h, 4);
    ctx.fillStyle = 'rgba(7, 8, 12, 0.86)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.18)';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = dotColor;
    ctx.beginPath();
    ctx.arc(x + 7, y + h * 0.5, 2.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = PALETTE.text;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, x + padL, y + h * 0.5 + 0.5);
    ctx.restore();
  }

  private drawRightHud(ctx: CanvasRenderingContext2D, layout: ClockLayout): void {
    const { hudX, hudY, hudW, hudH } = layout;
    const isDual = this.mode === 'dual-lane';

    roundedRectPath(ctx, hudX, hudY, hudW, hudH, 8);
    ctx.fillStyle = PALETTE.card;
    ctx.fill();
    ctx.strokeStyle =
      !isDual && this.dropFlash > 0.3
        ? 'rgba(251, 113, 133, 0.6)'
        : PALETTE.border;
    ctx.lineWidth = 1;
    ctx.stroke();

    const innerX = hudX + 12;
    const innerW = hudW - 24;
    const sectionH = hudH / 3;

    // Hairline dividers between the 3 HUD sections
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1;
    for (let i = 1; i <= 2; i++) {
      const dy = Math.round(hudY + sectionH * i) + 0.5;
      ctx.beginPath();
      ctx.moveTo(hudX + 10, dy);
      ctx.lineTo(hudX + hudW - 10, dy);
      ctx.stroke();
    }

    // Section 1: Display FPS
    const fpsInt = Math.round(this.displayedFps);
    const fpsColor = isDual ? PALETTE.emerald : PALETTE.crimson;
    const s1Y = hudY + 11;

    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.font = `600 9px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.muted;
    ctx.fillText('DISPLAY FPS', innerX, s1Y);

    ctx.font = `700 22px ${FONT_MONO}`;
    ctx.fillStyle = fpsColor;
    const fpsStr = isDual ? `${fpsInt}` : `~${fpsInt}`;
    ctx.fillText(fpsStr, innerX, s1Y + 13);

    const fpsNumW = ctx.measureText(fpsStr).width;
    ctx.font = `600 10px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.muted;
    ctx.fillText('fps', innerX + fpsNumW + 5, s1Y + 23);

    ctx.font = `500 8.5px ${FONT_MONO}`;
    ctx.fillStyle = isDual ? 'rgba(52, 211, 153, 0.8)' : 'rgba(251, 113, 133, 0.85)';
    ctx.fillText(
      isDual ? '0.4ms fast-lane locked' : 'blocked by main thread',
      innerX,
      s1Y + 41,
    );

    // Section 2: Missed VSyncs
    const s2Y = hudY + sectionH + 10;
    const dropColor = this.missedVsyncCount === 0 ? PALETTE.emerald : PALETTE.crimson;

    ctx.font = `600 9px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.muted;
    ctx.fillText('MISSED VSYNCS', innerX, s2Y);

    ctx.font = `700 20px ${FONT_MONO}`;
    ctx.fillStyle = dropColor;
    ctx.fillText(String(this.missedVsyncCount), innerX, s2Y + 13);

    ctx.font = `500 8.5px ${FONT_MONO}`;
    ctx.fillStyle =
      this.missedVsyncCount === 0
        ? 'rgba(52, 211, 153, 0.78)'
        : 'rgba(251, 113, 133, 0.85)';
    ctx.fillText(
      isDual
        ? '0 drops · 120 Hz clean'
        : `${this.getDropsPerInference()} drops / inference`,
      innerX,
      s2Y + 39,
    );

    // Section 3: Attention Cost O(N²)
    const s3Y = hudY + sectionH * 2 + 10;
    const attnColor =
      this.model.key === '224'
        ? PALETTE.cyan
        : this.model.key === '392'
          ? PALETTE.amber
          : PALETTE.crimson;

    ctx.font = `600 9px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.muted;
    ctx.fillText('ATTENTION COST', innerX, s3Y);

    ctx.font = `700 17px ${FONT_MONO}`;
    ctx.fillStyle = attnColor;
    ctx.fillText(this.model.attentionMultiplier, innerX, s3Y + 13);

    const multW = ctx.measureText(this.model.attentionMultiplier).width;
    ctx.font = `500 8.5px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.muted;
    ctx.fillText(`O(N²) · ${this.model.patches}p`, innerX + multW + 6, s3Y + 19);

    // Proportional O(N²) cost bar (1× vs 9.4× vs 28.6×)
    const barY = s3Y + 39;
    const barH = 6;
    roundedRectPath(ctx, innerX, barY, innerW, barH, 3);
    ctx.fillStyle = PALETTE.cardDeep;
    ctx.fill();
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
    ctx.stroke();

    const fillW = Math.max(8, innerW * this.model.attentionRatio);
    roundedRectPath(ctx, innerX, barY, fillW, barH, 3);
    ctx.fillStyle = attnColor;
    ctx.fill();
  }
}
