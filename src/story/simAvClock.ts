export type VideoRateOption = 24 | 30 | 60;
export type DisplayRateOption = 60 | 120;

const PALETTE = {
  bg: '#07080c',
  cardDeep: '#090e1a',
  border: '#1e293b',
  text: '#e2e8f0',
  textBright: '#f8fafc',
  muted: '#8b9bb4',
  cyan: '#38bdf8',
  emerald: '#34d399',
  amber: '#fbbf24',
  crimson: '#fb7185',
} as const;

const FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace";
const CANVAS_CSS_HEIGHT = 244;

function roundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const rad = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.lineTo(x + w - rad, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
  ctx.lineTo(x + w, y + h - rad);
  ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
  ctx.lineTo(x + rad, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
  ctx.lineTo(x, y + rad);
  ctx.quadraticCurveTo(x, y, x + rad, y);
  ctx.closePath();
}

/**
 * Interactive A/V Sync & Display Cadence Visualizer:
 * - Top band: Display VSync vs Video PTS pulldown pattern (shows why 24fps on 60Hz creates 3:2 judder while 120Hz is an exact 5:5 lock)
 * - Bottom band: ITU-R BT.1359 lip-sync perceptual window (-45ms audio early .. +125ms audio late) with interactive drift slider
 */
export class SimAvClock {
  private readonly root: HTMLDivElement;
  private readonly canvasWrap: HTMLDivElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly captionEl: HTMLParagraphElement;
  private readonly videoBtns = new Map<VideoRateOption, HTMLButtonElement>();
  private readonly dispBtns = new Map<DisplayRateOption, HTMLButtonElement>();
  private readonly offsetSlider: HTMLInputElement;
  private readonly offsetVal: HTMLSpanElement;
  private readonly abortController = new AbortController();
  private readonly resizeObserver: ResizeObserver | null;

  private videoFps: VideoRateOption = 24;
  private displayHz: DisplayRateOption = 60;
  private avOffsetMs = 0; // + = audio late (video early), - = audio early (video late)
  private cssWidth = 820;
  private readonly cssHeight = CANVAS_CSS_HEIGHT;
  private dpr = 1;
  private draggingBar = false;
  private barBounds = { x: 20, y: 152, w: 780, h: 32 };
  private destroyed = false;

  constructor(container: HTMLElement) {
    this.root = document.createElement('div');
    this.root.className = 'sim-card sim-av-clock';

    const controls = document.createElement('div');
    controls.className = 'sim-controls';

    const rateGroup = document.createElement('div');
    rateGroup.className = 'sim-btn-group';

    for (const fps of [24, 30, 60] as const) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sim-btn';
      btn.textContent = `Video ${fps}fps`;
      btn.addEventListener(
        'click',
        () => {
          this.videoFps = fps;
          this.syncControls();
          this.render();
        },
        { signal: this.abortController.signal },
      );
      this.videoBtns.set(fps, btn);
      rateGroup.appendChild(btn);
    }

    const dispGroup = document.createElement('div');
    dispGroup.className = 'sim-btn-group';
    for (const hz of [60, 120] as const) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sim-btn';
      btn.textContent = `${hz} Hz Screen`;
      btn.dataset.tone = hz === 120 ? 'ok' : 'amber';
      btn.addEventListener(
        'click',
        () => {
          this.displayHz = hz;
          this.syncControls();
          this.render();
        },
        { signal: this.abortController.signal },
      );
      this.dispBtns.set(hz, btn);
      dispGroup.appendChild(btn);
    }

    const offsetWrap = document.createElement('label');
    offsetWrap.className = 'story-slider-inline';
    const offsetLabel = document.createElement('span');
    offsetLabel.textContent = 'A/V Drift';
    this.offsetSlider = document.createElement('input');
    this.offsetSlider.type = 'range';
    this.offsetSlider.min = '-160';
    this.offsetSlider.max = '160';
    this.offsetSlider.step = '5';
    this.offsetSlider.value = '0';
    this.offsetVal = document.createElement('span');
    this.offsetVal.textContent = '0 ms';
    this.offsetSlider.addEventListener(
      'input',
      () => {
        this.avOffsetMs = Number(this.offsetSlider.value);
        this.syncControls();
        this.render();
      },
      { signal: this.abortController.signal },
    );
    offsetWrap.append(offsetLabel, this.offsetSlider, this.offsetVal);

    controls.append(rateGroup, dispGroup, offsetWrap);
    this.root.appendChild(controls);

    this.canvasWrap = document.createElement('div');
    this.canvasWrap.className = 'sim-canvas-wrap';
    this.canvas = document.createElement('canvas');
    this.canvas.className = 'sim-canvas';
    this.canvas.setAttribute(
      'aria-label',
      'Interactive display vsync pulldown and ITU-R BT.1359 audio-video lip-sync tolerance visualizer',
    );
    this.canvasWrap.appendChild(this.canvas);
    this.root.appendChild(this.canvasWrap);

    const ctx = this.canvas.getContext('2d');
    if (!ctx) throw new Error('SimAvClock: failed to create 2D context');
    this.ctx = ctx;

    this.captionEl = document.createElement('p');
    this.captionEl.className = 'sim-caption';
    this.root.appendChild(this.captionEl);

    container.appendChild(this.root);

    // Direct pointer scrubbing right on the ITU-R BT.1359 lip-sync bar
    const scrubFromPointer = (ev: PointerEvent): void => {
      const rect = this.canvas.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      const frac = Math.max(0, Math.min(1, (x - this.barBounds.x) / Math.max(1, this.barBounds.w)));
      const rawMs = -160 + frac * 320;
      const snapped = Math.round(rawMs / 5) * 5;
      if (snapped !== this.avOffsetMs) {
        this.avOffsetMs = snapped;
        this.offsetSlider.value = String(snapped);
        this.syncControls();
        this.render();
      }
    };
    this.canvas.addEventListener(
      'pointerdown',
      (ev) => {
        const rect = this.canvas.getBoundingClientRect();
        const y = ev.clientY - rect.top;
        if (y >= this.barBounds.y - 16 && y <= this.barBounds.y + this.barBounds.h + 22) {
          this.draggingBar = true;
          this.canvas.setPointerCapture(ev.pointerId);
          scrubFromPointer(ev);
        }
      },
      { signal: this.abortController.signal },
    );
    this.canvas.addEventListener(
      'pointermove',
      (ev) => {
        const rect = this.canvas.getBoundingClientRect();
        const y = ev.clientY - rect.top;
        const onBar = y >= this.barBounds.y - 16 && y <= this.barBounds.y + this.barBounds.h + 22;
        this.canvas.style.cursor = this.draggingBar ? 'grabbing' : onBar ? 'ew-resize' : 'default';
        if (this.draggingBar) scrubFromPointer(ev);
      },
      { signal: this.abortController.signal },
    );
    const stopDrag = (): void => {
      this.draggingBar = false;
    };
    this.canvas.addEventListener('pointerup', stopDrag, { signal: this.abortController.signal });
    this.canvas.addEventListener('pointercancel', stopDrag, { signal: this.abortController.signal });

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => {
        this.measureAndResize();
        this.render();
      });
      this.resizeObserver.observe(this.canvasWrap);
    } else {
      this.resizeObserver = null;
    }

    this.syncControls();
    this.measureAndResize();
    this.render();
  }

  private measureAndResize(): void {
    const rect = this.canvasWrap.getBoundingClientRect();
    const width = Math.max(320, Math.round(rect.width || 820));
    this.cssWidth = width;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.round(width * this.dpr);
    this.canvas.height = Math.round(this.cssHeight * this.dpr);
    this.canvas.style.height = `${this.cssHeight}px`;
  }

  private syncControls(): void {
    for (const [fps, btn] of this.videoBtns) {
      btn.classList.toggle('active', fps === this.videoFps);
    }
    for (const [hz, btn] of this.dispBtns) {
      btn.classList.toggle('active', hz === this.displayHz);
    }
    const sign = this.avOffsetMs > 0 ? '+' : '';
    this.offsetVal.textContent = `${sign}${this.avOffsetMs} ms`;

    const ratio = this.displayHz / this.videoFps;
    const isEven = Math.abs(ratio - Math.round(ratio)) < 0.001;
    const cadenceNote = isEven
      ? `${this.videoFps}fps on ${this.displayHz}Hz = exact ${Math.round(ratio)}× lock (zero pulldown judder)`
      : `${this.videoFps}fps on ${this.displayHz}Hz = uneven 3:2 pulldown (alternating 33ms / 50ms holds -> visible judder)`;

    const syncStatus =
      this.avOffsetMs >= -45 && this.avOffsetMs <= 125
        ? 'Inside ITU-R BT.1359 lip-sync tolerance'
        : this.avOffsetMs < -45
          ? 'Audio too early — noticeably out of sync (drop/skip video frame to catch up)'
          : 'Audio too late — noticeably lagging lips (hold video frame briefly)';

    this.captionEl.innerHTML = `<strong>Cadence</strong>: ${cadenceNote} · <strong>Sync</strong>: ${syncStatus}.`;
  }

  private render(): void {
    const ctx = this.ctx;
    ctx.save();
    ctx.scale(this.dpr, this.dpr);

    const w = this.cssWidth;
    const h = this.cssHeight;
    ctx.fillStyle = PALETTE.bg;
    ctx.fillRect(0, 0, w, h);

    const padX = Math.max(16, Math.min(26, w * 0.03));
    const innerW = w - padX * 2;

    // --- TOP BAND: Display VSync vs Video PTS Cadence over 250ms window ---
    const windowMs = 250;
    const topY = 34;
    const rowH = 30;

    ctx.font = `500 10.5px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.muted;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(
      `1. CADENCE MAPPING OVER 250 ms — VIDEO (${this.videoFps} FPS) PRESENTED ON ${this.displayHz} HZ VSYNC`,
      padX,
      12,
    );

    const videoInterval = 1000 / this.videoFps;
    const dispInterval = 1000 / this.displayHz;
    const vsyncCount = Math.floor(windowMs / dispInterval);

    // Count how many VSync ticks hold each video frame index
    const frameHolds = new Map<number, { startTick: number; count: number }>();
    for (let t = 0; t < vsyncCount; t++) {
      const tMs = t * dispInterval + 0.01;
      const frameIdx = Math.floor(tMs / videoInterval);
      const cur = frameHolds.get(frameIdx);
      if (cur) {
        cur.count++;
      } else {
        frameHolds.set(frameIdx, { startTick: t, count: 1 });
      }
    }

    // Track 1: Video frame hold blocks
    const tickW = innerW / vsyncCount;
    let firstHold: number | null = null;
    for (const [frameIdx, info] of frameHolds) {
      if (firstHold === null) firstHold = info.count;
      const x = padX + info.startTick * tickW;
      const bw = info.count * tickW - 2;
      const isJudder = this.videoFps === 24 && this.displayHz === 60 && info.count !== 2;
      roundedRect(ctx, x, topY, Math.max(6, bw), rowH, 5);
      ctx.fillStyle = isJudder ? 'rgba(251, 191, 36, 0.2)' : 'rgba(56, 189, 248, 0.16)';
      ctx.fill();
      ctx.strokeStyle = isJudder ? PALETTE.amber : PALETTE.cyan;
      ctx.lineWidth = 1;
      ctx.stroke();

      if (bw > 52) {
        ctx.font = `600 10px ${FONT_MONO}`;
        ctx.fillStyle = isJudder ? PALETTE.amber : PALETTE.textBright;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(`F${frameIdx} (${info.count}×)`, x + bw * 0.5, topY + rowH * 0.5);
      } else if (bw > 24) {
        ctx.font = `600 9px ${FONT_MONO}`;
        ctx.fillStyle = isJudder ? PALETTE.amber : PALETTE.textBright;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(`${info.count}×`, x + bw * 0.5, topY + rowH * 0.5);
      }
    }

    // Track 2: Display VSync ticks directly underneath
    const tickRowY = topY + rowH + 6;
    for (let t = 0; t < vsyncCount; t++) {
      const x = padX + t * tickW;
      ctx.fillStyle = t % 2 === 0 ? 'rgba(148, 163, 184, 0.35)' : 'rgba(148, 163, 184, 0.2)';
      ctx.fillRect(x, tickRowY, 1.5, 10);
    }
    ctx.font = `500 9.5px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.muted;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(
      `VSync ticks every ${dispInterval.toFixed(2)} ms (${vsyncCount} ticks shown)`,
      padX,
      tickRowY + 14,
    );

    // --- BOTTOM BAND: ITU-R BT.1359 Lip-Sync Perceptual Window ---
    const compact = w < 640;
    const syncTitleY = 126;
    ctx.font = `500 ${compact ? 9.5 : 10.5}px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.muted;
    ctx.textAlign = 'left';
    ctx.fillText(
      compact
        ? '2. LIP-SYNC WINDOW (DRAG BAR) · AUDIO = MASTER'
        : '2. PERCEPTUAL A/V SYNC WINDOW (ITU-R BT.1359 · DRAG BAR) — AUDIO IS MASTER CLOCK',
      padX,
      syncTitleY,
    );

    const barY = syncTitleY + 24;
    const barH = 32;
    this.barBounds = { x: padX, y: barY, w: innerW, h: barH };
    const minMs = -160;
    const maxMs = 160;
    const msToX = (ms: number): number => padX + ((ms - minMs) / (maxMs - minMs)) * innerW;

    // Background red danger track
    roundedRect(ctx, padX, barY, innerW, barH, 6);
    ctx.fillStyle = 'rgba(251, 113, 133, 0.14)';
    ctx.fill();
    ctx.strokeStyle = PALETTE.border;
    ctx.lineWidth = 1;
    ctx.stroke();

    // Acceptable green window: -45ms .. +125ms (notice asymmetry: humans tolerate late audio more than early audio!)
    const okLeft = msToX(-45);
    const okRight = msToX(125);
    ctx.fillStyle = 'rgba(52, 211, 153, 0.2)';
    ctx.fillRect(okLeft, barY + 1, okRight - okLeft, barH - 2);
    ctx.strokeStyle = 'rgba(52, 211, 153, 0.55)';
    ctx.strokeRect(okLeft, barY + 1, okRight - okLeft, barH - 2);

    // Tight studio window: -15ms .. +45ms
    const tightLeft = msToX(-15);
    const tightRight = msToX(45);
    ctx.fillStyle = 'rgba(52, 211, 153, 0.22)';
    ctx.fillRect(tightLeft, barY + 1, tightRight - tightLeft, barH - 2);

    // Zero center line
    const zeroX = msToX(0);
    ctx.strokeStyle = 'rgba(248, 250, 252, 0.45)';
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(zeroX, barY - 4);
    ctx.lineTo(zeroX, barY + barH + 4);
    ctx.stroke();
    ctx.setLineDash([]);

    // Zone labels (center label inside green bar on narrow viewports so it never collides with edge labels!)
    ctx.font = `500 ${compact ? 9 : 9.5}px ${FONT_MONO}`;
    ctx.textBaseline = 'top';
    ctx.fillStyle = PALETTE.crimson;
    ctx.textAlign = 'left';
    ctx.fillText(compact ? '−160ms early' : '−160ms (Audio early)', padX, barY + barH + 8);

    ctx.fillStyle = PALETTE.crimson;
    ctx.textAlign = 'right';
    ctx.fillText(compact ? '+160ms late' : '+160ms (Audio late)', padX + innerW, barY + barH + 8);

    ctx.fillStyle = PALETTE.emerald;
    ctx.textAlign = 'center';
    if (compact) {
      ctx.textBaseline = 'middle';
      ctx.fillText('OK: −45..+125ms', (okLeft + okRight) * 0.5, barY + barH * 0.5);
    } else {
      ctx.fillText('OK: −45ms .. +125ms (asymmetric)', (okLeft + okRight) * 0.5, barY + barH + 8);
    }

    // Current user drift marker
    const curX = msToX(this.avOffsetMs);
    const isOk = this.avOffsetMs >= -45 && this.avOffsetMs <= 125;
    const markerCol = isOk ? PALETTE.emerald : PALETTE.crimson;

    ctx.strokeStyle = markerCol;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(curX, barY - 6);
    ctx.lineTo(curX, barY + barH + 2);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(curX, barY + barH * 0.5, 6, 0, Math.PI * 2);
    ctx.fillStyle = markerCol;
    ctx.fill();
    ctx.strokeStyle = PALETTE.bg;
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.font = `700 10px ${FONT_MONO}`;
    ctx.fillStyle = markerCol;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    const sign = this.avOffsetMs > 0 ? '+' : '';
    ctx.fillText(`${sign}${this.avOffsetMs} ms`, Math.max(padX + 28, Math.min(w - padX - 28, curX)), barY - 7);

    void h;
    ctx.restore();
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.abortController.abort();
    this.resizeObserver?.disconnect();
    this.root.remove();
  }
}
