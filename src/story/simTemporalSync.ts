export type TemporalSyncMode = 'stale' | 'recursive' | 'dual';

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
  magenta: '#f472b6',
} as const;

const FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace";
const CANVAS_CSS_HEIGHT = 258;

// Slow-motion educational cycle so each inference hop & catch-up is easy to read
const INFER_CYCLE_SEC = 1.05; // Time between slow-lane worker launches
const INFER_LATENCY_SEC = 0.48; // Time worker spends computing Depth(T0)

const MODE_DEFS: ReadonlyArray<{
  mode: TemporalSyncMode;
  label: string;
  tone: 'warn' | 'amber' | 'ok';
}> = [
  { mode: 'stale', label: '1. Raw Stale Depth (Snap-Back)', tone: 'warn' },
  { mode: 'recursive', label: '2. Recursive Warp (Melt)', tone: 'amber' },
  { mode: 'dual', label: '3. Dual-Accumulator Catch-Up', tone: 'ok' },
];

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

/** Normalized horizontal trajectory in [0.16, 0.84] with smooth velocity changes. */
function objectPosNorm(tSec: number): number {
  return 0.5 + 0.32 * Math.sin(tSec * 1.45) + 0.04 * Math.sin(tSec * 2.9);
}

export class SimTemporalSync {
  private readonly root: HTMLDivElement;
  private readonly canvasWrap: HTMLDivElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly captionEl: HTMLParagraphElement;
  private readonly buttons = new Map<TemporalSyncMode, HTMLButtonElement>();
  private readonly abortController = new AbortController();
  private readonly resizeObserver: ResizeObserver | null;
  private readonly intersectionObserver: IntersectionObserver | null;

  private mode: TemporalSyncMode = 'stale';
  private cssWidth = 820;
  private readonly cssHeight = CANVAS_CSS_HEIGHT;
  private dpr = 1;

  private rafId: number | null = null;
  private lastTs = 0;
  private simTime = 0;
  private isVisible = true;
  private destroyed = false;

  // Simulated worker state
  private nextLaunchAt = 0.05;
  private inFlight = false;
  private captureTime = 0;
  private capturePos = objectPosNorm(0);
  private arrivalTime = 0;

  // Displayed depth states across the 3 modes
  private stalePos = objectPosNorm(0);
  private anchorTime = 0;
  private anchorPos = objectPosNorm(0);
  private hopsSinceAnchor = 0;
  private snapFlash = 0;
  private catchUpFlash = 0;

  constructor(container: HTMLElement) {
    this.root = document.createElement('div');
    this.root.className = 'sim-card sim-temporal-sync';

    const controls = document.createElement('div');
    controls.className = 'sim-controls';

    const btnGroup = document.createElement('div');
    btnGroup.className = 'sim-btn-group';
    btnGroup.setAttribute('role', 'tablist');
    btnGroup.setAttribute('aria-label', 'Temporal depth alignment strategy');

    for (const def of MODE_DEFS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sim-btn';
      btn.textContent = def.label;
      btn.dataset.tone = def.tone;
      btn.setAttribute('role', 'tab');
      btn.addEventListener(
        'click',
        () => this.setMode(def.mode),
        { signal: this.abortController.signal },
      );
      this.buttons.set(def.mode, btn);
      btnGroup.appendChild(btn);
    }

    controls.appendChild(btnGroup);
    this.root.appendChild(controls);

    this.canvasWrap = document.createElement('div');
    this.canvasWrap.className = 'sim-canvas-wrap';

    this.canvas = document.createElement('canvas');
    this.canvas.className = 'sim-canvas';
    this.canvas.setAttribute(
      'aria-label',
      'Interactive simulation of stale depth snap-back, recursive warp blur, and dual-accumulator optical-flow catch-up',
    );
    this.canvasWrap.appendChild(this.canvas);
    this.root.appendChild(this.canvasWrap);

    const ctx = this.canvas.getContext('2d');
    if (!ctx) {
      throw new Error('SimTemporalSync: failed to create 2D context');
    }
    this.ctx = ctx;

    this.captionEl = document.createElement('p');
    this.captionEl.className = 'sim-caption';
    this.root.appendChild(this.captionEl);

    container.appendChild(this.root);

    this.syncButtons();
    this.updateCaption();
    this.measureAndResize();

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => {
        this.measureAndResize();
        this.render();
      });
      this.resizeObserver.observe(this.canvasWrap);
    } else {
      this.resizeObserver = null;
    }

    if (typeof IntersectionObserver !== 'undefined') {
      this.intersectionObserver = new IntersectionObserver(
        (entries) => {
          const entry = entries[0];
          this.isVisible = entry ? entry.isIntersecting : true;
          this.updateLoopState();
        },
        { threshold: 0.05 },
      );
      this.intersectionObserver.observe(this.root);
    } else {
      this.intersectionObserver = null;
    }

    document.addEventListener(
      'visibilitychange',
      () => this.updateLoopState(),
      { signal: this.abortController.signal },
    );

    this.updateLoopState();
  }

  private setMode(next: TemporalSyncMode): void {
    if (this.mode === next) return;
    this.mode = next;
    this.syncButtons();
    this.updateCaption();
    this.render();
  }

  private syncButtons(): void {
    for (const [m, btn] of this.buttons) {
      const active = m === this.mode;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
    }
  }

  private updateCaption(): void {
    if (this.mode === 'stale') {
      this.captionEl.innerHTML =
        `<strong>Snap-Back Bug</strong>: when Depth(T₀) finishes at T₄, writing it directly overwrites the screen with a <strong>past silhouette</strong> — visibly lagging and popping.`;
    } else if (this.mode === 'recursive') {
      this.captionEl.innerHTML =
        `<strong>Recursive Melt</strong>: warping displayDepth[t−1] every frame compounds bilinear blur (<strong>20+ resamples/sec</strong>) until edges smear into soft halos.`;
    } else {
      this.captionEl.innerHTML =
        `<strong>Dual-Accumulator (Kinoform)</strong>: <code>inFlightAccum</code> catches Depth(T₀) up to T₄ in <strong>1 hop</strong>; <code>sinceAnchorAccum</code> projects forward in <strong>1 hop</strong> — sharp &amp; locked.`;
    }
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

  private updateLoopState(): void {
    const shouldRun = !this.destroyed && this.isVisible && !document.hidden;
    if (shouldRun && this.rafId === null) {
      this.lastTs = 0;
      this.rafId = requestAnimationFrame((ts) => this.tick(ts));
    } else if (!shouldRun && this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  private tick(ts: number): void {
    if (this.destroyed) return;
    const dt = this.lastTs > 0 ? Math.min(0.05, (ts - this.lastTs) * 0.001) : 1 / 60;
    this.lastTs = ts;
    this.step(dt);
    this.render();
    if (this.isVisible && !document.hidden) {
      this.rafId = requestAnimationFrame((nextTs) => this.tick(nextTs));
    } else {
      this.rafId = null;
    }
  }

  private step(dt: number): void {
    this.simTime += dt;
    this.snapFlash = Math.max(0, this.snapFlash - dt * 2.2);
    this.catchUpFlash = Math.max(0, this.catchUpFlash - dt * 2.2);

    // Launch a new slow-lane inference job periodically
    if (!this.inFlight && this.simTime >= this.nextLaunchAt) {
      this.inFlight = true;
      this.captureTime = this.simTime;
      this.capturePos = objectPosNorm(this.simTime);
      this.arrivalTime = this.simTime + INFER_LATENCY_SEC;
    }

    // Worker completes inference on Depth(T0) at T4
    if (this.inFlight && this.simTime >= this.arrivalTime) {
      this.inFlight = false;
      this.nextLaunchAt = this.simTime + (INFER_CYCLE_SEC - INFER_LATENCY_SEC);
      // Stale mode overwrites screen with capturePos (from T0!)
      this.stalePos = this.capturePos;
      // Dual-accumulator mode warps capturePos forward by inFlightAccum to current live position!
      this.anchorTime = this.simTime;
      this.anchorPos = objectPosNorm(this.simTime);
      this.hopsSinceAnchor = 0;
      this.snapFlash = 1;
      this.catchUpFlash = 1;
    } else {
      this.hopsSinceAnchor += dt * 45; // Simulated 60-120fps resample hops
    }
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
    const stageX = padX;
    const stageY = 34;
    const stageW = w - padX * 2;
    const stageH = 120;

    // Header label
    ctx.font = `500 10.5px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.muted;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(
      'SPATIAL ALIGNMENT VIEW — LIVE VIDEO OBJECT (CYAN) VS. DEPTH FIELD SILHOUETTE (DASHED)',
      padX,
      12,
    );

    // Stage frame
    roundedRect(ctx, stageX, stageY, stageW, stageH, 8);
    ctx.fillStyle = PALETTE.cardDeep;
    ctx.fill();
    ctx.strokeStyle = PALETTE.border;
    ctx.lineWidth = 1;
    ctx.stroke();

    // Subtle measurement ticks inside viewport
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.1)';
    ctx.lineWidth = 1;
    for (let i = 1; i < 8; i++) {
      const gx = stageX + (stageW * i) / 8;
      ctx.beginPath();
      ctx.moveTo(gx, stageY + 6);
      ctx.lineTo(gx, stageY + stageH - 6);
      ctx.stroke();
    }

    const liveNorm = objectPosNorm(this.simTime);
    const liveX = stageX + liveNorm * stageW;
    const midY = stageY + stageH * 0.52;
    const radius = 24;

    // Ghost marker showing where the worker snapshot was captured (T0) while in-flight
    if (this.inFlight) {
      const capX = stageX + this.capturePos * stageW;
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = 'rgba(251, 191, 36, 0.5)';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(capX, midY, radius, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.font = `500 9.5px ${FONT_MONO}`;
      ctx.fillStyle = PALETTE.amber;
      ctx.textAlign = 'center';
      ctx.fillText('T₀ snapshot', capX, midY + radius + 12);
      ctx.restore();
    }

    // Draw Depth Silhouette according to selected mode
    if (this.mode === 'stale') {
      const depthX = stageX + this.stalePos * stageW;
      const errPx = Math.round(Math.abs(liveX - depthX));

      // Error delta bracket between stale depth & live video
      if (errPx > 4) {
        const yBr = midY - radius - 14;
        ctx.save();
        ctx.strokeStyle = PALETTE.crimson;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(depthX, yBr);
        ctx.lineTo(liveX, yBr);
        ctx.stroke();
        ctx.font = `600 10px ${FONT_MONO}`;
        ctx.fillStyle = PALETTE.crimson;
        ctx.textAlign = 'center';
        ctx.fillText(`Δ ${errPx}px lag`, (depthX + liveX) * 0.5, yBr - 10);
        ctx.restore();
      }

      // Stale depth silhouette
      ctx.save();
      ctx.fillStyle = `rgba(251, 113, 133, ${0.18 + this.snapFlash * 0.22})`;
      ctx.strokeStyle = PALETTE.crimson;
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      ctx.arc(depthX, midY, radius + 2, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.font = `600 9.5px ${FONT_MONO}`;
      ctx.fillStyle = PALETTE.crimson;
      ctx.textAlign = 'center';
      // Place label cleanly BELOW the stale circle so it never collides with the top error bracket
      ctx.fillText(this.snapFlash > 0.35 ? 'SNAP BACK!' : 'Depth(T₀)', depthX, midY + radius + 12);
      ctx.restore();
    } else if (this.mode === 'recursive') {
      // Tracks live position, but blurs/melts with every recursive bilinear hop!
      const melt = Math.min(1, this.hopsSinceAnchor / 36);
      const depthX = liveX - (liveX - (stageX + this.anchorPos * stageW)) * 0.05;

      // Compounding blurred concentric halos simulating recursive resampling drift
      for (let ring = 5; ring >= 1; ring--) {
        const spread = melt * ring * 5.2;
        ctx.beginPath();
        ctx.arc(depthX, midY, radius + spread, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(251, 191, 36, ${(0.04 + 0.03 * (6 - ring)) * (0.45 + melt * 0.55)})`;
        ctx.fill();
      }
      ctx.save();
      ctx.strokeStyle = PALETTE.amber;
      ctx.globalAlpha = Math.max(0.28, 1 - melt * 0.65);
      ctx.lineWidth = 1.6 + melt * 4;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.arc(depthX, midY, radius + melt * 6, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();

      ctx.font = `600 10px ${FONT_MONO}`;
      ctx.fillStyle = PALETTE.amber;
      ctx.textAlign = 'center';
      ctx.fillText(
        `${Math.round(this.hopsSinceAnchor)} recursive warps → edge blur`,
        depthX,
        midY - radius - 18,
      );
    } else {
      // Dual-Accumulator Catch-Up: razor-sharp, 1-hop locked onto live object!
      const depthX = liveX;
      ctx.save();
      ctx.fillStyle = `rgba(52, 211, 153, ${0.14 + this.catchUpFlash * 0.22})`;
      ctx.strokeStyle = PALETTE.emerald;
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 3]);
      ctx.beginPath();
      ctx.arc(depthX, midY, radius + 3, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.setLineDash([]);

      // Show single-hop vector from anchorPos -> liveX
      const anchorX = stageX + this.anchorPos * stageW;
      if (Math.abs(liveX - anchorX) > 6) {
        ctx.strokeStyle = 'rgba(52, 211, 153, 0.7)';
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(anchorX, midY + radius + 12);
        ctx.lineTo(liveX, midY + radius + 12);
        ctx.stroke();
      }

      ctx.font = `600 10px ${FONT_MONO}`;
      ctx.fillStyle = PALETTE.emerald;
      ctx.textAlign = 'center';
      ctx.fillText(
        this.catchUpFlash > 0.35 ? '1-hop catchUpAnchor()' : '1-hop projectDepth() · Δ 0px',
        depthX,
        midY - radius - 18,
      );
      ctx.restore();
    }

    // Draw Live Video Object (always crisp cyan ring + crosshair)
    ctx.save();
    ctx.beginPath();
    ctx.arc(liveX, midY, radius, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(56, 189, 248, 0.14)';
    ctx.fill();
    ctx.strokeStyle = PALETTE.cyan;
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.strokeStyle = PALETTE.textBright;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(liveX - 7, midY);
    ctx.lineTo(liveX + 7, midY);
    ctx.moveTo(liveX, midY - 7);
    ctx.lineTo(liveX, midY + 7);
    ctx.stroke();
    ctx.restore();

    // Bottom band: Dual GPU Accumulator telemetry bars (compact status strings prevent collisions < 760px)
    const barY = stageY + stageH + 16;
    const compact = w < 740;
    const halfW = (stageW - 12) * 0.5;

    const drawMeter = (
      x: number,
      title: string,
      valueFrac: number,
      color: string,
      status: string,
      dim: boolean,
    ): void => {
      ctx.save();
      ctx.globalAlpha = dim ? 0.42 : 1;
      roundedRect(ctx, x, barY, halfW, 52, 7);
      ctx.fillStyle = PALETTE.cardDeep;
      ctx.fill();
      ctx.strokeStyle = PALETTE.border;
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.font = `600 ${compact ? 9.5 : 10.5}px ${FONT_MONO}`;
      ctx.fillStyle = color;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(title, x + 10, barY + 8);

      if (w >= 480) {
        ctx.font = `500 ${compact ? 9 : 10}px ${FONT_MONO}`;
        ctx.fillStyle = PALETTE.muted;
        ctx.textAlign = 'right';
        ctx.fillText(status, x + halfW - 10, barY + 8.5);
      }

      const trackX = x + 10;
      const trackY = barY + 30;
      const trackW = halfW - 20;
      roundedRect(ctx, trackX, trackY, trackW, 10, 4);
      ctx.fillStyle = 'rgba(15, 23, 42, 0.95)';
      ctx.fill();

      const fillW = Math.max(4, Math.round(trackW * Math.max(0, Math.min(1, valueFrac))));
      roundedRect(ctx, trackX, trackY, fillW, 10, 4);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.restore();
    };

    const inFlightFrac = this.inFlight
      ? Math.min(1, (this.simTime - this.captureTime) / INFER_LATENCY_SEC)
      : 0;
    const sinceAnchorFrac = Math.min(1, (this.simTime - this.anchorTime) / INFER_CYCLE_SEC);

    drawMeter(
      stageX,
      compact ? 'inFlight (T₀→T₄)' : 'inFlightAccum (T₀ → T₄)',
      inFlightFrac,
      PALETTE.amber,
      this.inFlight
        ? compact
          ? 'tracking flow'
          : 'Worker thinking · tracking flow'
        : compact
          ? 'flushed'
          : 'Idle · flushed on arrival',
      this.mode !== 'dual',
    );
    drawMeter(
      stageX + halfW + 12,
      compact ? 'sinceAnchor (T₄→now)' : 'sinceAnchorAccum (T₄ → now)',
      sinceAnchorFrac,
      PALETTE.emerald,
      this.mode === 'dual'
        ? compact
          ? '1-hop project'
          : '1-hop project from anchor'
        : compact
          ? 'unused'
          : 'Not used in this mode',
      this.mode !== 'dual',
    );

    ctx.restore();
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.abortController.abort();
    if (this.rafId !== null) cancelAnimationFrame(this.rafId);
    this.resizeObserver?.disconnect();
    this.intersectionObserver?.disconnect();
    this.root.remove();
  }
}
