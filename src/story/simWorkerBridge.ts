export type BridgeMode = 'clone' | 'transfer' | 'sab' | 'offscreen';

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
  violet: '#a78bfa',
} as const;

const FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace";
const CANVAS_CSS_HEIGHT = 248;

interface BridgeSpec {
  mode: BridgeMode;
  label: string;
  tone: 'warn' | 'ok' | 'amber';
  copyCost: string;
  mainBlockMs: string;
  headerReq: string;
  accent: string;
  caption: string;
}

const BRIDGE_SPECS: readonly BridgeSpec[] = [
  {
    mode: 'clone',
    label: '1. Structured Clone',
    tone: 'warn',
    copyCost: '8.29 MB copied / frame',
    mainBlockMs: '~4–9 ms main-thread spike',
    headerReq: 'None',
    accent: PALETTE.crimson,
    caption:
      '<strong>postMessage(buffer)</strong> deep-copies all 8.3 MB onto a second heap every frame — burning memory bandwidth and triggering GC pauses on the main thread.',
  },
  {
    mode: 'transfer',
    label: '2. Transferable [buf]',
    tone: 'ok',
    copyCost: '0 bytes copied (O(1) pointer)',
    mainBlockMs: '<0.05 ms handoff',
    headerReq: 'None',
    accent: PALETTE.emerald,
    caption:
      '<strong>postMessage(frame, [frame])</strong> hands ownership of an ArrayBuffer, ImageBitmap, or VideoFrame in O(1) time. Sender is detached immediately (byteLength = 0).',
  },
  {
    mode: 'sab',
    label: '3. SharedArrayBuffer',
    tone: 'amber',
    copyCost: '0 bytes · shared ring',
    mainBlockMs: 'Lock-free Atomics',
    headerReq: 'COOP + COEP required',
    accent: PALETTE.amber,
    caption:
      '<strong>SharedArrayBuffer + WASM pthreads</strong> gives true shared memory across threads — but browsers block it unless the server sends COOP & COEP headers.',
  },
  {
    mode: 'offscreen',
    label: '4. OffscreenCanvas',
    tone: 'ok',
    copyCost: '0 bytes · Worker owns GPU',
    mainBlockMs: '0 ms render on main thread',
    headerReq: 'None',
    accent: PALETTE.cyan,
    caption:
      '<strong>transferControlToOffscreen()</strong> moves the entire render loop & WebGPU device into a Worker — UI stays silky even if main JS stalls (note: GPUDevices still cannot share textures across threads).',
  },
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

export class SimWorkerBridge {
  private readonly root: HTMLDivElement;
  private readonly canvasWrap: HTMLDivElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly captionEl: HTMLParagraphElement;
  private readonly buttons = new Map<BridgeMode, HTMLButtonElement>();
  private readonly abortController = new AbortController();
  private readonly resizeObserver: ResizeObserver | null;
  private readonly intersectionObserver: IntersectionObserver | null;

  private mode: BridgeMode = 'clone';
  private cssWidth = 820;
  private readonly cssHeight = CANVAS_CSS_HEIGHT;
  private dpr = 1;
  private phase = 0;
  private lastTs = 0;
  private rafId: number | null = null;
  private isVisible = true;
  private destroyed = false;

  constructor(container: HTMLElement) {
    this.root = document.createElement('div');
    this.root.className = 'sim-card sim-worker-bridge';

    const controls = document.createElement('div');
    controls.className = 'sim-controls';

    const btnGroup = document.createElement('div');
    btnGroup.className = 'sim-btn-group';
    btnGroup.setAttribute('role', 'tablist');
    btnGroup.setAttribute('aria-label', 'Cross-thread data transfer strategy');

    for (const spec of BRIDGE_SPECS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sim-btn';
      btn.textContent = spec.label;
      btn.dataset.tone = spec.tone;
      btn.setAttribute('role', 'tab');
      btn.addEventListener(
        'click',
        () => this.setMode(spec.mode),
        { signal: this.abortController.signal },
      );
      this.buttons.set(spec.mode, btn);
      btnGroup.appendChild(btn);
    }

    const isoBadge = document.createElement('span');
    const isIso = typeof self !== 'undefined' && Boolean(self.crossOriginIsolated);
    isoBadge.className = `story-probe-badge ${isIso ? 'is-ok' : 'is-no'}`;
    isoBadge.textContent = `This page: crossOriginIsolated = ${String(isIso)}`;

    controls.append(btnGroup, isoBadge);
    this.root.appendChild(controls);

    this.canvasWrap = document.createElement('div');
    this.canvasWrap.className = 'sim-canvas-wrap';
    this.canvas = document.createElement('canvas');
    this.canvas.className = 'sim-canvas';
    this.canvas.setAttribute(
      'aria-label',
      'Interactive comparison of browser Web Worker thread handoff patterns',
    );
    this.canvasWrap.appendChild(this.canvas);
    this.root.appendChild(this.canvasWrap);

    const ctx = this.canvas.getContext('2d');
    if (!ctx) throw new Error('SimWorkerBridge: failed to create 2D context');
    this.ctx = ctx;

    this.captionEl = document.createElement('p');
    this.captionEl.className = 'sim-caption';
    this.root.appendChild(this.captionEl);

    container.appendChild(this.root);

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
          this.isVisible = entries[0] ? entries[0].isIntersecting : true;
          this.updateLoop();
        },
        { threshold: 0.05 },
      );
      this.intersectionObserver.observe(this.root);
    } else {
      this.intersectionObserver = null;
    }

    document.addEventListener(
      'visibilitychange',
      () => this.updateLoop(),
      { signal: this.abortController.signal },
    );

    this.syncControls();
    this.measureAndResize();
    this.updateLoop();
  }

  private setMode(next: BridgeMode): void {
    if (this.mode === next) return;
    this.mode = next;
    this.phase = 0;
    this.syncControls();
    this.render();
  }

  private syncControls(): void {
    for (const [m, btn] of this.buttons) {
      const active = m === this.mode;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
    }
    const spec = BRIDGE_SPECS.find((s) => s.mode === this.mode)!;
    this.captionEl.innerHTML = spec.caption;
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

  private updateLoop(): void {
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
    this.phase = (this.phase + dt * 0.55) % 1;
    this.render();
    if (this.isVisible && !document.hidden) {
      this.rafId = requestAnimationFrame((next) => this.tick(next));
    } else {
      this.rafId = null;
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

    const spec = BRIDGE_SPECS.find((s) => s.mode === this.mode)!;
    const compact = w < 580;
    const padX = Math.max(12, Math.min(26, w * 0.03));
    const innerW = w - padX * 2;
    const boxW = compact ? Math.max(118, innerW * 0.36) : Math.min(250, innerW * 0.32);
    const boxH = 128;
    const boxY = 38;
    const leftX = padX;
    const rightX = w - padX - boxW;
    const midLeft = leftX + boxW;
    const midRight = rightX;
    const midY = boxY + boxH * 0.5;

    ctx.font = `500 ${compact ? 9.5 : 10.5}px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.muted;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(
      compact
        ? 'THREAD BOUNDARY — MAIN UI ↔ WEB WORKER'
        : 'BROWSER PROCESS MEMORY BOUNDARY — MAIN UI THREAD ↔ DEDICATED WEB WORKER',
      padX,
      12,
    );

    // Main Thread box
    roundedRect(ctx, leftX, boxY, boxW, boxH, 8);
    ctx.fillStyle = PALETTE.cardDeep;
    ctx.fill();
    ctx.strokeStyle = this.mode === 'clone' ? PALETTE.crimson : PALETTE.border;
    ctx.lineWidth = this.mode === 'clone' ? 1.5 : 1;
    ctx.stroke();

    ctx.font = `600 ${compact ? 10 : 11.5}px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.textBright;
    ctx.fillText(compact ? 'Main Thread' : 'Main Thread (UI + DOM)', leftX + 10, boxY + 12);
    ctx.font = `400 ${compact ? 9 : 10}px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.muted;
    ctx.fillText(compact ? 'DOM · Input' : 'Event loop · Layout · Input', leftX + 10, boxY + 29);

    // Main thread buffer representation
    const bufX = leftX + 10;
    const bufY = boxY + 52;
    const bufW = boxW - 20;
    const bufH = 58;
    roundedRect(ctx, bufX, bufY, bufW, bufH, 6);
    if (this.mode === 'clone') {
      ctx.fillStyle = 'rgba(251, 113, 133, 0.14)';
      ctx.strokeStyle = PALETTE.crimson;
    } else if (this.mode === 'transfer') {
      const detached = this.phase > 0.35;
      ctx.fillStyle = detached ? 'rgba(15, 23, 42, 0.5)' : 'rgba(52, 211, 153, 0.14)';
      ctx.strokeStyle = detached ? 'rgba(148, 163, 184, 0.35)' : PALETTE.emerald;
    } else if (this.mode === 'sab') {
      ctx.fillStyle = 'rgba(251, 191, 36, 0.1)';
      ctx.strokeStyle = PALETTE.amber;
    } else {
      ctx.fillStyle = 'rgba(15, 23, 42, 0.6)';
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.4)';
    }
    ctx.fill();
    ctx.stroke();

    ctx.font = `600 ${compact ? 9.5 : 10.5}px ${FONT_MONO}`;
    ctx.fillStyle = spec.accent;
    ctx.textAlign = 'left';
    if (this.mode === 'clone') {
      ctx.fillText(compact ? 'Buffer (8.3MB)' : 'Original Buffer (8.3 MB)', bufX + 8, bufY + 14);
      ctx.font = `400 ${compact ? 8.5 : 9.5}px ${FONT_MONO}`;
      ctx.fillStyle = PALETTE.muted;
      ctx.fillText(compact ? 'Duplicated -> 16M' : 'Kept + duplicated -> 16.6 MB', bufX + 8, bufY + 33);
    } else if (this.mode === 'transfer') {
      const detached = this.phase > 0.35;
      ctx.fillStyle = detached ? PALETTE.muted : PALETTE.emerald;
      ctx.fillText(
        detached ? (compact ? 'Detached (0 B)' : 'Detached (byteLength: 0)') : compact ? 'Owned (8.3MB)' : 'Owned Handle (8.3 MB)',
        bufX + 8,
        bufY + 14,
      );
      ctx.font = `400 ${compact ? 8.5 : 9.5}px ${FONT_MONO}`;
      ctx.fillStyle = PALETTE.muted;
      ctx.fillText(detached ? (compact ? 'Moved to Worker' : 'Ownership moved to Worker') : 'O(1) handoff', bufX + 8, bufY + 33);
    } else if (this.mode === 'sab') {
      ctx.fillText(compact ? 'Shared View' : 'Shared View (Int32Array)', bufX + 8, bufY + 14);
      ctx.font = `400 ${compact ? 8.5 : 9.5}px ${FONT_MONO}`;
      ctx.fillStyle = PALETTE.muted;
      ctx.fillText('Atomics.store()', bufX + 8, bufY + 33);
    } else {
      ctx.fillText(compact ? '<canvas> shell' : '<canvas> placeholder', bufX + 8, bufY + 14);
      ctx.font = `400 ${compact ? 8.5 : 9.5}px ${FONT_MONO}`;
      ctx.fillStyle = PALETTE.muted;
      ctx.fillText(compact ? 'Transferred 1×' : 'Control transferred once', bufX + 8, bufY + 33);
    }

    // Worker Thread box
    roundedRect(ctx, rightX, boxY, boxW, boxH, 8);
    ctx.fillStyle = PALETTE.cardDeep;
    ctx.fill();
    ctx.strokeStyle = spec.accent;
    ctx.lineWidth = 1.2;
    ctx.stroke();

    ctx.font = `600 ${compact ? 10 : 11.5}px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.textBright;
    ctx.fillText(compact ? 'Web Worker' : 'Dedicated Web Worker', rightX + 10, boxY + 12);
    ctx.font = `400 ${compact ? 9 : 10}px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.muted;
    ctx.fillText(compact ? 'Own GPUDevice' : 'Own event loop · Own GPUDevice', rightX + 10, boxY + 29);

    const wBufX = rightX + 10;
    roundedRect(ctx, wBufX, bufY, bufW, bufH, 6);
    ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
    ctx.fill();
    ctx.strokeStyle = spec.accent;
    ctx.stroke();

    ctx.font = `600 ${compact ? 9.5 : 10.5}px ${FONT_MONO}`;
    ctx.fillStyle = spec.accent;
    if (this.mode === 'clone') {
      ctx.fillText(compact ? 'Copy (8.3MB)' : 'Cloned Copy (8.3 MB)', wBufX + 8, bufY + 14);
      ctx.font = `400 ${compact ? 8.5 : 9.5}px ${FONT_MONO}`;
      ctx.fillStyle = PALETTE.muted;
      ctx.fillText(compact ? 'Copied per msg' : 'Allocated & copied per msg', wBufX + 8, bufY + 33);
    } else if (this.mode === 'transfer') {
      const arrived = this.phase > 0.65;
      ctx.fillText(arrived ? (compact ? 'Same (8.3MB)' : 'Same Memory (8.3 MB)') : 'Waiting…', wBufX + 8, bufY + 14);
      ctx.font = `400 ${compact ? 8.5 : 9.5}px ${FONT_MONO}`;
      ctx.fillStyle = PALETTE.muted;
      ctx.fillText(compact ? '0 B duplicated' : 'Zero bytes duplicated', wBufX + 8, bufY + 33);
    } else if (this.mode === 'sab') {
      ctx.fillText(compact ? 'Shared RAM' : 'Same SharedArrayBuffer', wBufX + 8, bufY + 14);
      ctx.font = `400 ${compact ? 8.5 : 9.5}px ${FONT_MONO}`;
      ctx.fillStyle = PALETTE.muted;
      ctx.fillText(compact ? 'WASM pthreads' : 'Atomics.wait() / WASM threads', wBufX + 8, bufY + 33);
    } else {
      ctx.fillText(compact ? 'Offscreen GPU' : 'OffscreenCanvas + WebGPU', wBufX + 8, bufY + 14);
      ctx.font = `400 ${compact ? 8.5 : 9.5}px ${FONT_MONO}`;
      ctx.fillStyle = PALETTE.muted;
      ctx.fillText(compact ? 'Direct present' : 'Presents directly to compositor', wBufX + 8, bufY + 33);
    }

    // Center channel animation
    const chanLeft = midLeft + 10;
    const chanRight = midRight - 10;
    ctx.strokeStyle = spec.accent;
    ctx.lineWidth = this.mode === 'clone' ? 4 : 2;
    if (this.mode === 'sab') {
      // Shared memory block sitting across the boundary
      const sW = Math.min(130, chanRight - chanLeft - 8);
      const sX = (chanLeft + chanRight - sW) * 0.5;
      roundedRect(ctx, sX, midY - 22, sW, 44, 6);
      ctx.fillStyle = 'rgba(251, 191, 36, 0.16)';
      ctx.fill();
      ctx.stroke();
      ctx.font = `600 10px ${FONT_MONO}`;
      ctx.fillStyle = PALETTE.amber;
      ctx.textAlign = 'center';
      ctx.fillText('Shared RAM', sX + sW * 0.5, midY - 10);
      ctx.font = `400 9px ${FONT_MONO}`;
      ctx.fillStyle = PALETTE.muted;
      ctx.fillText('COOP + COEP', sX + sW * 0.5, midY + 5);
    } else {
      ctx.beginPath();
      ctx.moveTo(chanLeft, midY);
      ctx.lineTo(chanRight, midY);
      ctx.stroke();

      // Animated packet(s)
      if (this.mode === 'clone') {
        // Heavy burst of 4 crimson byte-chunks dragging across
        for (let i = 0; i < 4; i++) {
          const p = (this.phase + i * 0.22) % 1;
          const px = chanLeft + p * (chanRight - chanLeft);
          ctx.fillStyle = PALETTE.crimson;
          roundedRect(ctx, px - 9, midY - 7, 18, 14, 3);
          ctx.fill();
        }
      } else if (this.mode === 'transfer') {
        // Single tiny pointer tag zipping across cleanly
        const px = chanLeft + this.phase * (chanRight - chanLeft);
        ctx.fillStyle = PALETTE.emerald;
        ctx.beginPath();
        ctx.arc(px, midY, 6, 0, Math.PI * 2);
        ctx.fill();
      } else {
        // Steady thin control messages only
        const px = chanLeft + this.phase * (chanRight - chanLeft);
        ctx.fillStyle = PALETTE.cyan;
        ctx.beginPath();
        ctx.arc(px, midY, 4.5, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.font = `600 9.5px ${FONT_MONO}`;
      ctx.fillStyle = spec.accent;
      ctx.textAlign = 'center';
      ctx.fillText(
        this.mode === 'clone'
          ? 'memcpy 8.3 MB'
          : this.mode === 'transfer'
            ? 'ptr handoff (0 B)'
            : 'tiny input msgs only',
        (chanLeft + chanRight) * 0.5,
        midY - 22,
      );
    }

    // Bottom 3-stat strip (abbreviate cleanly on narrow viewports so stats never overflow boxes)
    const statY = boxY + boxH + 16;
    const statGap = compact ? 6 : 10;
    const statW = (innerW - statGap * 2) / 3;
    const shortCopy =
      this.mode === 'clone' ? '8.3 MB copy' : this.mode === 'transfer' ? '0 B (O(1))' : '0 B shared';
    const shortImpact =
      this.mode === 'clone'
        ? '~4–9ms stall'
        : this.mode === 'transfer'
          ? '<0.05ms'
          : this.mode === 'sab'
            ? 'Atomics'
            : '0ms UI';
    const shortHdr = this.mode === 'sab' ? 'COOP+COEP' : 'None';
    const stats: ReadonlyArray<[string, string, string]> = [
      ['COPY COST', compact ? shortCopy : spec.copyCost, spec.accent],
      [compact ? 'MAIN THREAD' : 'MAIN THREAD IMPACT', compact ? shortImpact : spec.mainBlockMs, PALETTE.textBright],
      ['HTTP HEADERS', compact ? shortHdr : spec.headerReq, this.mode === 'sab' ? PALETTE.amber : PALETTE.emerald],
    ];
    for (let i = 0; i < stats.length; i++) {
      const [k, v, col] = stats[i];
      const sx = padX + i * (statW + statGap);
      roundedRect(ctx, sx, statY, statW, 48, 6);
      ctx.fillStyle = PALETTE.cardDeep;
      ctx.fill();
      ctx.strokeStyle = PALETTE.border;
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.font = `500 ${compact ? 8.5 : 9.5}px ${FONT_MONO}`;
      ctx.fillStyle = PALETTE.muted;
      ctx.textAlign = 'left';
      ctx.fillText(k, sx + 8, statY + 8);

      ctx.font = `600 ${compact ? 9.5 : 11}px ${FONT_MONO}`;
      ctx.fillStyle = col;
      ctx.fillText(v, sx + 8, statY + 25);
    }

    void h;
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
