export type VitSizeOption = 224 | 252 | 392 | 518;
export type PrecisionOption = 'fp16' | 'fp32';

interface VitSpec {
  size: VitSizeOption;
  grid: number; // size / 14
  patches: number; // grid * grid
  attnPairs: number; // patches * patches
  linearMult: number; // patches / 256
  attnMult: number; // attnPairs / 65536
  estMsFp16: number;
  estMsFp32: number;
  tone: 'ok' | 'amber' | 'warn';
}

const VIT_SPECS: readonly VitSpec[] = [
  { size: 224, grid: 16, patches: 256, attnPairs: 65_536, linearMult: 1.0, attnMult: 1.0, estMsFp16: 12, estMsFp32: 21, tone: 'ok' },
  { size: 252, grid: 18, patches: 324, attnPairs: 104_976, linearMult: 1.27, attnMult: 1.6, estMsFp16: 17, estMsFp32: 30, tone: 'ok' },
  { size: 392, grid: 28, patches: 784, attnPairs: 614_656, linearMult: 3.06, attnMult: 9.4, estMsFp16: 47, estMsFp32: 82, tone: 'amber' },
  { size: 518, grid: 37, patches: 1_369, attnPairs: 1_874_161, linearMult: 5.35, attnMult: 28.6, estMsFp16: 82, estMsFp32: 145, tone: 'warn' },
];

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
const DESKTOP_CSS_HEIGHT = 276;
const COMPACT_CSS_HEIGHT = 472;
const COMPACT_BREAKPOINT = 640;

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
 * Interactive Vision Transformer Patch Grid + NCHW Tensor Memory Inspector:
 * Teaches non-AI engineers how an image becomes a [1, 3, H, W] float tensor,
 * how a ViT slices it into 14x14 patches, why self-attention scales as O(N^2),
 * and how FP16 halves activation/weight VRAM traffic compared to FP32.
 */
export class SimVitPatch {
  private readonly root: HTMLDivElement;
  private readonly canvasWrap: HTMLDivElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly captionEl: HTMLParagraphElement;
  private readonly sizeBtns = new Map<VitSizeOption, HTMLButtonElement>();
  private readonly precBtns = new Map<PrecisionOption, HTMLButtonElement>();
  private readonly abortController = new AbortController();
  private readonly resizeObserver: ResizeObserver | null;

  private size: VitSizeOption = 252;
  private precision: PrecisionOption = 'fp16';
  private focusNorm = { x: 0.44, y: 0.42 }; // Normalized query patch position inside grid
  private gridBox = { x: 20, y: 36, size: 196 };
  private cssWidth = 820;
  private cssHeight = DESKTOP_CSS_HEIGHT;
  private dpr = 1;
  private destroyed = false;

  constructor(container: HTMLElement) {
    this.root = document.createElement('div');
    this.root.className = 'sim-card sim-vit-patch';

    const controls = document.createElement('div');
    controls.className = 'sim-controls';

    const sizeGroup = document.createElement('div');
    sizeGroup.className = 'sim-btn-group';
    sizeGroup.setAttribute('role', 'tablist');
    sizeGroup.setAttribute('aria-label', 'Vision Transformer input resolution');

    for (const s of VIT_SPECS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sim-btn';
      btn.textContent = `${s.size}px (${s.grid}×${s.grid})`;
      btn.dataset.tone = s.tone;
      btn.setAttribute('role', 'tab');
      btn.addEventListener(
        'click',
        () => {
          this.size = s.size;
          this.syncControls();
          this.render();
        },
        { signal: this.abortController.signal },
      );
      this.sizeBtns.set(s.size, btn);
      sizeGroup.appendChild(btn);
    }

    const precGroup = document.createElement('div');
    precGroup.className = 'sim-btn-group';
    const precs: ReadonlyArray<{ id: PrecisionOption; label: string; tone: 'ok' | 'amber' }> = [
      { id: 'fp16', label: 'FP16 weights (2 B)', tone: 'ok' },
      { id: 'fp32', label: 'FP32 weights (4 B)', tone: 'amber' },
    ];
    for (const p of precs) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sim-btn';
      btn.textContent = p.label;
      btn.dataset.tone = p.tone;
      btn.addEventListener(
        'click',
        () => {
          this.precision = p.id;
          this.syncControls();
          this.render();
        },
        { signal: this.abortController.signal },
      );
      this.precBtns.set(p.id, btn);
      precGroup.appendChild(btn);
    }

    controls.append(sizeGroup, precGroup);
    this.root.appendChild(controls);

    this.canvasWrap = document.createElement('div');
    this.canvasWrap.className = 'sim-canvas-wrap';
    this.canvas = document.createElement('canvas');
    this.canvas.className = 'sim-canvas';
    this.canvas.style.cursor = 'crosshair';
    this.canvas.setAttribute(
      'aria-label',
      'Interactive Vision Transformer 14x14 patch grid, self-attention web, and NCHW tensor memory breakdown',
    );
    this.canvasWrap.appendChild(this.canvas);
    this.root.appendChild(this.canvasWrap);

    const ctx = this.canvas.getContext('2d');
    if (!ctx) throw new Error('SimVitPatch: failed to create 2D context');
    this.ctx = ctx;

    this.captionEl = document.createElement('p');
    this.captionEl.className = 'sim-caption';
    this.root.appendChild(this.captionEl);

    container.appendChild(this.root);

    const updateHover = (ev: PointerEvent): void => {
      const rect = this.canvas.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      const y = ev.clientY - rect.top;
      const g = this.gridBox;
      if (x >= g.x && x <= g.x + g.size && y >= g.y && y <= g.y + g.size) {
        this.focusNorm = {
          x: Math.max(0.01, Math.min(0.99, (x - g.x) / g.size)),
          y: Math.max(0.01, Math.min(0.99, (y - g.y) / g.size)),
        };
        this.render();
      }
    };
    this.canvas.addEventListener('pointermove', updateHover, { signal: this.abortController.signal });
    this.canvas.addEventListener('pointerdown', updateHover, { signal: this.abortController.signal });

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

  private getSpec(): VitSpec {
    return VIT_SPECS.find((s) => s.size === this.size) ?? VIT_SPECS[1];
  }

  private measureAndResize(): void {
    const rect = this.canvasWrap.getBoundingClientRect();
    const width = Math.max(320, Math.round(rect.width || 820));
    this.cssWidth = width;
    this.cssHeight = width < COMPACT_BREAKPOINT ? COMPACT_CSS_HEIGHT : DESKTOP_CSS_HEIGHT;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.round(width * this.dpr);
    this.canvas.height = Math.round(this.cssHeight * this.dpr);
    this.canvas.style.height = `${this.cssHeight}px`;
  }

  private syncControls(): void {
    for (const [sz, btn] of this.sizeBtns) {
      const active = sz === this.size;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', String(active));
    }
    for (const [pr, btn] of this.precBtns) {
      const active = pr === this.precision;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-pressed', String(active));
    }

    const spec = this.getSpec();
    // Kinoform feeds FP32 NCHW input tensors (4 B/float) while model weights run in FP16 or FP32.
    const inputMB = (3 * spec.size * spec.size * 4) / 1_000_000;
    const weightMB = this.precision === 'fp16' ? 49.6 : 99.2;
    const estMs = this.precision === 'fp16' ? spec.estMsFp16 : spec.estMsFp32;
    this.captionEl.innerHTML =
      `<strong>${spec.size}×${spec.size} (${spec.patches.toLocaleString()} patches)</strong>: hover the grid to inspect all-to-all self-attention (<strong>${spec.attnPairs.toLocaleString()}</strong> pairs = <strong>${spec.attnMult.toFixed(1)}×</strong> vs 224px). FP32 input tensor <code>[1, 3, ${spec.size}, ${spec.size}]</code> = <strong>${inputMB.toFixed(2)} MB</strong>; <strong>${this.precision.toUpperCase()}</strong> weights ≈ <strong>${weightMB.toFixed(0)} MB</strong> (~${estMs} ms).`;
  }

  private render(): void {
    const ctx = this.ctx;
    ctx.save();
    ctx.scale(this.dpr, this.dpr);

    const w = this.cssWidth;
    const h = this.cssHeight;
    ctx.fillStyle = PALETTE.bg;
    ctx.fillRect(0, 0, w, h);

    const spec = this.getSpec();
    const compact = w < COMPACT_BREAKPOINT;
    const padX = Math.max(14, Math.min(24, w * 0.03));

    // Panel 1: square 14x14 patch grid + self-attention web
    const gridSize = compact ? Math.min(182, w - padX * 2) : 200;
    const gx = compact ? Math.round((w - gridSize) * 0.5) : padX;
    const gy = 38;
    this.gridBox = { x: gx, y: gy, size: gridSize };

    ctx.font = `500 ${compact ? 9 : 10}px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.muted;
    ctx.textAlign = compact ? 'center' : 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(
      compact
        ? `1. PATCH GRID (${spec.grid}×${spec.grid} = ${spec.patches.toLocaleString()} TOKENS) · TAP`
        : `1. 14×14 PATCH GRID (${spec.grid}×${spec.grid} = ${spec.patches.toLocaleString()} TOKENS) · HOVER`,
      compact ? w * 0.5 : gx,
      14,
    );

    // Subtle silhouette subject behind grid so it looks like a real video frame being tokenized
    roundedRect(ctx, gx, gy, gridSize, gridSize, 6);
    ctx.fillStyle = PALETTE.cardDeep;
    ctx.fill();
    ctx.save();
    ctx.clip();

    // Soft radial optical target silhouette
    const subX = gx + gridSize * 0.52;
    const subY = gy + gridSize * 0.48;
    const grad = ctx.createRadialGradient(subX, subY, 4, subX, subY, gridSize * 0.42);
    grad.addColorStop(0, 'rgba(56, 189, 248, 0.28)');
    grad.addColorStop(0.55, 'rgba(167, 139, 250, 0.14)');
    grad.addColorStop(1, 'rgba(7, 8, 12, 0)');
    ctx.fillStyle = grad;
    ctx.fillRect(gx, gy, gridSize, gridSize);

    // Draw patch grid lines
    const cell = gridSize / spec.grid;
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
    ctx.lineWidth = 0.75;
    for (let i = 1; i < spec.grid; i++) {
      const p = gx + i * cell;
      ctx.beginPath();
      ctx.moveTo(p, gy);
      ctx.lineTo(p, gy + gridSize);
      ctx.stroke();

      const py = gy + i * cell;
      ctx.beginPath();
      ctx.moveTo(gx, py);
      ctx.lineTo(gx + gridSize, py);
      ctx.stroke();
    }

    // Active query patch under pointer
    const qCol = Math.min(spec.grid - 1, Math.floor(this.focusNorm.x * spec.grid));
    const qRow = Math.min(spec.grid - 1, Math.floor(this.focusNorm.y * spec.grid));
    const qCx = gx + (qCol + 0.5) * cell;
    const qCy = gy + (qRow + 0.5) * cell;

    // Fan self-attention rays from query patch to evenly strided peer patches across entire image
    const stride = spec.grid <= 18 ? 2 : 3;
    const rayColor =
      spec.tone === 'ok'
        ? 'rgba(56, 189, 248, 0.24)'
        : spec.tone === 'amber'
          ? 'rgba(251, 191, 36, 0.22)'
          : 'rgba(251, 113, 133, 0.20)';

    ctx.strokeStyle = rayColor;
    ctx.lineWidth = 0.85;
    for (let r = 0; r < spec.grid; r += stride) {
      for (let c = 0; c < spec.grid; c += stride) {
        if (r === qRow && c === qCol) continue;
        const tx = gx + (c + 0.5) * cell;
        const ty = gy + (r + 0.5) * cell;
        ctx.beginPath();
        ctx.moveTo(qCx, qCy);
        ctx.lineTo(tx, ty);
        ctx.stroke();
      }
    }

    // Highlight query patch cell brightly
    ctx.fillStyle = 'rgba(56, 189, 248, 0.45)';
    ctx.fillRect(gx + qCol * cell + 0.5, gy + qRow * cell + 0.5, cell - 1, cell - 1);
    ctx.strokeStyle = PALETTE.textBright;
    ctx.lineWidth = 1.4;
    ctx.strokeRect(gx + qCol * cell + 0.5, gy + qRow * cell + 0.5, cell - 1, cell - 1);
    ctx.restore();

    // Outer frame border
    roundedRect(ctx, gx, gy, gridSize, gridSize, 6);
    ctx.strokeStyle = PALETTE.border;
    ctx.lineWidth = 1;
    ctx.stroke();

    // Query token index label below grid
    const tokenIdx = qRow * spec.grid + qCol;
    ctx.font = `500 9.5px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.cyan;
    ctx.textAlign = compact ? 'center' : 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(
      `Token #${tokenIdx} → attends to ${spec.patches.toLocaleString()} tokens`,
      compact ? w * 0.5 : gx,
      gy + gridSize + 9,
    );

    // --- PANEL 2: NCHW Memory Layout + O(N) vs O(N^2) Scaling ---
    // Stack below grid on narrow viewports (< 640px) so labels never collide or clip.
    const rx = compact ? padX : gx + gridSize + 24;
    const rw = Math.max(240, w - padX - rx);
    const panel2TitleY = compact ? gy + gridSize + 30 : 14;
    const memY = compact ? panel2TitleY + 18 : 38;
    const memH = 92;

    ctx.font = `500 ${compact ? 9 : 10}px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.muted;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(
      compact ? '2. NCHW TENSOR & O(N²) COMPUTE CLIFF' : '2. NCHW PLANAR TENSOR & O(N²) COMPUTE CLIFF',
      rx,
      panel2TitleY,
    );

    // Card A: Planar NCHW [1, 3, H, W] (FP32 input) + Weight precision
    roundedRect(ctx, rx, memY, rw, memH, 7);
    ctx.fillStyle = PALETTE.cardDeep;
    ctx.fill();
    ctx.strokeStyle = PALETTE.border;
    ctx.lineWidth = 1;
    ctx.stroke();

    const inputMB = (3 * spec.size * spec.size * 4) / 1_000_000;
    const tightCard = rw < 380;

    ctx.save();
    roundedRect(ctx, rx + 1, memY + 1, rw - 2, memH - 2, 6);
    ctx.clip();

    ctx.font = `600 ${tightCard ? 9.5 : 10.5}px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.textBright;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(`NCHW [1,3,${spec.size},${spec.size}] FP32`, rx + 10, memY + 10);

    ctx.font = `600 ${tightCard ? 9.5 : 10.5}px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.cyan;
    ctx.textAlign = 'right';
    ctx.fillText(`${inputMB.toFixed(2)} MB`, rx + rw - 10, memY + 10);

    // Three planar channel blocks: [ RRR... ] [ GGG... ] [ BBB... ]
    const stripX = rx + 10;
    const stripY = memY + 32;
    const stripW = rw - 20;
    const planeGap = 4;
    const planeW = (stripW - planeGap * 2) / 3;
    const planes: ReadonlyArray<[string, string, string]> = [
      ['R plane', 'rgba(251, 113, 133, 0.24)', PALETTE.crimson],
      ['G plane', 'rgba(52, 211, 153, 0.22)', PALETTE.emerald],
      ['B plane', 'rgba(56, 189, 248, 0.24)', PALETTE.cyan],
    ];
    for (let i = 0; i < 3; i++) {
      const [lbl, fill, stroke] = planes[i];
      const px = stripX + i * (planeW + planeGap);
      roundedRect(ctx, px, stripY, planeW, 24, 4);
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.font = `600 ${tightCard ? 8.5 : 9.5}px ${FONT_MONO}`;
      ctx.fillStyle = stroke;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(lbl, px + planeW * 0.5, stripY + 12.5);
    }

    ctx.font = `500 ${tightCard ? 8.5 : 9.5}px ${FONT_MONO}`;
    ctx.fillStyle = this.precision === 'fp16' ? PALETTE.emerald : PALETTE.amber;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(
      this.precision === 'fp16'
        ? 'Weights: ~50 MB FP16 (2× less VRAM traffic)'
        : 'Weights: ~99 MB FP32 (2× VRAM traffic vs FP16)',
      rx + 10,
      memY + 66,
    );
    ctx.restore();

    // Card B: O(N) Linear MLP vs O(N^2) Self-Attention scaling bars
    const scY = memY + memH + 12;
    const scH = 102;
    roundedRect(ctx, rx, scY, rw, scH, 7);
    ctx.fillStyle = PALETTE.cardDeep;
    ctx.fill();
    ctx.strokeStyle = PALETTE.border;
    ctx.lineWidth = 1;
    ctx.stroke();

    const estMs = this.precision === 'fp16' ? spec.estMsFp16 : spec.estMsFp32;
    const precScale = this.precision === 'fp16' ? 1.0 : 1.75;
    const attnBarMax = 28.6 * 1.75;

    const drawScaleRow = (
      y: number,
      label: string,
      barVal: number,
      maxVal: number,
      color: string,
      rightText: string,
    ): void => {
      ctx.font = `500 ${tightCard ? 9 : 10}px ${FONT_MONO}`;
      ctx.fillStyle = PALETTE.text;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(label, rx + 10, y);

      ctx.font = `600 ${tightCard ? 9 : 10}px ${FONT_MONO}`;
      ctx.fillStyle = color;
      ctx.textAlign = 'right';
      ctx.fillText(rightText, rx + rw - 10, y);

      const barY = y + 16;
      const barW = rw - 20;
      roundedRect(ctx, rx + 10, barY, barW, 11, 4);
      ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
      ctx.fill();

      const fillW = Math.max(8, Math.round(barW * Math.min(1, barVal / maxVal)));
      roundedRect(ctx, rx + 10, barY, fillW, 11, 4);
      ctx.fillStyle = color;
      ctx.fill();
    };

    ctx.save();
    roundedRect(ctx, rx + 1, scY + 1, rw - 2, scH - 2, 6);
    ctx.clip();
    drawScaleRow(
      scY + 12,
      tightCard ? 'MLP · O(N)' : 'MLP / Projection · O(N)',
      spec.linearMult,
      28.6,
      PALETTE.cyan,
      `${spec.linearMult.toFixed(1)}× (${spec.patches} tok)`,
    );
    drawScaleRow(
      scY + 55,
      tightCard ? 'Attention · O(N²)' : 'Self-Attention · O(N²)',
      spec.attnMult * precScale,
      attnBarMax,
      spec.tone === 'ok' ? PALETTE.emerald : spec.tone === 'amber' ? PALETTE.amber : PALETTE.crimson,
      `${spec.attnMult.toFixed(1)}× (~${estMs} ms)`,
    );
    ctx.restore();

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
