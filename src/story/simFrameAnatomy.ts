export type AnatomyTab = 'gop' | 'yuv';
export type GopOrder = 'pts' | 'dts';
export type ColorRangeMode = 'correct' | 'mismatched';

interface GopFrame {
  pts: number;
  dts: number;
  kind: 'I' | 'P' | 'B';
  kb: number;
  refs: readonly number[]; // PTS indices directly referenced
}

const GOP_FRAMES: readonly GopFrame[] = [
  { pts: 0, dts: 0, kind: 'I', kb: 142, refs: [] },
  { pts: 1, dts: 2, kind: 'B', kb: 6, refs: [0, 3] },
  { pts: 2, dts: 3, kind: 'B', kb: 7, refs: [0, 3] },
  { pts: 3, dts: 1, kind: 'P', kb: 19, refs: [0] },
  { pts: 4, dts: 5, kind: 'B', kb: 6, refs: [3, 6] },
  { pts: 5, dts: 6, kind: 'B', kb: 8, refs: [3, 6] },
  { pts: 6, dts: 4, kind: 'P', kb: 21, refs: [3] },
  { pts: 7, dts: 8, kind: 'B', kb: 7, refs: [6, 9] },
  { pts: 8, dts: 9, kind: 'B', kb: 6, refs: [6, 9] },
  { pts: 9, dts: 7, kind: 'P', kb: 18, refs: [6] },
];

const PALETTE = {
  bg: '#07080c',
  card: '#0f172a',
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
const CANVAS_CSS_HEIGHT = 276;

function kindColor(kind: 'I' | 'P' | 'B'): string {
  if (kind === 'I') return PALETTE.emerald;
  if (kind === 'P') return PALETTE.cyan;
  return PALETTE.amber;
}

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

/** Computes all ancestor PTS indices required to decode targetPts (sorted in decode order). */
function getDecodeChain(targetPts: number): number[] {
  const visited = new Set<number>();
  const stack = [targetPts];
  while (stack.length > 0) {
    const cur = stack.pop()!;
    if (visited.has(cur)) continue;
    visited.add(cur);
    const frame = GOP_FRAMES[cur];
    if (!frame) continue;
    for (const ref of frame.refs) {
      if (!visited.has(ref)) stack.push(ref);
    }
  }
  return Array.from(visited).sort((a, b) => GOP_FRAMES[a].dts - GOP_FRAMES[b].dts);
}

interface YuvTextures {
  rgbClean: HTMLCanvasElement;
  rgbMismatched: HTMLCanvasElement;
  yPlane: HTMLCanvasElement;
  uPlane: HTMLCanvasElement;
  vPlane: HTMLCanvasElement;
}

/**
 * Generates a crisp procedural optical calibration plate once and decomposes it
 * into true BT.709 Y (full res), U (4:2:0 subsampled), V (4:2:0 subsampled),
 * plus a Limited-range (16..235) misinterpreted-as-Full comparison plate.
 */
function buildYuvTestTextures(): YuvTextures {
  const w = 160;
  const h = 104;

  const makeCanvas = (): HTMLCanvasElement => {
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    return c;
  };

  const src = makeCanvas();
  const sctx = src.getContext('2d')!;

  // True obsidian background so limited-range lifted blacks are unmistakably visible
  sctx.fillStyle = '#05060a';
  sctx.fillRect(0, 0, w, h);

  // Subtle dark slate calibration grid
  sctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
  sctx.lineWidth = 1;
  for (let x = 16; x < w; x += 16) {
    sctx.beginPath();
    sctx.moveTo(x + 0.5, 0);
    sctx.lineTo(x + 0.5, h);
    sctx.stroke();
  }
  for (let y = 16; y < h; y += 16) {
    sctx.beginPath();
    sctx.moveTo(0, y + 0.5);
    sctx.lineTo(w, y + 0.5);
    sctx.stroke();
  }

  // Color bars along bottom strip (cyan, emerald, amber, crimson, white)
  const bars = ['#38bdf8', '#34d399', '#fbbf24', '#fb7185', '#f8fafc'];
  const barW = Math.floor((w - 20) / bars.length);
  for (let i = 0; i < bars.length; i++) {
    sctx.fillStyle = bars[i];
    sctx.fillRect(10 + i * barW, h - 22, barW - 3, 13);
  }

  // Concentric Fresnel-like luminous target rings on left
  const cx = 48;
  const cy = 44;
  const ringColors = ['#38bdf8', '#f8fafc', '#fb7185', '#fbbf24'];
  for (let i = 0; i < 4; i++) {
    sctx.beginPath();
    sctx.arc(cx, cy, 8 + i * 7.5, 0, Math.PI * 2);
    sctx.strokeStyle = ringColors[i];
    sctx.lineWidth = 2.4;
    sctx.stroke();
  }
  sctx.beginPath();
  sctx.arc(cx, cy, 3.2, 0, Math.PI * 2);
  sctx.fillStyle = '#ffffff';
  sctx.fill();

  // Sharp fine diagonal & text target on right (shows sharp Y vs coarse 4:2:0 chroma)
  sctx.fillStyle = '#fb7185';
  sctx.fillRect(92, 16, 56, 22);
  sctx.fillStyle = '#07080c';
  sctx.font = `700 13px ${FONT_MONO}`;
  sctx.textAlign = 'center';
  sctx.textBaseline = 'middle';
  sctx.fillText('NV12', 120, 27);

  // Fine cyan/amber stripes to expose 2x2 chroma subsampling
  for (let i = 0; i < 14; i++) {
    sctx.fillStyle = i % 2 === 0 ? '#38bdf8' : '#fbbf24';
    sctx.fillRect(92 + i * 4, 46, 2, 24);
  }

  const srcImg = sctx.getImageData(0, 0, w, h);
  const d = srcImg.data;

  const rgbClean = src;
  const rgbMismatched = makeCanvas();
  const yPlane = makeCanvas();
  const uPlane = makeCanvas();
  const vPlane = makeCanvas();

  const mmCtx = rgbMismatched.getContext('2d')!;
  const yCtx = yPlane.getContext('2d')!;
  const uCtx = uPlane.getContext('2d')!;
  const vCtx = vPlane.getContext('2d')!;

  const mmImg = mmCtx.createImageData(w, h);
  const yImg = yCtx.createImageData(w, h);
  const uImg = uCtx.createImageData(w, h);
  const vImg = vCtx.createImageData(w, h);

  // Precompute 4:2:0 (2x2 block averaged) chroma — exaggerated to 4x4 on small thumbnail so the subsampling grid is clearly readable
  const block = 4;
  const bw = Math.ceil(w / block);
  const bh = Math.ceil(h / block);
  const uGrid = new Float32Array(bw * bh);
  const vGrid = new Float32Array(bw * bh);

  for (let by = 0; by < bh; by++) {
    for (let bx = 0; bx < bw; bx++) {
      let sumU = 0;
      let sumV = 0;
      let count = 0;
      for (let dy = 0; dy < block; dy++) {
        const py = by * block + dy;
        if (py >= h) continue;
        for (let dx = 0; dx < block; dx++) {
          const px = bx * block + dx;
          if (px >= w) continue;
          const idx = (py * w + px) * 4;
          const r = d[idx] / 255;
          const g = d[idx + 1] / 255;
          const b = d[idx + 2] / 255;
          // BT.709 normalized Cb (U) and Cr (V) in [-0.5, 0.5]
          const yVal = 0.2126 * r + 0.7152 * g + 0.0722 * b;
          const cb = (b - yVal) / 1.8556;
          const cr = (r - yVal) / 1.5748;
          sumU += cb;
          sumV += cr;
          count++;
        }
      }
      uGrid[by * bw + bx] = count > 0 ? sumU / count : 0;
      vGrid[by * bw + bx] = count > 0 ? sumV / count : 0;
    }
  }

  for (let py = 0; py < h; py++) {
    for (let px = 0; px < w; px++) {
      const idx = (py * w + px) * 4;
      const r = d[idx] / 255;
      const g = d[idx + 1] / 255;
      const b = d[idx + 2] / 255;

      const y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      const yByte = Math.round(Math.max(0, Math.min(255, y * 255)));

      // Y plane: crisp full-res grayscale
      yImg.data[idx] = yByte;
      yImg.data[idx + 1] = yByte;
      yImg.data[idx + 2] = yByte;
      yImg.data[idx + 3] = 255;

      const gx = Math.floor(px / block);
      const gy = Math.floor(py / block);
      const cb = uGrid[gy * bw + gx];
      const cr = vGrid[gy * bw + gx];

      // Visualize Cb (blue <-> yellow) & Cr (red/magenta <-> cyan/green) cleanly
      const uNorm = Math.max(0, Math.min(1, 0.5 + cb * 1.15));
      const vNorm = Math.max(0, Math.min(1, 0.5 + cr * 1.15));

      uImg.data[idx] = Math.round((1 - uNorm) * 190 + 25);
      uImg.data[idx + 1] = Math.round(95 + (0.5 - Math.abs(uNorm - 0.5)) * 75);
      uImg.data[idx + 2] = Math.round(uNorm * 235 + 20);
      uImg.data[idx + 3] = 255;

      vImg.data[idx] = Math.round(vNorm * 235 + 20);
      vImg.data[idx + 1] = Math.round((1 - vNorm) * 170 + 30);
      vImg.data[idx + 2] = Math.round(115 + (vNorm - 0.5) * 90);
      vImg.data[idx + 3] = 255;

      // Simulate TV Limited-range (16..235) buffer wrongly interpreted as Full 0..255:
      // Blacks lift from 0 -> ~16-24 (muddy gray), whites compress from 255 -> 235, saturation flattens
      const yLim = (16 + y * 219) / 255;
      const cbLim = cb * (224 / 255);
      const crLim = cr * (224 / 255);
      const mr = Math.max(0, Math.min(1, yLim + 1.5748 * crLim));
      const mg = Math.max(0, Math.min(1, yLim - 0.1873 * cbLim - 0.4681 * crLim));
      const mb = Math.max(0, Math.min(1, yLim + 1.8556 * cbLim));

      mmImg.data[idx] = Math.round(mr * 255);
      mmImg.data[idx + 1] = Math.round(mg * 255);
      mmImg.data[idx + 2] = Math.round(mb * 255);
      mmImg.data[idx + 3] = 255;
    }
  }

  mmCtx.putImageData(mmImg, 0, 0);
  yCtx.putImageData(yImg, 0, 0);
  uCtx.putImageData(uImg, 0, 0);
  vCtx.putImageData(vImg, 0, 0);

  return { rgbClean, rgbMismatched, yPlane, uPlane, vPlane };
}

export class SimFrameAnatomy {
  private readonly root: HTMLDivElement;
  private readonly canvasWrap: HTMLDivElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly captionEl: HTMLParagraphElement;
  private readonly tabBtns = new Map<AnatomyTab, HTMLButtonElement>();
  private readonly subControlsWrap: HTMLDivElement;
  private readonly orderPtsBtn: HTMLButtonElement;
  private readonly orderDtsBtn: HTMLButtonElement;
  private readonly rangeOkBtn: HTMLButtonElement;
  private readonly rangeBugBtn: HTMLButtonElement;
  private readonly resizeObserver: ResizeObserver | null;
  private readonly abortController = new AbortController();

  private tab: AnatomyTab = 'gop';
  private gopOrder: GopOrder = 'pts';
  private rangeMode: ColorRangeMode = 'correct';
  private selectedPts = 5; // Default to B5 so reader immediately sees multi-frame I->P->P->B chain
  private hoveredPts: number | null = null;

  private cssWidth = 820;
  private readonly cssHeight = CANVAS_CSS_HEIGHT;
  private dpr = 1;

  // Smooth slide interpolation between PTS (0) and DTS (1) slot positions
  private orderLerp = 0;
  private rafId: number | null = null;
  private yuvTex: YuvTextures | null = null;
  private destroyed = false;

  // Hit-test rects for GOP frame cards
  private cardRects: Array<{ pts: number; x: number; y: number; w: number; h: number }> = [];

  constructor(container: HTMLElement) {
    this.root = document.createElement('div');
    this.root.className = 'sim-card sim-frame-anatomy';

    const controls = document.createElement('div');
    controls.className = 'sim-controls';

    const tabGroup = document.createElement('div');
    tabGroup.className = 'sim-btn-group';
    tabGroup.setAttribute('role', 'tablist');
    tabGroup.setAttribute('aria-label', 'Frame anatomy inspector');

    const tabs: ReadonlyArray<{ id: AnatomyTab; label: string }> = [
      { id: 'gop', label: '1. GOP & Decode Order (I / P / B)' },
      { id: 'yuv', label: '2. YUV 4:2:0 (NV12) vs RGBA' },
    ];
    for (const t of tabs) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sim-btn';
      btn.textContent = t.label;
      btn.setAttribute('role', 'tab');
      btn.addEventListener(
        'click',
        () => {
          this.setTab(t.id);
        },
        { signal: this.abortController.signal },
      );
      this.tabBtns.set(t.id, btn);
      tabGroup.appendChild(btn);
    }

    this.subControlsWrap = document.createElement('div');
    this.subControlsWrap.className = 'sim-btn-group';

    this.orderPtsBtn = document.createElement('button');
    this.orderPtsBtn.type = 'button';
    this.orderPtsBtn.className = 'sim-btn';
    this.orderPtsBtn.textContent = 'Display Order (PTS)';
    this.orderPtsBtn.dataset.tone = 'ok';
    this.orderPtsBtn.addEventListener(
      'click',
      () => this.setGopOrder('pts'),
      { signal: this.abortController.signal },
    );

    this.orderDtsBtn = document.createElement('button');
    this.orderDtsBtn.type = 'button';
    this.orderDtsBtn.className = 'sim-btn';
    this.orderDtsBtn.textContent = 'Decode Order (DTS)';
    this.orderDtsBtn.dataset.tone = 'amber';
    this.orderDtsBtn.addEventListener(
      'click',
      () => this.setGopOrder('dts'),
      { signal: this.abortController.signal },
    );

    this.rangeOkBtn = document.createElement('button');
    this.rangeOkBtn.type = 'button';
    this.rangeOkBtn.className = 'sim-btn';
    this.rangeOkBtn.textContent = 'BT.709 Range Matched';
    this.rangeOkBtn.dataset.tone = 'ok';
    this.rangeOkBtn.addEventListener(
      'click',
      () => this.setRangeMode('correct'),
      { signal: this.abortController.signal },
    );

    this.rangeBugBtn = document.createElement('button');
    this.rangeBugBtn.type = 'button';
    this.rangeBugBtn.className = 'sim-btn';
    this.rangeBugBtn.textContent = 'TV 16–235 as Full (Washed Blacks)';
    this.rangeBugBtn.dataset.tone = 'warn';
    this.rangeBugBtn.addEventListener(
      'click',
      () => this.setRangeMode('mismatched'),
      { signal: this.abortController.signal },
    );

    controls.appendChild(tabGroup);
    controls.appendChild(this.subControlsWrap);
    this.root.appendChild(controls);

    this.canvasWrap = document.createElement('div');
    this.canvasWrap.className = 'sim-canvas-wrap';

    this.canvas = document.createElement('canvas');
    this.canvas.className = 'sim-canvas';
    this.canvas.style.cursor = 'pointer';
    this.canvas.setAttribute('aria-label', 'Interactive GOP frame dependency and YUV 4:2:0 plane explorer');
    this.canvasWrap.appendChild(this.canvas);
    this.root.appendChild(this.canvasWrap);

    const ctx = this.canvas.getContext('2d');
    if (!ctx) {
      throw new Error('SimFrameAnatomy: failed to create 2D context');
    }
    this.ctx = ctx;

    this.captionEl = document.createElement('p');
    this.captionEl.className = 'sim-caption';
    this.root.appendChild(this.captionEl);

    container.appendChild(this.root);

    this.canvas.addEventListener(
      'pointermove',
      (ev) => this.handlePointerMove(ev),
      { signal: this.abortController.signal },
    );
    this.canvas.addEventListener(
      'pointerleave',
      () => {
        if (this.hoveredPts !== null) {
          this.hoveredPts = null;
          this.render();
        }
      },
      { signal: this.abortController.signal },
    );
    this.canvas.addEventListener(
      'click',
      (ev) => this.handleClick(ev),
      { signal: this.abortController.signal },
    );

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
    this.updateCaption();
    this.render();
  }

  private setTab(next: AnatomyTab): void {
    if (this.tab === next) return;
    this.tab = next;
    this.canvas.style.cursor = next === 'gop' ? 'pointer' : 'default';
    if (next === 'yuv' && !this.yuvTex) {
      this.yuvTex = buildYuvTestTextures();
    }
    this.syncControls();
    this.updateCaption();
    this.render();
  }

  private setGopOrder(next: GopOrder): void {
    if (this.gopOrder === next) return;
    this.gopOrder = next;
    this.syncControls();
    this.updateCaption();
    this.animateOrderTransition();
  }

  private setRangeMode(next: ColorRangeMode): void {
    if (this.rangeMode === next) return;
    this.rangeMode = next;
    this.syncControls();
    this.updateCaption();
    this.render();
  }

  private animateOrderTransition(): void {
    if (this.rafId !== null) cancelAnimationFrame(this.rafId);
    const target = this.gopOrder === 'dts' ? 1 : 0;
    const step = (): void => {
      if (this.destroyed) return;
      const diff = target - this.orderLerp;
      if (Math.abs(diff) < 0.008) {
        this.orderLerp = target;
        this.rafId = null;
        this.render();
        return;
      }
      this.orderLerp += diff * 0.22;
      this.render();
      this.rafId = requestAnimationFrame(step);
    };
    this.rafId = requestAnimationFrame(step);
  }

  private syncControls(): void {
    for (const [id, btn] of this.tabBtns) {
      const active = id === this.tab;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
    }

    this.subControlsWrap.innerHTML = '';
    if (this.tab === 'gop') {
      this.orderPtsBtn.classList.toggle('active', this.gopOrder === 'pts');
      this.orderDtsBtn.classList.toggle('active', this.gopOrder === 'dts');
      this.subControlsWrap.appendChild(this.orderPtsBtn);
      this.subControlsWrap.appendChild(this.orderDtsBtn);
    } else {
      this.rangeOkBtn.classList.toggle('active', this.rangeMode === 'correct');
      this.rangeBugBtn.classList.toggle('active', this.rangeMode === 'mismatched');
      this.subControlsWrap.appendChild(this.rangeOkBtn);
      this.subControlsWrap.appendChild(this.rangeBugBtn);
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

  private hitTestCard(ev: MouseEvent): number | null {
    if (this.tab !== 'gop') return null;
    const rect = this.canvas.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const y = ev.clientY - rect.top;
    for (const card of this.cardRects) {
      if (x >= card.x && x <= card.x + card.w && y >= card.y && y <= card.y + card.h) {
        return card.pts;
      }
    }
    return null;
  }

  private handlePointerMove(ev: PointerEvent): void {
    const hit = this.hitTestCard(ev);
    if (hit !== this.hoveredPts) {
      this.hoveredPts = hit;
      this.render();
    }
  }

  private handleClick(ev: MouseEvent): void {
    const hit = this.hitTestCard(ev);
    if (hit !== null && hit !== this.selectedPts) {
      this.selectedPts = hit;
      this.updateCaption();
      this.render();
    }
  }

  private updateCaption(): void {
    if (this.tab === 'gop') {
      const f = GOP_FRAMES[this.selectedPts];
      const chain = getDecodeChain(this.selectedPts);
      const totalKb = chain.reduce((acc, idx) => acc + GOP_FRAMES[idx].kb, 0);
      const chainStr = chain.map((idx) => `${GOP_FRAMES[idx].kind}${idx}`).join(' → ');
      const ratio = Math.round(8294 / Math.max(totalKb, 1));
      const orderNote =
        this.gopOrder === 'dts'
          ? 'Wire order decodes future P-frames BEFORE the B-frames that depend on them.'
          : 'Click any frame to trace its seek dependency chain.';
      this.captionEl.innerHTML =
        `<strong>Frame ${f.pts} (${f.kind})</strong>: requires <strong>${chain.length} decode${chain.length === 1 ? '' : 's'}</strong> (${chainStr} · ${totalKb} KB vs 8,294 KB raw = ${ratio}× smaller) — ${orderNote}`;
    } else if (this.rangeMode === 'correct') {
      this.captionEl.innerHTML =
        `<strong>NV12 (YUV 4:2:0)</strong>: full-res Y (2.07 MB) + quarter-sample UV (1.04 MB) = <strong>3.11 MB/frame</strong> vs 8.29 MB RGBA (62% less GPU memory; preview exaggerates 2×2 chroma blocks to 4×4 for visibility).`;
    } else {
      this.captionEl.innerHTML =
        `<strong>Color-range bug</strong>: TV limited-range Y (16–235) read as full 0–255 lifts true #000 blacks into muddy gray — WebGPU’s importExternalTexture avoids this automatically.`;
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

    if (this.tab === 'gop') {
      this.renderGop(ctx, w, h);
    } else {
      this.renderYuv(ctx, w, h);
    }

    ctx.restore();
  }

  private renderGop(ctx: CanvasRenderingContext2D, w: number, h: number): void {
    const padX = Math.max(12, Math.min(28, w * 0.032));
    const compact = w < 560;
    const usableW = w - padX * 2;
    const gap = compact ? 4 : Math.max(6, Math.min(10, usableW * 0.01));
    const cardW = (usableW - gap * (GOP_FRAMES.length - 1)) / GOP_FRAMES.length;
    const cardH = 84;
    const cardY = 104;

    const activePts = this.selectedPts;
    const chain = getDecodeChain(activePts);
    const chainSet = new Set(chain);

    // Header hint
    ctx.font = `500 ${compact ? 9.5 : 10.5}px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.muted;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    const orderTitle = compact
      ? this.orderLerp > 0.5
        ? 'WIRE ORDER (DTS) — P BEFORE B'
        : 'DISPLAY ORDER (PTS) — TAP A FRAME'
      : this.orderLerp > 0.5
        ? 'DECODE / WIRE ORDER (DTS) — P-FRAMES ARRIVE BEFORE B-FRAMES'
        : 'DISPLAY / PRESENTATION ORDER (PTS) — CLICK ANY FRAME TO TRACE SEEK DEPENDENCIES';
    ctx.fillText(orderTitle, padX, 14);

    // Compute interpolated x position for each frame
    const posX = new Map<number, number>();
    this.cardRects = [];
    for (const f of GOP_FRAMES) {
      const slot = f.pts * (1 - this.orderLerp) + f.dts * this.orderLerp;
      const x = padX + slot * (cardW + gap);
      posX.set(f.pts, x);
      this.cardRects.push({ pts: f.pts, x, y: cardY, w: cardW, h: cardH });
    }

    // Draw dependency arcs for all frames in the active decode chain
    for (const targetIdx of chain) {
      const targetFrame = GOP_FRAMES[targetIdx];
      const tx = (posX.get(targetIdx) ?? 0) + cardW * 0.5;
      for (const refIdx of targetFrame.refs) {
        const rx = (posX.get(refIdx) ?? 0) + cardW * 0.5;
        const span = Math.abs(tx - rx);
        const arcH = Math.min(62, 18 + span * 0.14);
        const isDirect = targetIdx === activePts;
        const isBackward = refIdx > targetIdx; // future reference (B -> future P)
        const stroke = isBackward ? PALETTE.amber : kindColor(GOP_FRAMES[refIdx].kind);

        ctx.save();
        ctx.beginPath();
        ctx.moveTo(rx, cardY - 4);
        ctx.quadraticCurveTo((rx + tx) * 0.5, cardY - 4 - arcH, tx, cardY - 6);
        ctx.strokeStyle = stroke;
        ctx.globalAlpha = isDirect ? 0.95 : 0.45;
        ctx.lineWidth = isDirect ? 2 : 1.3;
        if (isBackward) ctx.setLineDash([4, 3]);
        ctx.stroke();

        // Small arrowhead pointing into target frame
        ctx.setLineDash([]);
        ctx.fillStyle = stroke;
        ctx.beginPath();
        ctx.moveTo(tx, cardY - 3);
        ctx.lineTo(tx - 3.5, cardY - 9.5);
        ctx.lineTo(tx + 3.5, cardY - 9.5);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }
    }

    // Draw each frame card + compressed size bar
    const maxBarH = 38;
    const barBaseY = cardY + cardH + 54;

    for (const f of GOP_FRAMES) {
      const x = posX.get(f.pts) ?? 0;
      const col = kindColor(f.kind);
      const isSelected = f.pts === activePts;
      const inChain = chainSet.has(f.pts);
      const isHover = f.pts === this.hoveredPts;

      ctx.save();
      roundedRect(ctx, x, cardY, cardW, cardH, 7);
      ctx.fillStyle = isSelected
        ? 'rgba(56, 189, 248, 0.14)'
        : inChain
          ? 'rgba(15, 23, 42, 0.96)'
          : 'rgba(11, 15, 25, 0.65)';
      ctx.fill();

      ctx.strokeStyle = isSelected
        ? col
        : inChain
          ? col
          : isHover
            ? 'rgba(148, 163, 184, 0.5)'
            : PALETTE.border;
      ctx.globalAlpha = isSelected ? 1 : inChain ? 0.72 : 0.45;
      ctx.lineWidth = isSelected ? 2 : 1;
      ctx.stroke();
      ctx.restore();

      const cx = x + cardW * 0.5;
      ctx.save();
      ctx.globalAlpha = inChain || isHover ? 1 : 0.48;

      // Frame type letter (I / P / B)
      ctx.font = `700 ${cardW < 42 ? 14 : cardW < 54 ? 17 : 20}px ${FONT_MONO}`;
      ctx.fillStyle = col;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(f.kind, cx, cardY + 26);

      // PTS / DTS stamps
      ctx.font = `500 ${cardW < 42 ? 8.5 : 10}px ${FONT_MONO}`;
      ctx.fillStyle = PALETTE.textBright;
      ctx.fillText(cardW < 42 ? `P${f.pts}` : `PTS ${f.pts}`, cx, cardY + 51);

      ctx.font = `400 ${cardW < 42 ? 8 : 9.5}px ${FONT_MONO}`;
      ctx.fillStyle = f.pts !== f.dts ? PALETTE.amber : PALETTE.muted;
      ctx.fillText(cardW < 42 ? `D${f.dts}` : `DTS ${f.dts}`, cx, cardY + 67);

      // Decode step badge if in chain
      if (inChain) {
        const stepNum = chain.indexOf(f.pts) + 1;
        const badgeR = cardW < 42 ? 6.5 : 8;
        const bxPos = x + cardW - (cardW < 42 ? 8 : 10);
        ctx.beginPath();
        ctx.arc(bxPos, cardY + 10, badgeR, 0, Math.PI * 2);
        ctx.fillStyle = isSelected ? col : PALETTE.cardDeep;
        ctx.fill();
        ctx.strokeStyle = col;
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.font = `700 ${cardW < 42 ? 8 : 9}px ${FONT_MONO}`;
        ctx.fillStyle = isSelected ? '#07080c' : col;
        ctx.fillText(String(stepNum), bxPos, cardY + 10.5);
      }

      // Compressed byte-size bar below card
      const barH = Math.max(4, Math.round((f.kb / 145) * maxBarH));
      const barW = Math.max(14, cardW * 0.52);
      const bx = cx - barW * 0.5;
      const by = barBaseY - barH;
      roundedRect(ctx, bx, by, barW, barH, 3);
      ctx.fillStyle = col;
      ctx.globalAlpha = inChain ? 0.82 : 0.28;
      ctx.fill();

      ctx.globalAlpha = inChain ? 0.95 : 0.45;
      ctx.font = `500 9.5px ${FONT_MONO}`;
      ctx.fillStyle = PALETTE.muted;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(`${f.kb}K`, cx, barBaseY + 5);
      ctx.restore();
    }

    // Legend row at very bottom of canvas (compact labels on narrow screens so all 3 fit)
    const legY = h - 16;
    ctx.font = `500 ${compact ? 9 : 10}px ${FONT_MONO}`;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    const items: ReadonlyArray<[string, string]> = compact
      ? [
          [PALETTE.emerald, 'I: Keyframe'],
          [PALETTE.cyan, 'P: Forward'],
          [PALETTE.amber, 'B: Past+Future'],
        ]
      : [
          [PALETTE.emerald, 'I = Keyframe (self-contained)'],
          [PALETTE.cyan, 'P = Forward delta'],
          [PALETTE.amber, 'B = Past + future delta (reordered)'],
        ];
    let lx = padX;
    for (const [c, label] of items) {
      ctx.fillStyle = c;
      ctx.fillRect(lx, legY - 3, 7, 7);
      ctx.fillStyle = PALETTE.muted;
      ctx.fillText(label, lx + 10, legY + 0.5);
      lx += ctx.measureText(label).width + (compact ? 18 : 26);
    }
  }

  private renderYuv(ctx: CanvasRenderingContext2D, w: number, h: number): void {
    if (!this.yuvTex) {
      this.yuvTex = buildYuvTestTextures();
    }
    const tex = this.yuvTex;
    const compact = w < 580;
    const padX = Math.max(12, Math.min(26, w * 0.03));
    const gap = compact ? 8 : 12;
    const cols = 4;
    const cardW = (w - padX * 2 - gap * (cols - 1)) / cols;
    const thumbH = Math.min(112, Math.max(66, Math.round(cardW * 0.62)));
    const topY = 34;

    ctx.font = `500 ${compact ? 9.5 : 10.5}px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.muted;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(
      compact
        ? 'NV12 (4:2:0): FULL Y LUMA + QUARTER-SAMPLE U/V CHROMA'
        : 'HARDWARE DECODER OUTPUT: 1 FULL-RES LUMA PLANE + 2 QUARTER-SAMPLE CHROMA PLANES (NV12 / 4:2:0)',
      padX,
      12,
    );

    const panels: ReadonlyArray<{
      title: string;
      sub: string;
      accent: string;
      img: HTMLCanvasElement;
    }> = [
      {
        title: compact
          ? this.rangeMode === 'correct'
            ? 'RGB (OK)'
            : '16–235 Bug'
          : this.rangeMode === 'correct'
            ? 'Decoded RGB (Matched)'
            : 'TV 16–235 Bug!',
        sub: compact
          ? this.rangeMode === 'correct'
            ? 'True #000'
            : 'Gray black'
          : this.rangeMode === 'correct'
            ? 'BT.709 · True #000'
            : 'Lifted gray blacks',
        accent: this.rangeMode === 'correct' ? PALETTE.emerald : PALETTE.crimson,
        img: this.rangeMode === 'correct' ? tex.rgbClean : tex.rgbMismatched,
      },
      {
        title: compact ? 'Y · Luma' : 'Y · Luma (100%)',
        sub: compact ? '100% · 2.1M' : '1920×1080 · 2.07 MB',
        accent: PALETTE.textBright,
        img: tex.yPlane,
      },
      {
        title: compact ? 'U · Cb (¼)' : 'U / Cb · Chroma (25%)',
        sub: compact ? '25% · 0.5M' : '960×540 · 0.52 MB',
        accent: PALETTE.cyan,
        img: tex.uPlane,
      },
      {
        title: compact ? 'V · Cr (¼)' : 'V / Cr · Chroma (25%)',
        sub: compact ? '25% · 0.5M' : '960×540 · 0.52 MB',
        accent: PALETTE.crimson,
        img: tex.vPlane,
      },
    ];

    for (let i = 0; i < panels.length; i++) {
      const p = panels[i];
      const x = padX + i * (cardW + gap);

      roundedRect(ctx, x, topY, cardW, thumbH + 38, 7);
      ctx.fillStyle = PALETTE.cardDeep;
      ctx.fill();
      ctx.strokeStyle = i === 0 && this.rangeMode === 'mismatched' ? PALETTE.crimson : PALETTE.border;
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.save();
      roundedRect(ctx, x + 4, topY + 4, cardW - 8, thumbH - 4, 4);
      ctx.clip();
      ctx.imageSmoothingEnabled = i < 2;
      ctx.drawImage(p.img, x + 4, topY + 4, cardW - 8, thumbH - 4);
      ctx.restore();

      ctx.font = `600 ${compact ? 9 : 10.5}px ${FONT_MONO}`;
      ctx.fillStyle = p.accent;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(p.title, x + 6, topY + thumbH + 6);

      ctx.font = `400 ${compact ? 8.5 : 10}px ${FONT_MONO}`;
      ctx.fillStyle = PALETTE.muted;
      ctx.fillText(p.sub, x + 6, topY + thumbH + 21);
    }

    // Bottom comparative memory footprint bars (right-aligned stats so nothing ever clips at any width)
    const barSectionY = topY + thumbH + 54;
    const labelW = compact ? 104 : Math.min(148, w * 0.22);
    const statReserveW = compact ? 116 : 196;
    const trackX = padX + labelW;
    const trackW = Math.max(60, w - padX * 2 - labelW - statReserveW);

    const drawBar = (
      y: number,
      label: string,
      frac: number,
      color: string,
      stat: string,
    ): void => {
      ctx.font = `500 ${compact ? 9.5 : 10.5}px ${FONT_MONO}`;
      ctx.fillStyle = PALETTE.text;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, padX, y + 7);

      roundedRect(ctx, trackX, y, trackW, 13, 4);
      ctx.fillStyle = 'rgba(15, 23, 42, 0.9)';
      ctx.fill();

      const fillW = Math.max(8, Math.round(trackW * Math.min(1, frac)));
      roundedRect(ctx, trackX, y, fillW, 13, 4);
      ctx.fillStyle = color;
      ctx.globalAlpha = 0.85;
      ctx.fill();
      ctx.globalAlpha = 1;

      ctx.font = `600 ${compact ? 9 : 10}px ${FONT_MONO}`;
      ctx.fillStyle = PALETTE.textBright;
      ctx.textAlign = 'right';
      ctx.fillText(stat, w - padX, y + 7);
    };

    drawBar(
      barSectionY,
      compact ? 'NV12 (4:2:0)' : 'NV12 (YUV 4:2:0)',
      3.11 / 8.29,
      PALETTE.emerald,
      compact ? '3.11 MB (1.5 B/px)' : '3.11 MB/f (1.5 B/px)',
    );
    drawBar(
      barSectionY + 24,
      compact ? 'RGBA8 (2D)' : 'RGBA8 (Canvas2D)',
      1.0,
      PALETTE.crimson,
      compact ? '8.29 MB (2.67×)' : '8.29 MB/f (4.0 B/px · 2.67×)',
    );
    void h;
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.abortController.abort();
    if (this.rafId !== null) cancelAnimationFrame(this.rafId);
    this.resizeObserver?.disconnect();
    this.root.remove();
  }
}
