export type FramePipeMode = 'zero-copy' | 'readback' | 'leak';

const PALETTE = {
  bg: '#07080c',
  card: '#0f172a',
  cardDeep: '#090e1a',
  border: '#1e293b',
  borderSoft: 'rgba(148, 163, 184, 0.16)',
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

interface BoxRect {
  x: number;
  y: number;
  w: number;
  h: number;
  cx: number;
  cy: number;
}

interface PipeLayout {
  w: number;
  h: number;
  bitstream: BoxRect;
  decoder: BoxRect;
  gpu: BoxRect;
  display: BoxRect;
  cpu: BoxRect;
  mainY: number;
  downPipeX: number;
  upPipeX: number;
}

type PacketStage =
  | 'to-decoder'
  | 'decoding'
  | 'to-gpu'
  | 'detour-down'
  | 'cpu-queue'
  | 'detour-up'
  | 'gpu-process'
  | 'to-display'
  | 'bouncing';

interface FramePacket {
  id: number;
  stage: PacketStage;
  progress: number;
  slotIndex: number;
  cpuWaitTimer: number;
  cpuWaitDuration: number;
  color: string;
  trail: Array<{ x: number; y: number }>;
  bounceX: number;
  bounceY: number;
  bounceVx: number;
  bounceVy: number;
  alpha: number;
}

interface SlotCell {
  state: 'empty' | 'active' | 'leaked';
  fill: number;
  releaseFlash: number;
  lockAge: number;
}

interface PulseEffect {
  x: number;
  y: number;
  radius: number;
  maxRadius: number;
  color: string;
  alpha: number;
  label?: string;
}

const POOL_CAPACITY = 8;
const CANVAS_CSS_HEIGHT = 256;

const MODE_BUTTONS: ReadonlyArray<{
  mode: FramePipeMode;
  label: string;
  tone: 'ok' | 'warn' | 'amber';
}> = [
  { mode: 'zero-copy', label: 'Zero-Copy (GPUExternalTexture)', tone: 'ok' },
  { mode: 'readback', label: 'Canvas2D getImageData()', tone: 'warn' },
  { mode: 'leak', label: 'Forget VideoFrame.close()', tone: 'amber' },
];

export class SimFramePipe {
  private readonly container: HTMLElement;
  private readonly root: HTMLDivElement;
  private readonly canvasWrap: HTMLDivElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly captionEl: HTMLParagraphElement;
  private readonly buttons = new Map<FramePipeMode, HTMLButtonElement>();
  private readonly buttonHandlers = new Map<HTMLButtonElement, () => void>();

  private readonly resizeObserver: ResizeObserver | null;
  private readonly intersectionObserver: IntersectionObserver | null;
  private readonly onVisibilityChange: () => void;

  private mode: FramePipeMode = 'zero-copy';
  private cssWidth = 820;
  private readonly cssHeight = CANVAS_CSS_HEIGHT;
  private dpr = 1;

  private rafId: number | null = null;
  private lastTimestamp = 0;
  private elapsed = 0;
  private isVisible = true;
  private destroyed = false;

  private nextPacketId = 1;
  private spawnTimer = 0;
  private drainTimer = 0;
  private stallFlash = 0;
  private displayPulse = 0;
  private displayPulseColor: string = PALETTE.emerald;
  private dropCount = 0;
  private displayedFps = 60;
  private displayedBusMBs = 0;
  private dashOffset = 0;

  private readonly slots: SlotCell[] = Array.from({ length: POOL_CAPACITY }, () => ({
    state: 'empty',
    fill: 0,
    releaseFlash: 0,
    lockAge: 0,
  }));

  private packets: FramePacket[] = [];
  private pulses: PulseEffect[] = [];

  constructor(container: HTMLElement) {
    ensureSimStyles();
    this.container = container;

    this.root = document.createElement('div');
    this.root.className = 'sim-card sim-frame-pipe';

    // Top control strip
    const controls = document.createElement('div');
    controls.className = 'sim-controls';

    const btnGroup = document.createElement('div');
    btnGroup.className = 'sim-btn-group';
    btnGroup.setAttribute('role', 'tablist');
    btnGroup.setAttribute('aria-label', 'Frame pipeline mode');

    for (const def of MODE_BUTTONS) {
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
      this.buttons.set(def.mode, btn);
      this.buttonHandlers.set(btn, handler);
      btnGroup.appendChild(btn);
    }

    controls.appendChild(btnGroup);
    this.root.appendChild(controls);

    // Canvas wrapper + canvas
    this.canvasWrap = document.createElement('div');
    this.canvasWrap.className = 'sim-canvas-wrap';

    this.canvas = document.createElement('canvas');
    this.canvas.className = 'sim-canvas';
    this.canvas.setAttribute(
      'aria-label',
      'Interactive browser video frame memory pipeline simulation',
    );
    this.canvasWrap.appendChild(this.canvas);
    this.root.appendChild(this.canvasWrap);

    const ctx = this.canvas.getContext('2d');
    if (!ctx) {
      throw new Error('SimFramePipe: failed to initialize 2D canvas context.');
    }
    this.ctx = ctx;

    // Bottom live caption
    this.captionEl = document.createElement('p');
    this.captionEl.className = 'sim-caption';
    this.root.appendChild(this.captionEl);

    this.container.appendChild(this.root);

    this.syncButtonStates();
    this.updateCaption();
    this.measureAndResize();
    this.seedInitialPackets();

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

    // Offscreen auto-pause (0 CPU when scrolled away)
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

  public setMode(mode: FramePipeMode): void {
    if (this.destroyed || this.mode === mode) return;
    const prevMode = this.mode;
    this.mode = mode;

    if (mode === 'zero-copy') {
      this.dropCount = 0;
      this.stallFlash = 0;
      // Trigger visible drain sweep if coming from leaked pool
      this.drainTimer = prevMode === 'leak' ? 0.04 : 0;
      // Convert any queued CPU detour packets gently back onto the fast path
      for (const p of this.packets) {
        if (p.stage === 'detour-down' || p.stage === 'cpu-queue') {
          p.stage = 'detour-up';
          p.progress = 0.5;
        }
      }
    } else if (mode === 'readback') {
      this.dropCount = 0;
      // Release leaked slots cleanly so readback mode isolates the PCIe stall
      for (const slot of this.slots) {
        if (slot.state === 'leaked') {
          slot.state = 'empty';
          slot.releaseFlash = 0.7;
        }
      }
    } else if (mode === 'leak') {
      this.dropCount = 0;
      this.stallFlash = 0;
      // Start fresh so the user watches the 8-slot pool visibly fill 1/8 -> 8/8
      for (const slot of this.slots) {
        slot.state = 'empty';
        slot.fill = 0;
        slot.lockAge = 0;
      }
      // Clear lingering readback queue packets
      this.packets = this.packets.filter(
        (p) => p.stage !== 'detour-down' && p.stage !== 'cpu-queue' && p.stage !== 'detour-up',
      );
      this.spawnTimer = 0.05;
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
    this.buttons.clear();

    this.root.remove();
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

    this.update(dt);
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
    for (const [mode, btn] of this.buttons) {
      const active = mode === this.mode;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
    }
  }

  private countSlots(): { active: number; leaked: number; total: number } {
    let active = 0;
    let leaked = 0;
    for (const s of this.slots) {
      if (s.state === 'active') active++;
      else if (s.state === 'leaked') leaked++;
    }
    return { active, leaked, total: active + leaked };
  }

  private updateCaption(): void {
    const { leaked } = this.countSlots();
    if (this.mode === 'zero-copy') {
      if (leaked > 0) {
        this.captionEl.innerHTML =
          '<strong>Zero-Copy · Draining Pool:</strong> calling <strong>VideoFrame.close()</strong> releases locked HW decoder surfaces back to the OS pool.';
      } else {
        this.captionEl.innerHTML =
          '<strong>Zero-Copy:</strong> GPUExternalTexture binds decoded surfaces straight into WGSL — <strong>0 MB/s</strong> host bus, 1–2 decoder slots, <strong>60 fps</strong>.';
      }
    } else if (this.mode === 'readback') {
      this.captionEl.innerHTML =
        '<strong>CPU Readback Stall:</strong> Canvas2D <strong>getImageData()</strong> drags 8.3 MB/frame across the PCIe/UMA bus (<strong>498 MB/s</strong>), queueing frames and collapsing to ~22 fps.';
    } else if (leaked >= POOL_CAPACITY) {
      this.captionEl.innerHTML =
        '<strong>Decoder Deadlock (8/8 FULL):</strong> unclosed VideoFrames exhausted all hardware surfaces — switch to <strong>Zero-Copy</strong> to call <strong>.close()</strong> and drain.';
    } else {
      this.captionEl.innerHTML = `<strong>Surface Leak (${leaked}/${POOL_CAPACITY}):</strong> forgetting <strong>VideoFrame.close()</strong> pins each decoded OS hardware surface until the pool hits 8/8 and stalls.`;
    }
  }

  private computeLayout(): PipeLayout {
    const w = this.cssWidth;
    const h = this.cssHeight;
    const padX = Math.max(14, Math.min(22, w * 0.025));
    const usableW = w - padX * 2;
    const gap = Math.max(16, Math.min(34, usableW * 0.04));
    const totalBoxW = usableW - gap * 3;

    const wBit = totalBoxW * 0.21;
    const wDec = totalBoxW * 0.305;
    const wGpu = totalBoxW * 0.265;
    const wDis = totalBoxW * 0.22;

    const rowY = 38;
    const rowH = 98;
    const mainY = rowY + rowH * 0.5;

    const xBit = padX;
    const xDec = xBit + wBit + gap;
    const xGpu = xDec + wDec + gap;
    const xDis = xGpu + wGpu + gap;

    const makeBox = (x: number, y: number, bw: number, bh: number): BoxRect => ({
      x,
      y,
      w: bw,
      h: bh,
      cx: x + bw * 0.5,
      cy: y + bh * 0.5,
    });

    const bitstream = makeBox(xBit, rowY, wBit, rowH);
    const decoder = makeBox(xDec, rowY, wDec, rowH);
    const gpu = makeBox(xGpu, rowY, wGpu, rowH);
    const display = makeBox(xDis, rowY, wDis, rowH);

    // Lower CPU HEAP box centered cleanly under the Decoder -> GPU corridor
    const cpuW = Math.min(usableW * 0.43, 330);
    const cpuH = 54;
    const corridorCenterX = (decoder.x + decoder.w + gpu.x) * 0.5 + gpu.w * 0.26;
    const cpuX = Math.max(
      decoder.x + 12,
      Math.min(w - padX - cpuW, corridorCenterX - cpuW * 0.5),
    );
    const cpuY = h - cpuH - 12;
    const cpu = makeBox(cpuX, cpuY, cpuW, cpuH);

    // Down pipe drops from right side of decoder->gpu bridge; up pipe rises into GPU bottom
    const downPipeX = Math.max(cpu.x + 34, decoder.x + decoder.w + gap * 0.42);
    const upPipeX = Math.min(cpu.x + cpu.w - 34, gpu.x + gpu.w * 0.58);

    return {
      w,
      h,
      bitstream,
      decoder,
      gpu,
      display,
      cpu,
      mainY,
      downPipeX,
      upPipeX,
    };
  }

  private seedInitialPackets(): void {
    this.packets = [
      this.createPacket('to-gpu', 0.35),
      this.createPacket('to-display', 0.55),
    ];
    this.slots[0].state = 'active';
    this.slots[0].fill = 0.85;
  }

  private createPacket(stage: PacketStage, progress = 0): FramePacket {
    const color =
      this.mode === 'zero-copy'
        ? PALETTE.cyan
        : this.mode === 'readback'
          ? PALETTE.amber
          : PALETTE.amber;
    return {
      id: this.nextPacketId++,
      stage,
      progress,
      slotIndex: -1,
      cpuWaitTimer: 0,
      cpuWaitDuration: 0.95,
      color,
      trail: [],
      bounceX: 0,
      bounceY: 0,
      bounceVx: 0,
      bounceVy: 0,
      alpha: 1,
    };
  }

  private allocateSlot(): number {
    for (let i = 0; i < POOL_CAPACITY; i++) {
      if (this.slots[i].state === 'empty') {
        this.slots[i].state = 'active';
        this.slots[i].fill = 0.25;
        return i;
      }
    }
    return -1;
  }

  private update(dt: number): void {
    this.elapsed += dt;
    this.dashOffset = (this.dashOffset + dt * (this.mode === 'readback' ? 54 : 18)) % 24;
    this.stallFlash = Math.max(0, this.stallFlash - dt * 1.9);
    this.displayPulse = Math.max(0, this.displayPulse - dt * 2.4);

    // Smoothly drain leaked slots when user returns to zero-copy
    if (this.mode === 'zero-copy') {
      const leakedIndices: number[] = [];
      for (let i = POOL_CAPACITY - 1; i >= 0; i--) {
        if (this.slots[i].state === 'leaked') leakedIndices.push(i);
      }
      if (leakedIndices.length > 0) {
        this.drainTimer -= dt;
        if (this.drainTimer <= 0) {
          const idx = leakedIndices[0];
          this.slots[idx].state = 'empty';
          this.slots[idx].releaseFlash = 1;
          this.drainTimer = 0.085;
          this.updateCaption();
        }
      }
    }

    // Animate slot cells
    for (const slot of this.slots) {
      if (slot.state === 'empty') {
        slot.fill = Math.max(0, slot.fill - dt * 5.2);
        slot.lockAge = 0;
      } else if (slot.state === 'active') {
        slot.fill = Math.min(1, slot.fill + dt * 6.5);
      } else {
        slot.fill = Math.min(1, slot.fill + dt * 5.0);
        slot.lockAge += dt;
      }
      slot.releaseFlash = Math.max(0, slot.releaseFlash - dt * 2.6);
    }

    const layout = this.computeLayout();
    const { leaked } = this.countSlots();
    const poolExhausted = this.mode === 'leak' && leaked >= POOL_CAPACITY;

    // Spawn incoming encoded frames from BITSTREAM
    const spawnInterval =
      this.mode === 'zero-copy' ? 0.36 : this.mode === 'readback' ? 0.38 : 0.42;
    this.spawnTimer -= dt;
    if (this.spawnTimer <= 0 && this.packets.length < 18) {
      this.spawnTimer = spawnInterval;
      this.packets.push(this.createPacket('to-decoder', 0));
    }

    // Smooth telemetry targets
    const targetFps =
      this.mode === 'zero-copy'
        ? 60
        : this.mode === 'readback'
          ? 22 + Math.sin(this.elapsed * 3.1) * 1.4
          : poolExhausted
            ? 0
            : 56 - leaked * 4;
    const targetBus = this.mode === 'readback' ? 498 : 0;

    this.displayedFps += (targetFps - this.displayedFps) * Math.min(1, dt * 4.5);
    this.displayedBusMBs += (targetBus - this.displayedBusMBs) * Math.min(1, dt * 5.2);

    // Count queued CPU packets for readback backpressure
    let cpuQueueCount = 0;
    for (const p of this.packets) {
      if (p.stage === 'cpu-queue') cpuQueueCount++;
    }

    const nextPackets: FramePacket[] = [];

    for (const p of this.packets) {
      let keep = true;

      switch (p.stage) {
        case 'to-decoder': {
          p.color = this.mode === 'zero-copy' ? PALETTE.cyan : PALETTE.amber;
          p.progress += dt * 1.75;
          if (p.progress >= 1) {
            const slotIdx = this.allocateSlot();
            if (slotIdx === -1) {
              // Pool is 8/8 FULL — bounce crimson off the HW decoder wall!
              p.stage = 'bouncing';
              p.color = PALETTE.crimson;
              p.bounceX = layout.decoder.x - 4;
              p.bounceY = layout.mainY;
              p.bounceVx = -(55 + Math.random() * 45);
              p.bounceVy = (Math.random() - 0.5) * 95;
              p.alpha = 1;
              this.dropCount++;
              this.stallFlash = 1;
              this.pulses.push({
                x: layout.decoder.x - 2,
                y: layout.mainY,
                radius: 4,
                maxRadius: 24,
                color: PALETTE.crimson,
                alpha: 0.95,
                label: 'STALL',
              });
            } else {
              p.slotIndex = slotIdx;
              p.stage = 'decoding';
              p.progress = 0;
            }
          }
          break;
        }

        case 'decoding': {
          p.progress += dt * 2.8;
          if (p.progress >= 1) {
            if (p.slotIndex >= 0 && p.slotIndex < POOL_CAPACITY) {
              if (this.mode === 'leak') {
                // Forget VideoFrame.close(): permanently pin the slot!
                this.slots[p.slotIndex].state = 'leaked';
                this.slots[p.slotIndex].lockAge = 0;
                this.updateCaption();
              } else {
                // Clean .close() release
                this.slots[p.slotIndex].state = 'empty';
                this.slots[p.slotIndex].releaseFlash = 1;
              }
              p.slotIndex = -1;
            }
            if (this.mode === 'readback') {
              p.stage = 'detour-down';
              p.progress = 0;
              p.color = PALETTE.crimson;
            } else {
              p.stage = 'to-gpu';
              p.progress = 0;
              p.color = this.mode === 'zero-copy' ? PALETTE.cyan : PALETTE.amber;
            }
          }
          break;
        }

        case 'to-gpu': {
          p.progress += dt * 1.9;
          if (p.progress >= 1) {
            p.stage = 'gpu-process';
            p.progress = 0;
            p.color = this.mode === 'zero-copy' ? PALETTE.emerald : PALETTE.amber;
          }
          break;
        }

        case 'detour-down': {
          p.color = PALETTE.crimson;
          p.progress += dt * 1.45;
          if (p.progress >= 1) {
            p.stage = 'cpu-queue';
            p.progress = 0;
            p.cpuWaitTimer = 0;
            p.cpuWaitDuration = 0.85 + Math.min(cpuQueueCount, 5) * 0.22;
            if (cpuQueueCount >= 2) {
              this.stallFlash = 0.95;
              this.dropCount++;
              this.pulses.push({
                x: layout.display.cx,
                y: layout.display.y + 18,
                radius: 4,
                maxRadius: 22,
                color: PALETTE.crimson,
                alpha: 0.9,
                label: 'STALL',
              });
            }
          }
          break;
        }

        case 'cpu-queue': {
          p.color = PALETTE.crimson;
          p.cpuWaitTimer += dt;
          p.progress = Math.min(1, p.cpuWaitTimer / p.cpuWaitDuration);
          if (p.cpuWaitTimer >= p.cpuWaitDuration) {
            p.stage = 'detour-up';
            p.progress = 0;
          }
          break;
        }

        case 'detour-up': {
          p.color = PALETTE.amber;
          p.progress += dt * 1.35;
          if (p.progress >= 1) {
            p.stage = 'gpu-process';
            p.progress = 0;
          }
          break;
        }

        case 'gpu-process': {
          p.progress += dt * 3.1;
          if (p.progress >= 1) {
            p.stage = 'to-display';
            p.progress = 0;
            p.color = this.mode === 'zero-copy' ? PALETTE.emerald : PALETTE.amber;
          }
          break;
        }

        case 'to-display': {
          p.progress += dt * (this.mode === 'readback' ? 1.25 : 2.1);
          if (p.progress >= 1) {
            this.displayPulse = 1;
            this.displayPulseColor =
              this.mode === 'zero-copy' ? PALETTE.emerald : PALETTE.amber;
            this.pulses.push({
              x: layout.display.cx,
              y: layout.mainY + 8,
              radius: 5,
              maxRadius: 24,
              color: this.displayPulseColor,
              alpha: 0.75,
            });
            keep = false;
          }
          break;
        }

        case 'bouncing': {
          p.bounceX += p.bounceVx * dt;
          p.bounceY += p.bounceVy * dt;
          p.bounceVx *= 0.94;
          p.bounceVy += 120 * dt;
          p.alpha -= dt * 1.65;
          if (p.alpha <= 0.02) {
            keep = false;
          }
          break;
        }
      }

      if (keep) {
        const pos = this.getPacketPosition(p, layout);
        p.trail.push(pos);
        if (p.trail.length > 7) {
          p.trail.shift();
        }
        nextPackets.push(p);
      }
    }

    this.packets = nextPackets;

    // Update pulse rings
    const nextPulses: PulseEffect[] = [];
    for (const pulse of this.pulses) {
      pulse.radius += dt * 42;
      const lifeRemaining = Math.max(0, 1 - pulse.radius / pulse.maxRadius);
      pulse.alpha = Math.min(pulse.alpha - dt * 1.35, lifeRemaining);
      if (pulse.alpha > 0.02 && pulse.radius < pulse.maxRadius) {
        nextPulses.push(pulse);
      }
    }
    this.pulses = nextPulses;
  }

  private getPacketPosition(p: FramePacket, layout: PipeLayout): { x: number; y: number } {
    const { bitstream, decoder, gpu, display, cpu, mainY, downPipeX, upPipeX } = layout;

    switch (p.stage) {
      case 'to-decoder': {
        const x0 = bitstream.x + bitstream.w - 4;
        const x1 = decoder.x + 4;
        return { x: x0 + (x1 - x0) * p.progress, y: mainY };
      }
      case 'decoding': {
        const x0 = decoder.x + 10;
        const x1 = decoder.x + decoder.w - 10;
        return { x: x0 + (x1 - x0) * p.progress, y: mainY + 14 };
      }
      case 'to-gpu': {
        const x0 = decoder.x + decoder.w;
        const x1 = gpu.x;
        return { x: x0 + (x1 - x0) * p.progress, y: mainY };
      }
      case 'detour-down': {
        // Elbow from decoder right edge -> downPipeX -> cpu top
        const startX = decoder.x + decoder.w;
        const endY = cpu.y + 10;
        if (p.progress < 0.25) {
          const t = p.progress / 0.25;
          return { x: startX + (downPipeX - startX) * t, y: mainY };
        }
        const t = (p.progress - 0.25) / 0.75;
        return { x: downPipeX, y: mainY + (endY - mainY) * t };
      }
      case 'cpu-queue': {
        const x0 = cpu.x + 26;
        const x1 = cpu.x + cpu.w - 26;
        return { x: x0 + (x1 - x0) * p.progress, y: cpu.y + cpu.h * 0.64 };
      }
      case 'detour-up': {
        const startY = cpu.y + 8;
        const endY = gpu.y + gpu.h;
        if (p.progress < 0.78) {
          const t = p.progress / 0.78;
          return { x: upPipeX, y: startY + (endY - startY) * t };
        }
        const t = (p.progress - 0.78) / 0.22;
        return { x: upPipeX, y: endY + (mainY - endY) * t };
      }
      case 'gpu-process': {
        const x0 = gpu.x + 12;
        const x1 = gpu.x + gpu.w - 12;
        return { x: x0 + (x1 - x0) * p.progress, y: mainY };
      }
      case 'to-display': {
        const x0 = gpu.x + gpu.w;
        const x1 = display.x + display.w * 0.48;
        return { x: x0 + (x1 - x0) * p.progress, y: mainY };
      }
      case 'bouncing': {
        return { x: p.bounceX, y: p.bounceY };
      }
    }
  }

  private render(): void {
    const ctx = this.ctx;
    const layout = this.computeLayout();
    const { w, h } = layout;

    ctx.save();
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);

    // Background obsidian fill
    ctx.fillStyle = PALETTE.bg;
    ctx.fillRect(0, 0, w, h);

    // Subtle Swiss engineering dot grid
    ctx.fillStyle = 'rgba(148, 163, 184, 0.08)';
    for (let gx = 16; gx < w; gx += 24) {
      for (let gy = 16; gy < h; gy += 24) {
        ctx.fillRect(gx, gy, 1, 1);
      }
    }

    this.drawTopTelemetry(ctx, layout);
    this.drawPipes(ctx, layout);
    this.drawBitstreamStation(ctx, layout);
    this.drawDecoderStation(ctx, layout);
    this.drawGpuStation(ctx, layout);
    this.drawDisplayStation(ctx, layout);
    this.drawCpuHeapBox(ctx, layout);
    this.drawPackets(ctx, layout);
    this.drawPulses(ctx);
    this.drawExhaustedBannerIfNeeded(ctx, layout);

    ctx.restore();
  }

  private drawTopTelemetry(ctx: CanvasRenderingContext2D, layout: PipeLayout): void {
    const { w } = layout;
    const { active, leaked } = this.countSlots();
    const poolUsed = Math.min(POOL_CAPACITY, active + leaked);
    const exhausted = this.mode === 'leak' && leaked >= POOL_CAPACITY;

    const busValue = Math.round(this.displayedBusMBs);
    const fpsValue = Math.max(0, Math.round(this.displayedFps));

    const y = 11;
    const pillH = 20;

    // Left title tag
    ctx.font = `600 9.5px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.muted;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText('ZERO-COPY VIDEO PIPELINE', layout.bitstream.x, y + pillH * 0.5);

    // Right status pills
    const busColor = busValue > 80 ? PALETTE.crimson : PALETTE.emerald;
    const poolColor =
      exhausted || leaked >= 6
        ? PALETTE.crimson
        : leaked > 0
          ? PALETTE.amber
          : PALETTE.cyan;
    const fpsColor =
      this.mode === 'zero-copy'
        ? PALETTE.emerald
        : this.mode === 'readback'
          ? PALETTE.crimson
          : exhausted
            ? PALETTE.crimson
            : PALETTE.amber;

    const fpsLabel =
      this.mode === 'zero-copy'
        ? `${fpsValue} fps · 0 drops`
        : this.mode === 'readback'
          ? `~${fpsValue} fps · STALL`
          : exhausted
            ? `0 fps · BLOCKED`
            : `${fpsValue} fps · leaking`;

    const poolLabel = exhausted ? `POOL ${POOL_CAPACITY}/${POOL_CAPACITY} FULL!` : `POOL ${poolUsed}/${POOL_CAPACITY}`;
    const busLabel = `BUS ${busValue} MB/s`;

    const pills = [
      { text: fpsLabel, color: fpsColor },
      { text: poolLabel, color: poolColor },
      { text: busLabel, color: busColor },
    ];

    ctx.font = `600 10px ${FONT_MONO}`;
    let cursorX = w - layout.bitstream.x;

    for (const pill of pills) {
      const textW = ctx.measureText(pill.text).width;
      const pillW = textW + 16;
      cursorX -= pillW;
      roundedRectPath(ctx, cursorX, y, pillW, pillH, 5);
      ctx.fillStyle = PALETTE.cardDeep;
      ctx.fill();
      ctx.strokeStyle =
        pill.color === PALETTE.crimson
          ? 'rgba(251, 113, 133, 0.55)'
          : pill.color === PALETTE.amber
            ? 'rgba(251, 191, 36, 0.45)'
            : 'rgba(148, 163, 184, 0.22)';
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = pill.color;
      ctx.textAlign = 'center';
      ctx.fillText(pill.text, cursorX + pillW * 0.5, y + pillH * 0.5 + 0.5);

      cursorX -= 6;
    }
  }

  private drawPipes(ctx: CanvasRenderingContext2D, layout: PipeLayout): void {
    const { bitstream, decoder, gpu, display, cpu, mainY, downPipeX, upPipeX } = layout;
    const isReadback = this.mode === 'readback';
    const { leaked } = this.countSlots();
    const isBlocked = this.mode === 'leak' && leaked >= POOL_CAPACITY;

    // 1. BITSTREAM -> HW DECODER pipe
    this.drawHorizontalPipe(
      ctx,
      bitstream.x + bitstream.w,
      decoder.x,
      mainY,
      isBlocked ? 'rgba(251, 113, 133, 0.55)' : 'rgba(56, 189, 248, 0.38)',
      false,
    );

    // 2. HW DECODER -> GPU VRAM direct pipe
    this.drawHorizontalPipe(
      ctx,
      decoder.x + decoder.w,
      gpu.x,
      mainY,
      isReadback
        ? 'rgba(148, 163, 184, 0.16)'
        : isBlocked
          ? 'rgba(148, 163, 184, 0.16)'
          : 'rgba(52, 211, 153, 0.55)',
      isReadback,
    );

    // 3. GPU VRAM -> DISPLAY pipe
    this.drawHorizontalPipe(
      ctx,
      gpu.x + gpu.w,
      display.x,
      mainY,
      isReadback
        ? 'rgba(251, 191, 36, 0.4)'
        : isBlocked
          ? 'rgba(148, 163, 184, 0.16)'
          : 'rgba(52, 211, 153, 0.55)',
      false,
    );

    // 4. PCIe / UMA dashed vertical bus pipes down to CPU HEAP and back up to GPU VRAM
    ctx.save();
    ctx.lineWidth = isReadback ? 2 : 1.25;
    ctx.setLineDash([5, 4]);
    ctx.lineDashOffset = isReadback ? -this.dashOffset : 0;
    ctx.strokeStyle = isReadback
      ? 'rgba(251, 113, 133, 0.85)'
      : 'rgba(139, 155, 180, 0.28)';

    // Down pipe (HW Decoder/GPU junction -> CPU HEAP)
    ctx.beginPath();
    ctx.moveTo(downPipeX, mainY);
    ctx.lineTo(downPipeX, cpu.y);
    ctx.stroke();

    // Up pipe (CPU HEAP -> GPU VRAM bottom)
    ctx.lineDashOffset = isReadback ? this.dashOffset : 0;
    ctx.strokeStyle = isReadback
      ? 'rgba(251, 191, 36, 0.72)'
      : 'rgba(139, 155, 180, 0.22)';
    ctx.beginPath();
    ctx.moveTo(upPipeX, cpu.y);
    ctx.lineTo(upPipeX, gpu.y + gpu.h);
    ctx.stroke();
    ctx.restore();

    // Tiny directional arrowheads on PCIe/UMA bus
    this.drawArrowHead(
      ctx,
      downPipeX,
      cpu.y - 2,
      Math.PI * 0.5,
      isReadback ? PALETTE.crimson : 'rgba(139, 155, 180, 0.35)',
    );
    this.drawArrowHead(
      ctx,
      upPipeX,
      gpu.y + gpu.h + 2,
      -Math.PI * 0.5,
      isReadback ? PALETTE.amber : 'rgba(139, 155, 180, 0.3)',
    );

    // Label on the vertical bus pipe
    const busMidX = (downPipeX + upPipeX) * 0.5;
    const busMidY = (gpu.y + gpu.h + cpu.y) * 0.5;
    ctx.font = `600 9.5px ${FONT_MONO}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = isReadback ? PALETTE.crimson : PALETTE.muted;
    ctx.fillText('PCIe / UMA Bus', busMidX, busMidY - 6);
    ctx.font = `500 9px ${FONT_MONO}`;
    ctx.fillStyle = isReadback ? 'rgba(251, 113, 133, 0.92)' : 'rgba(139, 155, 180, 0.58)';
    ctx.fillText(
      isReadback ? '498 MB/s · STALL' : '0 MB/s (bypassed)',
      busMidX,
      busMidY + 6,
    );
  }

  private drawHorizontalPipe(
    ctx: CanvasRenderingContext2D,
    x0: number,
    x1: number,
    y: number,
    color: string,
    dashed: boolean,
  ): void {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    if (dashed) {
      ctx.setLineDash([4, 4]);
    }
    ctx.beginPath();
    ctx.moveTo(x0, y);
    ctx.lineTo(x1 - 5, y);
    ctx.stroke();
    ctx.restore();

    this.drawArrowHead(ctx, x1 - 2, y, 0, color);
  }

  private drawArrowHead(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    angle: number,
    color: string,
  ): void {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(angle);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(-6, -3.5);
    ctx.lineTo(-6, 3.5);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  private drawStationCard(
    ctx: CanvasRenderingContext2D,
    box: BoxRect,
    title: string,
    subtitle: string,
    accentColor: string,
    borderHighlight?: string,
  ): void {
    roundedRectPath(ctx, box.x, box.y, box.w, box.h, 7);
    ctx.fillStyle = PALETTE.card;
    ctx.fill();
    ctx.strokeStyle = borderHighlight ?? PALETTE.border;
    ctx.lineWidth = 1;
    ctx.stroke();

    // Top subtle hairline accent
    ctx.fillStyle = accentColor;
    ctx.fillRect(box.x + 8, box.y, Math.max(0, box.w - 16), 1.5);

    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.font = `700 10.5px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.text;
    ctx.fillText(title, box.x + 10, box.y + 9);

    ctx.font = `500 9.5px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.muted;
    ctx.fillText(subtitle, box.x + 10, box.y + 23);
  }

  private drawBitstreamStation(ctx: CanvasRenderingContext2D, layout: PipeLayout): void {
    const { bitstream } = layout;
    this.drawStationCard(
      ctx,
      bitstream,
      'BITSTREAM',
      'H.264 / AV1 NALs',
      PALETTE.cyan,
    );

    // Animated incoming compressed NAL unit bars inside the lower half
    const barAreaX = bitstream.x + 10;
    const barAreaY = bitstream.y + 46;
    const barAreaW = bitstream.w - 20;
    const barAreaH = 38;

    roundedRectPath(ctx, barAreaX, barAreaY, barAreaW, barAreaH, 4);
    ctx.fillStyle = PALETTE.cardDeep;
    ctx.fill();
    ctx.strokeStyle = PALETTE.borderSoft;
    ctx.lineWidth = 1;
    ctx.stroke();

    const barCount = 12;
    const step = (barAreaW - 10) / barCount;
    for (let i = 0; i < barCount; i++) {
      const phase = this.elapsed * 3.6 - i * 0.55;
      const isKeyframe = i % 5 === 0;
      const norm = isKeyframe ? 0.85 : 0.25 + 0.45 * (0.5 + 0.5 * Math.sin(phase));
      const bh = Math.max(4, norm * (barAreaH - 12));
      const bx = barAreaX + 5 + i * step;
      const by = barAreaY + barAreaH - 5 - bh;
      ctx.fillStyle = isKeyframe
        ? 'rgba(56, 189, 248, 0.78)'
        : 'rgba(56, 189, 248, 0.34)';
      ctx.fillRect(bx, by, Math.max(2, step - 3), bh);
    }

    // Subtle annotation below BITSTREAM: ← RTCRtpScriptTransform hooks here
    const hookX = bitstream.x + bitstream.w * 0.26;
    const hookTopY = bitstream.y + bitstream.h;
    const hookTextY = hookTopY + 18;

    ctx.save();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.38)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(hookX, hookTopY + 2);
    ctx.lineTo(hookX, hookTextY);
    ctx.stroke();

    ctx.fillStyle = PALETTE.cyan;
    ctx.beginPath();
    ctx.arc(hookX, hookTopY + 2, 2.2, 0, Math.PI * 2);
    ctx.fill();

    ctx.font = `500 9px ${FONT_MONO}`;
    ctx.fillStyle = 'rgba(139, 155, 180, 0.88)';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText('← RTCRtpScriptTransform hooks here', hookX + 5, hookTextY);
    ctx.restore();
  }

  private drawDecoderStation(ctx: CanvasRenderingContext2D, layout: PipeLayout): void {
    const { decoder } = layout;
    const { active, leaked } = this.countSlots();
    const used = Math.min(POOL_CAPACITY, active + leaked);
    const exhausted = this.mode === 'leak' && leaked >= POOL_CAPACITY;

    const accent = exhausted
      ? PALETTE.crimson
      : leaked > 0
        ? PALETTE.amber
        : PALETTE.cyan;
    const borderColor = exhausted
      ? 'rgba(251, 113, 133, 0.72)'
      : leaked > 0
        ? 'rgba(251, 191, 36, 0.45)'
        : PALETTE.border;

    this.drawStationCard(
      ctx,
      decoder,
      'HW DECODER',
      'OS Surface Pool (8 slots)',
      accent,
      borderColor,
    );

    // Top-right pool occupancy badge inside HW DECODER card
    const badgeText = exhausted ? '8/8 FULL!' : `${used}/${POOL_CAPACITY}`;
    ctx.font = `700 9.5px ${FONT_MONO}`;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'top';
    ctx.fillStyle = accent;
    ctx.fillText(badgeText, decoder.x + decoder.w - 10, decoder.y + 9);

    // 8 visual slot cells representing the OS hardware decoder surface pool
    const pad = 10;
    const slotGap = 4;
    const gridX = decoder.x + pad;
    const gridY = decoder.y + 44;
    const gridW = decoder.w - pad * 2;
    const slotW = (gridW - slotGap * (POOL_CAPACITY - 1)) / POOL_CAPACITY;
    const slotH = 42;

    for (let i = 0; i < POOL_CAPACITY; i++) {
      const slot = this.slots[i];
      const sx = gridX + i * (slotW + slotGap);
      const sy = gridY;

      roundedRectPath(ctx, sx, sy, slotW, slotH, 3.5);
      ctx.fillStyle = PALETTE.cardDeep;
      ctx.fill();

      if (slot.fill > 0.02) {
        const fillH = Math.max(3, (slotH - 4) * slot.fill);
        const fy = sy + slotH - 2 - fillH;
        const isDanger = slot.state === 'leaked' && (i >= 5 || exhausted);
        const fillColor =
          slot.state === 'leaked'
            ? isDanger
              ? PALETTE.crimson
              : PALETTE.amber
            : PALETTE.cyan;

        ctx.save();
        roundedRectPath(ctx, sx + 2, fy, slotW - 4, fillH, 2);
        ctx.fillStyle = fillColor;
        ctx.globalAlpha =
          slot.state === 'leaked' && exhausted
            ? 0.78 + 0.22 * Math.sin(this.elapsed * 8 + i * 0.4)
            : 0.85;
        ctx.fill();
        ctx.restore();
      }

      // Release flash (.close() confirmation pulse)
      if (slot.releaseFlash > 0.02) {
        ctx.save();
        roundedRectPath(ctx, sx, sy, slotW, slotH, 3.5);
        ctx.strokeStyle = PALETTE.emerald;
        ctx.globalAlpha = slot.releaseFlash;
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.restore();
      }

      // Cell hairline border (brightens briefly when a slot first locks/leaks)
      const freshLock = slot.state === 'leaked' && slot.lockAge < 0.35;
      roundedRectPath(ctx, sx, sy, slotW, slotH, 3.5);
      ctx.strokeStyle =
        slot.state === 'leaked'
          ? freshLock
            ? '#f8fafc'
            : i >= 5 || exhausted
              ? 'rgba(251, 113, 133, 0.75)'
              : 'rgba(251, 191, 36, 0.65)'
          : slot.state === 'active'
            ? 'rgba(56, 189, 248, 0.65)'
            : 'rgba(148, 163, 184, 0.16)';
      ctx.lineWidth = freshLock ? 1.5 : 1;
      ctx.stroke();

      // Tiny slot index / lock indicator
      ctx.font = `600 8px ${FONT_MONO}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle =
        slot.state === 'leaked'
          ? '#07080c'
          : slot.state === 'active'
            ? '#07080c'
            : 'rgba(139, 155, 180, 0.5)';
      ctx.fillText(
        slot.state === 'leaked' ? '×' : String(i + 1),
        sx + slotW * 0.5,
        sy + slotH * 0.5 + 0.5,
      );
    }
  }

  private drawGpuStation(ctx: CanvasRenderingContext2D, layout: PipeLayout): void {
    const { gpu } = layout;
    const isZero = this.mode === 'zero-copy';
    const isReadback = this.mode === 'readback';

    this.drawStationCard(
      ctx,
      gpu,
      'GPU VRAM',
      'GPUExternalTexture → WGSL',
      isZero ? PALETTE.emerald : isReadback ? PALETTE.amber : PALETTE.cyan,
    );

    // Subtle texture-handle visualizer inside GPU VRAM
    const innerX = gpu.x + 10;
    const innerY = gpu.y + 46;
    const innerW = gpu.w - 20;
    const innerH = 38;

    roundedRectPath(ctx, innerX, innerY, innerW, innerH, 4);
    ctx.fillStyle = PALETTE.cardDeep;
    ctx.fill();
    ctx.strokeStyle = isZero
      ? 'rgba(52, 211, 153, 0.28)'
      : isReadback
        ? 'rgba(251, 191, 36, 0.28)'
        : PALETTE.borderSoft;
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.font = `600 9.5px ${FONT_MONO}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = isZero
      ? PALETTE.emerald
      : isReadback
        ? PALETTE.amber
        : PALETTE.muted;

    const statusText = isZero
      ? 'importExternalTexture()'
      : isReadback
        ? 'copyExternalImage (re-upload)'
        : 'waiting for surfaces…';
    ctx.fillText(statusText, innerX + innerW * 0.5, innerY + innerH * 0.5 - 5);

    ctx.font = `500 8.5px ${FONT_MONO}`;
    ctx.fillStyle = 'rgba(139, 155, 180, 0.72)';
    const subStatus = isZero
      ? 'direct GPU handle · 0 copies'
      : isReadback
        ? 'GPU ↔ CPU roundtrip'
        : 'WGSL shader idle on stall';
    ctx.fillText(subStatus, innerX + innerW * 0.5, innerY + innerH * 0.5 + 8);
  }

  private drawDisplayStation(ctx: CanvasRenderingContext2D, layout: PipeLayout): void {
    const { display } = layout;
    const { leaked } = this.countSlots();
    const exhausted = this.mode === 'leak' && leaked >= POOL_CAPACITY;
    const isStalling = this.mode === 'readback' || exhausted;

    const accent =
      this.mode === 'zero-copy'
        ? PALETTE.emerald
        : this.stallFlash > 0.2 || exhausted
          ? PALETTE.crimson
          : PALETTE.amber;

    this.drawStationCard(
      ctx,
      display,
      'DISPLAY',
      '60–120 Hz',
      accent,
      this.stallFlash > 0.35 || exhausted ? 'rgba(251, 113, 133, 0.65)' : PALETTE.border,
    );

    const innerX = display.x + 10;
    const innerY = display.y + 46;
    const innerW = display.w - 20;
    const innerH = 38;

    roundedRectPath(ctx, innerX, innerY, innerW, innerH, 4);
    ctx.fillStyle = PALETTE.cardDeep;
    ctx.fill();
    ctx.strokeStyle = PALETTE.borderSoft;
    ctx.lineWidth = 1;
    ctx.stroke();

    // Live FPS readout inside Display box
    const fpsInt = Math.max(0, Math.round(this.displayedFps));
    ctx.font = `700 13px ${FONT_MONO}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = accent;

    if (this.mode === 'readback' && this.stallFlash > 0.45) {
      ctx.fillText('STALL', innerX + innerW * 0.5, innerY + innerH * 0.5 - 5);
    } else if (exhausted) {
      ctx.fillText('FROZEN', innerX + innerW * 0.5, innerY + innerH * 0.5 - 5);
    } else {
      ctx.fillText(`${fpsInt} fps`, innerX + innerW * 0.5, innerY + innerH * 0.5 - 5);
    }

    ctx.font = `500 8.5px ${FONT_MONO}`;
    ctx.fillStyle = isStalling ? 'rgba(251, 113, 133, 0.85)' : 'rgba(52, 211, 153, 0.8)';
    const sub =
      this.mode === 'zero-copy'
        ? '0 drops · locked'
        : this.mode === 'readback'
          ? `${this.dropCount} missed deadlines`
          : exhausted
            ? 'starved by decoder'
            : `${POOL_CAPACITY - leaked} surfaces left`;
    ctx.fillText(sub, innerX + innerW * 0.5, innerY + innerH * 0.5 + 9);

    // Subtle arrival pulse glow bar along the left inside edge of DISPLAY
    if (this.displayPulse > 0.04) {
      ctx.save();
      ctx.fillStyle = this.displayPulseColor;
      ctx.globalAlpha = this.displayPulse * 0.4;
      roundedRectPath(ctx, innerX + 1, innerY + 1, innerW - 2, innerH - 2, 3);
      ctx.fill();
      ctx.restore();
    }
  }

  private drawCpuHeapBox(ctx: CanvasRenderingContext2D, layout: PipeLayout): void {
    const { cpu } = layout;
    const isReadback = this.mode === 'readback';

    let queued = 0;
    for (const p of this.packets) {
      if (p.stage === 'cpu-queue') queued++;
    }

    roundedRectPath(ctx, cpu.x, cpu.y, cpu.w, cpu.h, 7);
    ctx.fillStyle = isReadback ? 'rgba(30, 12, 22, 0.92)' : PALETTE.card;
    ctx.fill();
    ctx.strokeStyle = isReadback ? 'rgba(251, 113, 133, 0.72)' : PALETTE.border;
    ctx.lineWidth = 1;
    ctx.stroke();

    // Header row
    ctx.font = `700 10px ${FONT_MONO}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillStyle = isReadback ? PALETTE.text : PALETTE.muted;
    ctx.fillText('CPU HEAP (Canvas2D)', cpu.x + 10, cpu.y + 8);

    ctx.font = `600 9.5px ${FONT_MONO}`;
    ctx.textAlign = 'right';
    ctx.fillStyle = isReadback ? PALETTE.crimson : 'rgba(139, 155, 180, 0.55)';
    ctx.fillText(
      isReadback ? `QUEUE ${queued} · 8.3 MB/f` : 'IDLE (0 copies)',
      cpu.x + cpu.w - 10,
      cpu.y + 8,
    );

    // Inner RGBA staging queue strip
    const stripX = cpu.x + 10;
    const stripY = cpu.y + 25;
    const stripW = cpu.w - 20;
    const stripH = 19;

    roundedRectPath(ctx, stripX, stripY, stripW, stripH, 4);
    ctx.fillStyle = PALETTE.cardDeep;
    ctx.fill();
    ctx.strokeStyle = isReadback
      ? 'rgba(251, 113, 133, 0.35)'
      : 'rgba(148, 163, 184, 0.12)';
    ctx.stroke();

    if (!isReadback) {
      ctx.font = `500 8.5px ${FONT_MONO}`;
      ctx.fillStyle = 'rgba(139, 155, 180, 0.45)';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(
        'No getImageData() pixel readbacks active',
        stripX + stripW * 0.5,
        stripY + stripH * 0.5 + 0.5,
      );
    } else {
      // Visual crimson queue cells showing backlogged RGBA pixel buffers
      const blocks = Math.min(6, Math.max(1, queued));
      const bw = Math.min(38, (stripW - 16) / 6 - 4);
      for (let i = 0; i < blocks; i++) {
        const bx = stripX + 6 + i * (bw + 4);
        roundedRectPath(ctx, bx, stripY + 3, bw, stripH - 6, 2.5);
        ctx.fillStyle = 'rgba(251, 113, 133, 0.32)';
        ctx.fill();
        ctx.strokeStyle = 'rgba(251, 113, 133, 0.8)';
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }
  }

  private drawPackets(ctx: CanvasRenderingContext2D, layout: PipeLayout): void {
    for (const p of this.packets) {
      const pos = this.getPacketPosition(p, layout);

      // Motion trail
      if (p.trail.length > 1) {
        for (let i = 0; i < p.trail.length - 1; i++) {
          const pt = p.trail[i];
          const ratio = (i + 1) / p.trail.length;
          ctx.save();
          ctx.globalAlpha = ratio * 0.32 * p.alpha;
          ctx.fillStyle = p.color;
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, 2.5 + ratio * 2.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }
      }

      // Outer radial glow
      ctx.save();
      ctx.globalAlpha = p.alpha;
      const grad = ctx.createRadialGradient(pos.x, pos.y, 1, pos.x, pos.y, 12);
      grad.addColorStop(0, p.color);
      grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, 12, 0, Math.PI * 2);
      ctx.fill();

      // Core glowing frame pill
      ctx.fillStyle = p.color;
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, 4.4, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#f8fafc';
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, 1.7, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }

  private drawPulses(ctx: CanvasRenderingContext2D): void {
    for (const pulse of this.pulses) {
      ctx.save();
      ctx.globalAlpha = Math.max(0, pulse.alpha);
      ctx.strokeStyle = pulse.color;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(pulse.x, pulse.y, pulse.radius, 0, Math.PI * 2);
      ctx.stroke();

      if (pulse.label) {
        ctx.font = `700 9px ${FONT_MONO}`;
        ctx.fillStyle = pulse.color;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillText(pulse.label, pulse.x, pulse.y - pulse.radius * 0.65 - 2);
      }
      ctx.restore();
    }
  }

  private drawExhaustedBannerIfNeeded(
    ctx: CanvasRenderingContext2D,
    layout: PipeLayout,
  ): void {
    const { leaked } = this.countSlots();
    if (this.mode !== 'leak' || leaked < POOL_CAPACITY) return;

    const bannerW = Math.min(layout.w - 36, 384);
    const bannerH = 30;
    const bx = (layout.w - bannerW) * 0.5;
    const by = layout.cpu.y + (layout.cpu.h - bannerH) * 0.5;

    const pulse = 0.78 + 0.22 * Math.sin(this.elapsed * 7);

    ctx.save();
    roundedRectPath(ctx, bx, by, bannerW, bannerH, 6);
    ctx.fillStyle = 'rgba(30, 10, 18, 0.96)';
    ctx.fill();
    ctx.strokeStyle = `rgba(251, 113, 133, ${pulse.toFixed(2)})`;
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.font = `700 10.5px ${FONT_MONO}`;
    ctx.fillStyle = PALETTE.crimson;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(
      'DECODER POOL EXHAUSTED — CALL .close()',
      bx + bannerW * 0.5,
      by + bannerH * 0.5 + 0.5,
    );
    ctx.restore();
  }
}
