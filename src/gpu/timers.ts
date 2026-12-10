// Non-blocking GPUQuerySet timestamp ring buffer for full-frame AND per-pass profiling.
//
// Layout per ring slot (32 timestamp queries = 256 bytes, exact WebGPU resolveQuerySet alignment!):
//   Queries [0, 1]         -> Full fast-lane span (beginning of ingest/synth -> end of render)
//   Queries [2 + 2k, 3 + 2k] -> Up to 15 per-node pass intervals (k = 0..14)
//
// Because 32 * 8 bytes = 256 bytes, each ring slot is naturally 256-byte aligned with zero wasted stride.
// Note: Browsers quantize WebGPU timestamps (~100us) for timing side-channel mitigation.

const RING_SLOTS = 3;
const QUERIES_PER_SLOT = 32; // 1 full-frame pair + 15 per-node pass pairs
const MAX_NAMED_PASSES = 15;
const RESOLVE_STRIDE = QUERIES_PER_SLOT * 8; // 256 bytes (WebGPU spec required alignment)

export interface TimerFrameSession {
  slot: number;
  firstPassWrites?: GPUComputePassTimestampWrites;
  finalPassWrites?: GPURenderPassTimestampWrites;
  passNames: string[];
  allocatePass(name: string): GPUComputePassTimestampWrites | undefined;
  allocateSpan(name: string): {
    beginWrites?: GPUComputePassTimestampWrites;
    endWrites?: GPUComputePassTimestampWrites;
    endRenderWrites?: GPURenderPassTimestampWrites;
  };
  allocateRenderPass(name: string): GPURenderPassTimestampWrites | undefined;
}

export class GpuPassTimer {
  readonly supported: boolean;
  private querySet: GPUQuerySet | null = null;
  private resolveBuf: GPUBuffer | null = null;
  private readbackBufs: GPUBuffer[] = [];
  private inFlight: boolean[] = [];
  private slotPassNames: string[][] = [];
  private slotIndex = 0;
  private latestMs: number | null = null;
  private readonly latestNodeMs = new Map<string, number>();
  private destroyed = false;

  constructor(device: GPUDevice, supported: boolean) {
    this.supported = supported;

    if (!supported) return;

    this.querySet = device.createQuerySet({
      type: 'timestamp',
      count: RING_SLOTS * QUERIES_PER_SLOT,
    });

    this.resolveBuf = device.createBuffer({
      size: RING_SLOTS * RESOLVE_STRIDE,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });

    for (let i = 0; i < RING_SLOTS; i++) {
      this.readbackBufs.push(
        device.createBuffer({
          size: RESOLVE_STRIDE,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        }),
      );
      this.inFlight.push(false);
      this.slotPassNames.push([]);
    }
  }

  /**
   * Starts a non-blocking timestamp recording slot for the current frame.
   * - firstPassWrites / finalPassWrites bracket the entire fast lane.
   * - allocatePass(nodeId) / allocateRenderPass(nodeId) bracket individual composable DAG passes.
   */
  beginSlot(): TimerFrameSession {
    const noop: TimerFrameSession = {
      slot: -1,
      passNames: [],
      allocatePass: () => undefined,
      allocateSpan: () => ({}),
      allocateRenderPass: () => undefined,
    };
    if (this.destroyed || !this.supported || !this.querySet) {
      return noop;
    }
    const slot = this.slotIndex;
    if (this.inFlight[slot]) {
      return noop;
    }
    this.slotIndex = (this.slotIndex + 1) % RING_SLOTS;
    const base = slot * QUERIES_PER_SLOT;
    const passNames: string[] = [];
    this.slotPassNames[slot] = passNames;
    const querySet = this.querySet;

    const allocIndices = (name: string): { beginIdx: number; endIdx: number } | null => {
      if (passNames.length >= MAX_NAMED_PASSES) return null;
      const idx = passNames.length;
      passNames.push(name);
      return {
        beginIdx: base + 2 + idx * 2,
        endIdx: base + 3 + idx * 2,
      };
    };

    return {
      slot,
      passNames,
      firstPassWrites: {
        querySet,
        beginningOfPassWriteIndex: base,
      },
      finalPassWrites: {
        querySet,
        endOfPassWriteIndex: base + 1,
      },
      allocatePass: (name: string) => {
        const pair = allocIndices(name);
        if (!pair) return undefined;
        return {
          querySet,
          beginningOfPassWriteIndex: pair.beginIdx,
          endOfPassWriteIndex: pair.endIdx,
        };
      },
      allocateSpan: (name: string) => {
        const pair = allocIndices(name);
        if (!pair) return {};
        return {
          beginWrites: {
            querySet,
            beginningOfPassWriteIndex: pair.beginIdx,
          },
          endWrites: {
            querySet,
            endOfPassWriteIndex: pair.endIdx,
          },
          endRenderWrites: {
            querySet,
            endOfPassWriteIndex: pair.endIdx,
          },
        };
      },
      allocateRenderPass: (name: string) => {
        const pair = allocIndices(name);
        if (!pair) return undefined;
        return {
          querySet,
          beginningOfPassWriteIndex: pair.beginIdx,
          endOfPassWriteIndex: pair.endIdx,
        };
      },
    };
  }

  /** Encodes resolve + copy into the slot's staging buffer before queue.submit. */
  resolve(encoder: GPUCommandEncoder, session: TimerFrameSession): void {
    const slot = session.slot;
    if (this.destroyed || !this.supported || slot < 0 || !this.querySet || !this.resolveBuf) return;
    const base = slot * QUERIES_PER_SLOT;
    const count = 2 + session.passNames.length * 2;
    const dstOffset = slot * RESOLVE_STRIDE;
    encoder.resolveQuerySet(this.querySet, base, count, this.resolveBuf, dstOffset);
    encoder.copyBufferToBuffer(this.resolveBuf, dstOffset, this.readbackBufs[slot], 0, count * 8);
  }

  /** Kicks off an async readback after queue.submit without blocking the frame loop. */
  scheduleRead(session: TimerFrameSession): void {
    const slot = session.slot;
    if (this.destroyed || !this.supported || slot < 0) return;
    const buf = this.readbackBufs[slot];
    const passNames = [...session.passNames];
    this.inFlight[slot] = true;
    buf
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        if (this.destroyed) {
          try { buf.unmap(); } catch { /* already destroyed */ }
          this.inFlight[slot] = false;
          return;
        }
        const raw = new BigUint64Array(buf.getMappedRange());
        const startNs = raw[0];
        const endNs = raw[1];
        if (endNs > startNs) {
          const ms = Number(endNs - startNs) / 1_000_000;
          this.latestMs = this.latestMs === null ? ms : this.latestMs * 0.85 + ms * 0.15;
        }
        const activeNames = new Set(passNames);
        for (let i = 0; i < passNames.length; i++) {
          const pStart = raw[2 + i * 2];
          const pEnd = raw[3 + i * 2];
          if (pEnd >= pStart) {
            const pMs = Number(pEnd - pStart) / 1_000_000;
            const name = passNames[i];
            const prev = this.latestNodeMs.get(name);
            this.latestNodeMs.set(name, prev === undefined ? pMs : prev * 0.8 + pMs * 0.2);
          }
        }
        // Evict stale node timings no longer in the schedule
        for (const k of this.latestNodeMs.keys()) {
          if (!activeNames.has(k)) this.latestNodeMs.delete(k);
        }
        buf.unmap();
        this.inFlight[slot] = false;
      })
      .catch(() => {
        this.inFlight[slot] = false;
      });
  }

  get lastMs(): number | null {
    return this.latestMs;
  }

  getNodeMsSnapshot(): Record<string, number> {
    const out: Record<string, number> = {};
    for (const [k, v] of this.latestNodeMs.entries()) {
      out[k] = v;
    }
    return out;
  }

  destroy(): void {
    this.destroyed = true;
    this.querySet?.destroy();
    this.querySet = null;
    this.resolveBuf?.destroy();
    this.resolveBuf = null;
    for (const b of this.readbackBufs) b.destroy();
    this.readbackBufs = [];
  }
}
