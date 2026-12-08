// Non-blocking GPUQuerySet timestamp ring buffer for fast-lane pass profiling.
// Note: Browsers quantize WebGPU timestamps (~100us) for timing side-channel mitigation.

const RING_SLOTS = 3;
const QUERIES_PER_SLOT = 2; // begin + end of fast-lane compute/render span
const RESOLVE_STRIDE = 256; // WebGPU spec: resolveQuerySet destinationOffset must be 256-byte aligned

export class GpuPassTimer {
  readonly supported: boolean;
  private querySet: GPUQuerySet | null = null;
  private resolveBuf: GPUBuffer | null = null;
  private readbackBufs: GPUBuffer[] = [];
  private inFlight: boolean[] = [];
  private slotIndex = 0;
  private latestMs: number | null = null;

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
          size: QUERIES_PER_SLOT * 8,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        }),
      );
      this.inFlight.push(false);
    }
  }

  /**
   * Returns split timestampWrites descriptors spanning the ENTIRE fast lane:
   * - firstPassWrites attaches beginningOfPassWriteIndex to the first compute pass (ingest/synth)
   * - finalPassWrites attaches endOfPassWriteIndex to the final render pass
   */
  beginSlot(): {
    slot: number;
    firstPassWrites?: GPUComputePassTimestampWrites;
    finalPassWrites?: GPURenderPassTimestampWrites;
  } {
    if (!this.supported || !this.querySet) {
      return { slot: -1 };
    }
    const slot = this.slotIndex;
    if (this.inFlight[slot]) {
      return { slot: -1 };
    }
    this.slotIndex = (this.slotIndex + 1) % RING_SLOTS;
    const base = slot * QUERIES_PER_SLOT;
    return {
      slot,
      firstPassWrites: {
        querySet: this.querySet,
        beginningOfPassWriteIndex: base,
      },
      finalPassWrites: {
        querySet: this.querySet,
        endOfPassWriteIndex: base + 1,
      },
    };
  }

  /** Encodes resolve + copy into the slot's staging buffer before queue.submit. */
  resolve(encoder: GPUCommandEncoder, slot: number): void {
    if (!this.supported || slot < 0 || !this.querySet || !this.resolveBuf) return;
    const base = slot * QUERIES_PER_SLOT;
    const dstOffset = slot * RESOLVE_STRIDE;
    encoder.resolveQuerySet(this.querySet, base, QUERIES_PER_SLOT, this.resolveBuf, dstOffset);
    encoder.copyBufferToBuffer(this.resolveBuf, dstOffset, this.readbackBufs[slot], 0, QUERIES_PER_SLOT * 8);
  }

  /** Kicks off an async readback after queue.submit without blocking the frame loop. */
  scheduleRead(slot: number): void {
    if (!this.supported || slot < 0) return;
    const buf = this.readbackBufs[slot];
    this.inFlight[slot] = true;
    buf
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        const raw = new BigUint64Array(buf.getMappedRange());
        const startNs = raw[0];
        const endNs = raw[1];
        if (endNs >= startNs) {
          const ms = Number(endNs - startNs) / 1_000_000;
          this.latestMs = this.latestMs === null ? ms : this.latestMs * 0.85 + ms * 0.15;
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

  destroy(): void {
    this.querySet?.destroy();
    this.resolveBuf?.destroy();
    for (const b of this.readbackBufs) b.destroy();
  }
}
