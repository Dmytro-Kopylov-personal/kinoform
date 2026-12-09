// Cross-Domain Scalar Modulation Bus.
//
// Extracts normalized [0..1] telemetry scalars from:
//   - flowEnergy    : GPU parallel workgroup reduction (fieldReduce.wgsl) over OpticalFlow
//   - depthCentroid : GPU parallel workgroup reduction over DepthField (nearest/mean depth)
//   - poseJoint     : MoveNet keypoint speed & elevation (host-side, zero GPU readback)
//   - boxTracker    : Primary YOLOv8n detection area + confidence (host-side)
//   - audioFft      : Optional Web Audio API AnalyserNode (bass / mid / treble)
//   - lfo           : Phase-continuous sine oscillator
//
// Each active SignalExtractor node applies EMA smoothing and linear [minOut, maxOut] remapping.

import fieldReduceWgsl from '../shaders/fieldReduce.wgsl?raw';
import type { CompiledSignalExtractor } from '../types';
import type { DetectedBox } from '../ml/detectWorkerClient';

const RING_SLOTS = 3;

export class SignalModulationBus {
  private readonly device: GPUDevice;
  private readonly sampler: GPUSampler;
  private readonly reducePipeline: GPUComputePipeline;
  private readonly statsBuf: GPUBuffer;
  private readonly readbackBufs: GPUBuffer[] = [];
  private readonly inFlight: boolean[] = [];
  private slotIdx = 0;

  // Latest async GPU reduction stats: [meanFlow, maxFlow, meanDepth, nearestDepth]
  private gpuStats: [number, number, number, number] = [0, 0, 0.5, 0.5];

  // Host-side pose / audio caches
  private latestPosePoints = new Float32Array(17 * 4);
  private audioCtx: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private audioStream: MediaStream | null = null;
  private audioFreqBuf: Uint8Array<ArrayBuffer> | null = null;
  private audioActive = false;

  // Smoothed outputs keyed by signalExtractor nodeId
  private readonly smoothed = new Map<string, number>();

  constructor(device: GPUDevice, sampler: GPUSampler) {
    this.device = device;
    this.sampler = sampler;
    this.reducePipeline = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: fieldReduceWgsl }),
        entryPoint: 'csMain',
      },
    });
    this.statsBuf = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    for (let i = 0; i < RING_SLOTS; i++) {
      this.readbackBufs.push(
        device.createBuffer({
          size: 16,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        }),
      );
      this.inFlight.push(false);
    }
  }

  get isAudioActive(): boolean {
    return this.audioActive;
  }

  async toggleAudioMic(): Promise<boolean> {
    if (this.audioActive) {
      this.stopAudio();
      return false;
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      video: false,
    });
    const ctx = new AudioContext();
    const src = ctx.createMediaStreamSource(stream);
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 256;
    analyser.smoothingTimeConstant = 0.72;
    src.connect(analyser);

    this.audioStream = stream;
    this.audioCtx = ctx;
    this.analyser = analyser;
    this.audioFreqBuf = new Uint8Array(new ArrayBuffer(analyser.frequencyBinCount));
    this.audioActive = true;
    return true;
  }

  stopAudio(): void {
    this.audioActive = false;
    if (this.audioStream) {
      for (const t of this.audioStream.getTracks()) t.stop();
      this.audioStream = null;
    }
    if (this.audioCtx) {
      void this.audioCtx.close();
      this.audioCtx = null;
    }
    this.analyser = null;
    this.audioFreqBuf = null;
  }

  updatePoseBuffer(keypoints: Float32Array): void {
    if (keypoints.length >= 68) {
      this.latestPosePoints.set(keypoints.subarray(0, 68));
    }
  }

  /**
   * Encodes the 1-workgroup GPU reduction pass (16 bytes) when any flow/depth extractor is active.
   * Returns the ring slot index to schedule async readback after queue.submit(), or -1.
   */
  encodeReduction(
    encoder: GPUCommandEncoder,
    flowTex: GPUTexture,
    depthTex: GPUTexture,
    extractors: readonly CompiledSignalExtractor[],
  ): number {
    const needsGpu = extractors.some(
      (ex) => ex.source === 'flowEnergy' || ex.source === 'depthCentroid',
    );
    if (!needsGpu) return -1;

    const slot = this.slotIdx;
    if (this.inFlight[slot]) return -1;
    this.slotIdx = (this.slotIdx + 1) % RING_SLOTS;

    const bg = this.device.createBindGroup({
      layout: this.reducePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.sampler },
        { binding: 1, resource: flowTex.createView() },
        { binding: 2, resource: depthTex.createView() },
        { binding: 3, resource: { buffer: this.statsBuf } },
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.reducePipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(1, 1);
    pass.end();

    encoder.copyBufferToBuffer(this.statsBuf, 0, this.readbackBufs[slot], 0, 16);
    return slot;
  }

  scheduleReductionRead(slot: number): void {
    if (slot < 0) return;
    const buf = this.readbackBufs[slot];
    this.inFlight[slot] = true;
    buf
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        const view = new Float32Array(buf.getMappedRange());
        this.gpuStats = [view[0], view[1], view[2], view[3]];
        buf.unmap();
        this.inFlight[slot] = false;
      })
      .catch(() => {
        this.inFlight[slot] = false;
      });
  }

  private sampleAudioBand(band: 'bass' | 'mid' | 'treble'): number {
    if (!this.analyser || !this.audioFreqBuf || !this.audioActive) {
      return 0;
    }
    this.analyser.getByteFrequencyData(this.audioFreqBuf);
    const n = this.audioFreqBuf.length;
    const [start, end] =
      band === 'bass'
        ? [1, Math.min(n, 8)]
        : band === 'mid'
          ? [8, Math.min(n, 36)]
          : [36, Math.min(n, 96)];
    let sum = 0;
    let count = 0;
    for (let i = start; i < end; i++) {
      sum += this.audioFreqBuf[i] / 255;
      count += 1;
    }
    return count > 0 ? Math.min(1, (sum / count) * 1.45) : 0;
  }

  /**
   * Computes smoothed, remapped scalar values for all active SignalExtractor nodes.
   */
  evaluate(
    extractors: readonly CompiledSignalExtractor[],
    simTime: number,
    detectedBoxes: readonly DetectedBox[],
  ): Record<string, number> {
    const out: Record<string, number> = {};
    const activeIds = new Set<string>();

    for (const ex of extractors) {
      activeIds.add(ex.nodeId);
      let rawNorm = 0;

      switch (ex.source) {
        case 'flowEnergy':
          rawNorm = Math.min(1, this.gpuStats[0] * 1.35 + this.gpuStats[1] * 0.25);
          break;
        case 'depthCentroid':
          rawNorm = Math.min(1, Math.max(0, this.gpuStats[3] * 0.65 + this.gpuStats[2] * 0.35));
          break;
        case 'poseJoint': {
          const base = Math.max(0, Math.min(16, ex.jointIndex)) * 4;
          const conf = this.latestPosePoints[base + 2];
          const speed = this.latestPosePoints[base + 3];
          const elev = 1.0 - this.latestPosePoints[base + 1];
          rawNorm = conf > 0.2 ? Math.min(1, speed * 5.0 + elev * 0.45) : 0;
          break;
        }
        case 'boxTracker': {
          const primary = detectedBoxes[0];
          if (primary) {
            const area = Math.max(0, (primary.x1 - primary.x0) * (primary.y1 - primary.y0));
            rawNorm = Math.min(1, Math.sqrt(area) * 1.45 * primary.score);
          } else {
            rawNorm = 0;
          }
          break;
        }
        case 'audioFft':
          rawNorm = this.sampleAudioBand(ex.audioBand);
          break;
        case 'lfo':
          rawNorm = 0.5 + 0.5 * Math.sin(simTime * ex.lfoHz * Math.PI * 2);
          break;
      }

      const target = ex.minOut + rawNorm * (ex.maxOut - ex.minOut);
      const prev = this.smoothed.get(ex.nodeId);
      const next = prev === undefined ? target : prev + (target - prev) * ex.smoothing;
      this.smoothed.set(ex.nodeId, next);
      out[ex.nodeId] = next;
    }

    for (const k of this.smoothed.keys()) {
      if (!activeIds.has(k)) this.smoothed.delete(k);
    }

    return out;
  }

  destroy(): void {
    this.stopAudio();
    this.statsBuf.destroy();
    for (const b of this.readbackBufs) b.destroy();
  }
}
