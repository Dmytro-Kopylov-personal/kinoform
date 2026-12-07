import synthWgsl from '../shaders/synth.wgsl?raw';
import blitExternalWgsl from '../shaders/blitExternal.wgsl?raw';
import extractLumaWgsl from '../shaders/extractLuma.wgsl?raw';
import pyramidDownWgsl from '../shaders/pyramidDown.wgsl?raw';
import packDepthWgsl from '../shaders/packDepth.wgsl?raw';
import opticalFlowWgsl from '../shaders/opticalFlow.wgsl?raw';
import accumulateFlowWgsl from '../shaders/accumulateFlow.wgsl?raw';
import depthBoundsWgsl from '../shaders/depthBounds.wgsl?raw';
import unpackDepthWgsl from '../shaders/unpackDepth.wgsl?raw';
import warpDepthWgsl from '../shaders/warpDepth.wgsl?raw';
import renderWgsl from '../shaders/render.wgsl?raw';

import type { GpuContext } from './device';
import { GpuPassTimer } from './timers';
import {
  DEPTH_MODEL_SIZE,
  DepthEngine,
  type DepthModelSize,
  type DepthNaiveResult,
  type DepthZeroCopyResult,
} from '../ml/depthEngine';
import type { DepthWorkerClient, WorkerDepthResult } from '../ml/depthWorkerClient';
import type { VideoSourceManager } from '../media/videoSource';
import { VIEW_MODE_INDEX, type PipelineConfig, type TelemetrySnapshot } from '../types';

const FRAME_W = 960;
const FRAME_H = 540;

// 3-level luminance & flow pyramid dimensions (exact 2x steps)
const PYR_L0_W = 256;
const PYR_L0_H = 144;
const PYR_L1_W = 128;
const PYR_L1_H = 72;
const PYR_L2_W = 64;
const PYR_L2_H = 36;

const DEPTH_TEX_W = 320;
const DEPTH_TEX_H = 180;

function ceilDiv(a: number, b: number): number {
  return Math.ceil(a / b);
}

export class KinoformPipeline {
  private readonly gpu: GpuContext;
  private readonly timer: GpuPassTimer;
  private readonly depthEngine: DepthEngine;
  private readonly workerClient: DepthWorkerClient;
  private readonly source: VideoSourceManager;

  // Compute & Render Pipelines
  private synthPipeline: GPUComputePipeline;
  private blitExternalPipeline: GPUComputePipeline;
  private extractLumaPipeline: GPUComputePipeline;
  private pyramidDownPipeline: GPUComputePipeline;
  private packDepthPipeline: GPUComputePipeline;
  private flowPipeline: GPUComputePipeline;
  private accumFlowPipeline: GPUComputePipeline;
  private resetBoundsPipeline: GPUComputePipeline;
  private reduceBoundsPipeline: GPUComputePipeline;
  private finalizeBoundsPipeline: GPUComputePipeline;
  private unpackDepthPipeline: GPUComputePipeline;
  private catchUpAnchorPipeline: GPUComputePipeline;
  private projectDepthPipeline: GPUComputePipeline;
  private renderPipeline: GPURenderPipeline;

  private sampler: GPUSampler;

  // Offscreen WebGPU canvas for clean synth-frame capture into ImageBitmap in worker-isolated mode
  private synthSnapCanvas: OffscreenCanvas;
  private synthSnapCtx: GPUCanvasContext | null;
  private synthSnapUniformBuf: GPUBuffer;

  // Persistent GPU Textures (zero per-frame allocations)
  private frameTex: GPUTexture;
  private synthDepthTex: GPUTexture;

  // 3-level ping-pong luminance pyramid [level][pingPong]
  private lumaL0: [GPUTexture, GPUTexture];
  private lumaL1: [GPUTexture, GPUTexture];
  private lumaL2: [GPUTexture, GPUTexture];

  // Coarse-to-fine flow pyramid + ping-pong L0 final flow
  private flowL2Tex: GPUTexture;
  private flowL1Tex: GPUTexture;
  private flowL0: [GPUTexture, GPUTexture];

  // Dual flow accumulators:
  // - inFlightAccum: total UV motion since slow-lane snapshot T (catches stale depth up to T+k)
  // - sinceAnchorAccum: total UV motion since last anchor update (projects crisp anchor without recursive blur)
  private inFlightAccum: [GPUTexture, GPUTexture];
  private sinceAnchorAccum: [GPUTexture, GPUTexture];

  // Depth field textures
  private rawDepthTex: GPUTexture;
  private anchorDepthTex: GPUTexture;
  private displayDepth: [GPUTexture, GPUTexture];

  // Persistent GPU Buffers
  private modelInputBuf: GPUBuffer;
  private uploadDepthBuf: GPUBuffer;
  private boundsBuf: GPUBuffer;
  private unitBoundsBuf: GPUBuffer;

  // Dedicated per-pass uniform buffers (never double-written within one encoder)
  private synthUniformBuf: GPUBuffer;
  private blitUniformBuf: GPUBuffer;
  private lumaUniformBuf: GPUBuffer;
  private downL1UniformBuf: GPUBuffer;
  private downL2UniformBuf: GPUBuffer;
  private packUniformBuf: GPUBuffer;
  private flowL2UniformBuf: GPUBuffer;
  private flowL1UniformBuf: GPUBuffer;
  private flowL0UniformBuf: GPUBuffer;
  private accumInFlightUniformBuf: GPUBuffer;
  private accumSinceAnchorUniformBuf: GPUBuffer;
  private reduceUniformBuf: GPUBuffer;
  private unpackUniformBuf: GPUBuffer;
  private catchUpUniformBuf: GPUBuffer;
  private projectUniformBuf: GPUBuffer;
  private renderUniformBuf: GPUBuffer;

  // Ping-pong & cadence state
  private lumaIdx = 0;
  private flowIdx = 0;
  private inFlightIdx = 0;
  private sinceAnchorIdx = 0;
  private displayDepthIdx = 0;
  private frameCounter = 0;
  private simTime = 0;
  private inferSeq = 0;
  private framesSinceAnchor = 99;
  private hasAnchor = false;
  private pendingInFlightReset = false;

  // Staged slow-lane results waiting for next fast-lane frame
  private pendingZeroCopy: DepthZeroCopyResult | null = null;
  private pendingNaive: DepthNaiveResult | null = null;
  private pendingWorker: WorkerDepthResult | null = null;
  private lastSlowLaneMs: number | null = null;
  private lastSlowErrorLogged = false;

  // Frame pacing telemetry
  private lastRafTs = 0;
  private smoothFrameMs = 16.67;
  private droppedFrames = 0;

  constructor(
    gpu: GpuContext,
    depthEngine: DepthEngine,
    workerClient: DepthWorkerClient,
    source: VideoSourceManager,
  ) {
    this.gpu = gpu;
    this.depthEngine = depthEngine;
    this.workerClient = workerClient;
    this.source = source;
    this.timer = new GpuPassTimer(gpu.device, gpu.hasTimestampQuery);

    const { device, presentationFormat } = gpu;

    this.sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    // Compile all shaders up front
    this.synthPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: synthWgsl }), entryPoint: 'main' },
    });
    this.blitExternalPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: blitExternalWgsl }), entryPoint: 'blitExternal' },
    });
    this.extractLumaPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: extractLumaWgsl }), entryPoint: 'extractLuma' },
    });
    this.pyramidDownPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: pyramidDownWgsl }), entryPoint: 'downsample' },
    });
    this.packDepthPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: packDepthWgsl }), entryPoint: 'packDepthInput' },
    });
    this.flowPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: opticalFlowWgsl }), entryPoint: 'refineFlow' },
    });
    this.accumFlowPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: accumulateFlowWgsl }), entryPoint: 'accumulateFlow' },
    });

    const boundsModule = device.createShaderModule({ code: depthBoundsWgsl });
    this.resetBoundsPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: boundsModule, entryPoint: 'resetBounds' },
    });
    this.reduceBoundsPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: boundsModule, entryPoint: 'reduceBounds' },
    });
    this.finalizeBoundsPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: boundsModule, entryPoint: 'finalizeBounds' },
    });

    this.unpackDepthPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: unpackDepthWgsl }), entryPoint: 'unpackDepth' },
    });

    const warpModule = device.createShaderModule({ code: warpDepthWgsl });
    this.catchUpAnchorPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: warpModule, entryPoint: 'catchUpAnchor' },
    });
    this.projectDepthPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: warpModule, entryPoint: 'projectDepth' },
    });

    const renderModule = device.createShaderModule({ code: renderWgsl });
    this.renderPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: renderModule, entryPoint: 'vsMain' },
      fragment: {
        module: renderModule,
        entryPoint: 'fsMain',
        targets: [{ format: presentationFormat }],
      },
      primitive: { topology: 'triangle-list' },
    });

    // Offscreen WebGPU canvas for clean synth capture when worker-isolated mode runs on Synth
    this.synthSnapCanvas = new OffscreenCanvas(252, 252);
    this.synthSnapCtx = this.synthSnapCanvas.getContext('webgpu');
    if (this.synthSnapCtx) {
      this.synthSnapCtx.configure({
        device,
        format: presentationFormat,
        alphaMode: 'opaque',
      });
    }

    const makeTex = (w: number, h: number, format: GPUTextureFormat): GPUTexture =>
      device.createTexture({
        size: { width: w, height: h },
        format,
        usage:
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.STORAGE_BINDING |
          GPUTextureUsage.COPY_SRC |
          GPUTextureUsage.COPY_DST,
      });

    this.frameTex = makeTex(FRAME_W, FRAME_H, 'rgba8unorm');
    this.synthDepthTex = makeTex(FRAME_W, FRAME_H, 'rgba16float');

    this.lumaL0 = [makeTex(PYR_L0_W, PYR_L0_H, 'rgba16float'), makeTex(PYR_L0_W, PYR_L0_H, 'rgba16float')];
    this.lumaL1 = [makeTex(PYR_L1_W, PYR_L1_H, 'rgba16float'), makeTex(PYR_L1_W, PYR_L1_H, 'rgba16float')];
    this.lumaL2 = [makeTex(PYR_L2_W, PYR_L2_H, 'rgba16float'), makeTex(PYR_L2_W, PYR_L2_H, 'rgba16float')];

    this.flowL2Tex = makeTex(PYR_L2_W, PYR_L2_H, 'rgba16float');
    this.flowL1Tex = makeTex(PYR_L1_W, PYR_L1_H, 'rgba16float');
    this.flowL0 = [makeTex(PYR_L0_W, PYR_L0_H, 'rgba16float'), makeTex(PYR_L0_W, PYR_L0_H, 'rgba16float')];

    this.inFlightAccum = [
      makeTex(PYR_L0_W, PYR_L0_H, 'rgba16float'),
      makeTex(PYR_L0_W, PYR_L0_H, 'rgba16float'),
    ];
    this.sinceAnchorAccum = [
      makeTex(PYR_L0_W, PYR_L0_H, 'rgba16float'),
      makeTex(PYR_L0_W, PYR_L0_H, 'rgba16float'),
    ];

    this.rawDepthTex = makeTex(DEPTH_TEX_W, DEPTH_TEX_H, 'rgba16float');
    this.anchorDepthTex = makeTex(DEPTH_TEX_W, DEPTH_TEX_H, 'rgba16float');
    this.displayDepth = [
      makeTex(DEPTH_TEX_W, DEPTH_TEX_H, 'rgba16float'),
      makeTex(DEPTH_TEX_W, DEPTH_TEX_H, 'rgba16float'),
    ];

    // Pre-allocated max-capacity (518x518) buffers for dynamic model sizes
    this.modelInputBuf = device.createBuffer({
      size: 3 * DEPTH_MODEL_SIZE * DEPTH_MODEL_SIZE * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.uploadDepthBuf = device.createBuffer({
      size: DEPTH_MODEL_SIZE * DEPTH_MODEL_SIZE * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.boundsBuf = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.unitBoundsBuf = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.unitBoundsBuf, 0, new Float32Array([0, 0, 0.0, 1.0]));

    const makeUniform = (bytes = 16): GPUBuffer =>
      device.createBuffer({
        size: bytes,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

    this.synthUniformBuf = makeUniform();
    this.synthSnapUniformBuf = makeUniform();
    this.blitUniformBuf = makeUniform();
    this.lumaUniformBuf = makeUniform();
    this.downL1UniformBuf = makeUniform();
    this.downL2UniformBuf = makeUniform();
    this.packUniformBuf = makeUniform();
    this.flowL2UniformBuf = makeUniform();
    this.flowL1UniformBuf = makeUniform();
    this.flowL0UniformBuf = makeUniform();
    this.accumInFlightUniformBuf = makeUniform();
    this.accumSinceAnchorUniformBuf = makeUniform();
    this.reduceUniformBuf = makeUniform();
    this.unpackUniformBuf = makeUniform();
    this.catchUpUniformBuf = makeUniform();
    this.projectUniformBuf = makeUniform();
    this.renderUniformBuf = makeUniform();

    // Populate static uniform payloads
    device.queue.writeBuffer(this.blitUniformBuf, 0, new Uint32Array([FRAME_W, FRAME_H, 0, 0]));
    device.queue.writeBuffer(this.lumaUniformBuf, 0, new Uint32Array([PYR_L0_W, PYR_L0_H, 0, 0]));
    device.queue.writeBuffer(this.downL1UniformBuf, 0, new Uint32Array([PYR_L1_W, PYR_L1_H, 0, 0]));
    device.queue.writeBuffer(this.downL2UniformBuf, 0, new Uint32Array([PYR_L2_W, PYR_L2_H, 0, 0]));

    const writeFlowParams = (buf: GPUBuffer, w: number, h: number, hasCoarse: number, blend: number) => {
      const ab = new ArrayBuffer(16);
      new Uint32Array(ab, 0, 2).set([w, h]);
      new Float32Array(ab, 8, 2).set([hasCoarse, blend]);
      device.queue.writeBuffer(buf, 0, ab);
    };
    writeFlowParams(this.flowL2UniformBuf, PYR_L2_W, PYR_L2_H, 0.0, 0.0);
    writeFlowParams(this.flowL1UniformBuf, PYR_L1_W, PYR_L1_H, 1.0, 0.0);
    writeFlowParams(this.flowL0UniformBuf, PYR_L0_W, PYR_L0_H, 1.0, 0.55);

    // Static raw-source uniform for offscreen synth capture (mode 5 = source)
    const snapAb = new ArrayBuffer(16);
    new Float32Array(snapAb, 0, 1).set([0.0]);
    new Uint32Array(snapAb, 4, 1).set([VIEW_MODE_INDEX.source]);
    new Float32Array(snapAb, 8, 2).set([0.0, 1.0]);
    device.queue.writeBuffer(this.synthSnapUniformBuf, 0, snapAb);
  }

  resetStats(): void {
    this.droppedFrames = 0;
    this.lastSlowErrorLogged = false;
  }

  private getActiveEffectiveSize(config: PipelineConfig): DepthModelSize {
    const forced =
      config.ioMode === 'worker-isolated'
        ? this.workerClient.effectiveModelSize
        : this.depthEngine.effectiveModelSize;
    return forced ?? config.modelSize;
  }

  private isModelReady(config: PipelineConfig): boolean {
    return config.ioMode === 'worker-isolated' ? this.workerClient.isReady : this.depthEngine.isReady;
  }

  private isModelBusy(config: PipelineConfig): boolean {
    return config.ioMode === 'worker-isolated' ? this.workerClient.isBusy : this.depthEngine.isBusy;
  }

  step(nowMs: number, config: PipelineConfig, canvasEl: HTMLCanvasElement): TelemetrySnapshot {
    const dtMs = this.lastRafTs > 0 ? Math.min(200, nowMs - this.lastRafTs) : 16.67;
    this.lastRafTs = nowMs;
    this.smoothFrameMs = this.smoothFrameMs * 0.9 + dtMs * 0.1;

    if (this.frameCounter > 15 && dtMs > 25) {
      this.droppedFrames += 1;
    }

    if (!this.source.paused) {
      this.simTime += dtMs * 0.001;
    }

    const { device, canvasContext } = this.gpu;
    const encoder = device.createCommandEncoder();
    const timerSlot = this.timer.beginSlot();

    // 1. Ingest current video or procedural synth frame into frameTex
    const useVideo = this.source.hasReadyVideoFrame();
    if (useVideo) {
      const extTex = device.importExternalTexture({ source: this.source.video });
      const blitBg = device.createBindGroup({
        layout: this.blitExternalPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.blitUniformBuf } },
          { binding: 1, resource: this.sampler },
          { binding: 2, resource: extTex },
          { binding: 3, resource: this.frameTex.createView() },
        ],
      });
      const pass = encoder.beginComputePass(
        timerSlot.firstPassWrites ? { timestampWrites: timerSlot.firstPassWrites } : undefined,
      );
      pass.setPipeline(this.blitExternalPipeline);
      pass.setBindGroup(0, blitBg);
      pass.dispatchWorkgroups(ceilDiv(FRAME_W, 8), ceilDiv(FRAME_H, 8));
      pass.end();
    } else {
      device.queue.writeBuffer(
        this.synthUniformBuf,
        0,
        new Float32Array([this.simTime, FRAME_W / FRAME_H, FRAME_W, FRAME_H]),
      );
      const synthBg = device.createBindGroup({
        layout: this.synthPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.synthUniformBuf } },
          { binding: 1, resource: this.frameTex.createView() },
          { binding: 2, resource: this.synthDepthTex.createView() },
        ],
      });
      const pass = encoder.beginComputePass(
        timerSlot.firstPassWrites ? { timestampWrites: timerSlot.firstPassWrites } : undefined,
      );
      pass.setPipeline(this.synthPipeline);
      pass.setBindGroup(0, synthBg);
      pass.dispatchWorkgroups(ceilDiv(FRAME_W, 8), ceilDiv(FRAME_H, 8));
      pass.end();
    }

    // 2. Build 3-level luminance pyramid (L0 -> L1 -> L2)
    const prevLumaIdx = this.lumaIdx;
    const currLumaIdx = 1 - this.lumaIdx;
    this.lumaIdx = currLumaIdx;

    const lumaL0Bg = device.createBindGroup({
      layout: this.extractLumaPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.lumaUniformBuf } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: this.frameTex.createView() },
        { binding: 3, resource: this.lumaL0[currLumaIdx].createView() },
      ],
    });
    const downL1Bg = device.createBindGroup({
      layout: this.pyramidDownPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.downL1UniformBuf } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: this.lumaL0[currLumaIdx].createView() },
        { binding: 3, resource: this.lumaL1[currLumaIdx].createView() },
      ],
    });
    const downL2Bg = device.createBindGroup({
      layout: this.pyramidDownPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.downL2UniformBuf } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: this.lumaL1[currLumaIdx].createView() },
        { binding: 3, resource: this.lumaL2[currLumaIdx].createView() },
      ],
    });
    {
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.extractLumaPipeline);
      pass.setBindGroup(0, lumaL0Bg);
      pass.dispatchWorkgroups(ceilDiv(PYR_L0_W, 8), ceilDiv(PYR_L0_H, 8));

      pass.setPipeline(this.pyramidDownPipeline);
      pass.setBindGroup(0, downL1Bg);
      pass.dispatchWorkgroups(ceilDiv(PYR_L1_W, 8), ceilDiv(PYR_L1_H, 8));

      pass.setBindGroup(0, downL2Bg);
      pass.dispatchWorkgroups(ceilDiv(PYR_L2_W, 8), ceilDiv(PYR_L2_H, 8));
      pass.end();
    }

    // 3. 3-level coarse-to-fine pyramidal Lucas-Kanade optical flow (L2 -> L1 -> L0)
    const prevFlowIdx = this.flowIdx;
    const currFlowIdx = 1 - this.flowIdx;
    this.flowIdx = currFlowIdx;

    const flowL2Bg = device.createBindGroup({
      layout: this.flowPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.flowL2UniformBuf } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: this.lumaL2[currLumaIdx].createView() },
        { binding: 3, resource: this.lumaL2[prevLumaIdx].createView() },
        { binding: 4, resource: this.flowL0[prevFlowIdx].createView() }, // ignored when hasCoarse=0
        { binding: 5, resource: this.flowL0[prevFlowIdx].createView() },
        { binding: 6, resource: this.flowL2Tex.createView() },
      ],
    });
    const flowL1Bg = device.createBindGroup({
      layout: this.flowPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.flowL1UniformBuf } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: this.lumaL1[currLumaIdx].createView() },
        { binding: 3, resource: this.lumaL1[prevLumaIdx].createView() },
        { binding: 4, resource: this.flowL2Tex.createView() },
        { binding: 5, resource: this.flowL0[prevFlowIdx].createView() },
        { binding: 6, resource: this.flowL1Tex.createView() },
      ],
    });
    const flowL0Bg = device.createBindGroup({
      layout: this.flowPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.flowL0UniformBuf } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: this.lumaL0[currLumaIdx].createView() },
        { binding: 3, resource: this.lumaL0[prevLumaIdx].createView() },
        { binding: 4, resource: this.flowL1Tex.createView() },
        { binding: 5, resource: this.flowL0[prevFlowIdx].createView() },
        { binding: 6, resource: this.flowL0[currFlowIdx].createView() },
      ],
    });
    {
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.flowPipeline);
      pass.setBindGroup(0, flowL2Bg);
      pass.dispatchWorkgroups(ceilDiv(PYR_L2_W, 8), ceilDiv(PYR_L2_H, 8));

      pass.setBindGroup(0, flowL1Bg);
      pass.dispatchWorkgroups(ceilDiv(PYR_L1_W, 8), ceilDiv(PYR_L1_H, 8));

      pass.setBindGroup(0, flowL0Bg);
      pass.dispatchWorkgroups(ceilDiv(PYR_L0_W, 8), ceilDiv(PYR_L0_H, 8));
      pass.end();
    }

    // 4. Advance in-flight flow accumulator (tracks total motion from snapshot T -> current frame)
    const prevInFlightIdx = this.inFlightIdx;
    const currInFlightIdx = 1 - this.inFlightIdx;
    this.inFlightIdx = currInFlightIdx;

    const writeAccumParams = (buf: GPUBuffer, reset: boolean, gain: number) => {
      const ab = new ArrayBuffer(16);
      new Uint32Array(ab, 0, 3).set([PYR_L0_W, PYR_L0_H, reset ? 1 : 0]);
      new Float32Array(ab, 12, 1).set([gain]);
      device.queue.writeBuffer(buf, 0, ab);
    };

    writeAccumParams(
      this.accumInFlightUniformBuf,
      this.pendingInFlightReset || this.frameCounter === 0,
      config.warpEnabled ? 1.0 : 0.0,
    );
    this.pendingInFlightReset = false;

    const accumInFlightBg = device.createBindGroup({
      layout: this.accumFlowPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.accumInFlightUniformBuf } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: this.inFlightAccum[prevInFlightIdx].createView() },
        { binding: 3, resource: this.flowL0[currFlowIdx].createView() },
        { binding: 4, resource: this.inFlightAccum[currInFlightIdx].createView() },
      ],
    });
    {
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.accumFlowPipeline);
      pass.setBindGroup(0, accumInFlightBg);
      pass.dispatchWorkgroups(ceilDiv(PYR_L0_W, 8), ceilDiv(PYR_L0_H, 8));
      pass.end();
    }

    // 5. Consume arrived slow-lane depth into rawDepthTex -> catchUpAnchor -> anchorDepthTex
    const modelReady = this.isModelReady(config);
    let slowTickJustRan = false;
    let disposeAfterSubmit: (() => void) | null = null;

    if (this.pendingZeroCopy) {
      const res = this.pendingZeroCopy;
      this.pendingZeroCopy = null;
      this.lastSlowLaneMs = res.inferenceMs;
      slowTickJustRan = true;
      disposeAfterSubmit = res.dispose;

      const count = res.width * res.height;
      device.queue.writeBuffer(this.reduceUniformBuf, 0, new Uint32Array([count, 0, 0, 0]));
      device.queue.writeBuffer(
        this.unpackUniformBuf,
        0,
        new Uint32Array([res.width, res.height, DEPTH_TEX_W, DEPTH_TEX_H]),
      );

      const reduceBg = device.createBindGroup({
        layout: this.reduceBoundsPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.reduceUniformBuf } },
          { binding: 1, resource: { buffer: res.gpuBuffer } },
          { binding: 2, resource: { buffer: this.boundsBuf } },
        ],
      });
      const resetBg = device.createBindGroup({
        layout: this.resetBoundsPipeline.getBindGroupLayout(0),
        entries: [{ binding: 2, resource: { buffer: this.boundsBuf } }],
      });
      const finalizeBg = device.createBindGroup({
        layout: this.finalizeBoundsPipeline.getBindGroupLayout(0),
        entries: [{ binding: 2, resource: { buffer: this.boundsBuf } }],
      });

      const reducePass = encoder.beginComputePass();
      reducePass.setPipeline(this.resetBoundsPipeline);
      reducePass.setBindGroup(0, resetBg);
      reducePass.dispatchWorkgroups(1);

      reducePass.setPipeline(this.reduceBoundsPipeline);
      reducePass.setBindGroup(0, reduceBg);
      reducePass.dispatchWorkgroups(ceilDiv(ceilDiv(count, 4), 256));

      reducePass.setPipeline(this.finalizeBoundsPipeline);
      reducePass.setBindGroup(0, finalizeBg);
      reducePass.dispatchWorkgroups(1);
      reducePass.end();

      const unpackBg = device.createBindGroup({
        layout: this.unpackDepthPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.unpackUniformBuf } },
          { binding: 1, resource: { buffer: res.gpuBuffer } },
          { binding: 2, resource: { buffer: this.boundsBuf } },
          { binding: 3, resource: this.rawDepthTex.createView() },
        ],
      });
      const unpackPass = encoder.beginComputePass();
      unpackPass.setPipeline(this.unpackDepthPipeline);
      unpackPass.setBindGroup(0, unpackBg);
      unpackPass.dispatchWorkgroups(ceilDiv(DEPTH_TEX_W, 8), ceilDiv(DEPTH_TEX_H, 8));
      unpackPass.end();
    } else if (this.pendingWorker || this.pendingNaive) {
      const res = this.pendingWorker ?? this.pendingNaive!;
      this.pendingWorker = null;
      this.pendingNaive = null;
      this.lastSlowLaneMs = res.inferenceMs;
      slowTickJustRan = true;

      device.queue.writeBuffer(
        this.uploadDepthBuf,
        0,
        res.normalizedDepth.buffer,
        res.normalizedDepth.byteOffset,
        res.normalizedDepth.byteLength,
      );
      device.queue.writeBuffer(
        this.unpackUniformBuf,
        0,
        new Uint32Array([res.width, res.height, DEPTH_TEX_W, DEPTH_TEX_H]),
      );
      const unpackBg = device.createBindGroup({
        layout: this.unpackDepthPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.unpackUniformBuf } },
          { binding: 1, resource: { buffer: this.uploadDepthBuf } },
          { binding: 2, resource: { buffer: this.unitBoundsBuf } },
          { binding: 3, resource: this.rawDepthTex.createView() },
        ],
      });
      const unpackPass = encoder.beginComputePass();
      unpackPass.setPipeline(this.unpackDepthPipeline);
      unpackPass.setBindGroup(0, unpackBg);
      unpackPass.dispatchWorkgroups(ceilDiv(DEPTH_TEX_W, 8), ceilDiv(DEPTH_TEX_H, 8));
      unpackPass.end();
    } else if (!modelReady && !useVideo && this.frameCounter % config.cadence === 0) {
      // No ONNX model loaded yet & synth active: update anchor from synth depth at slow cadence
      slowTickJustRan = true;
    }

    // If a new slow depth arrived, catch it up from snapshot frame T -> current frame T+k into anchorDepthTex!
    if (slowTickJustRan) {
      const catchUpSrc = !modelReady && !useVideo ? this.synthDepthTex : this.rawDepthTex;
      const catchUpGain = !modelReady && !useVideo ? 0.0 : config.warpEnabled ? config.advectGain : 0.0;

      const catchAb = new ArrayBuffer(16);
      new Uint32Array(catchAb, 0, 2).set([DEPTH_TEX_W, DEPTH_TEX_H]);
      new Float32Array(catchAb, 8, 2).set([catchUpGain, 1.0]);
      device.queue.writeBuffer(this.catchUpUniformBuf, 0, catchAb);

      const catchBg = device.createBindGroup({
        layout: this.catchUpAnchorPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.catchUpUniformBuf } },
          { binding: 1, resource: this.sampler },
          { binding: 2, resource: catchUpSrc.createView() },
          { binding: 3, resource: this.inFlightAccum[currInFlightIdx].createView() },
          { binding: 4, resource: this.displayDepth[this.displayDepthIdx].createView() },
          { binding: 5, resource: this.anchorDepthTex.createView() },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.catchUpAnchorPipeline);
      pass.setBindGroup(0, catchBg);
      pass.dispatchWorkgroups(ceilDiv(DEPTH_TEX_W, 8), ceilDiv(DEPTH_TEX_H, 8));
      pass.end();

      this.framesSinceAnchor = 0;
      this.hasAnchor = true;
    } else {
      this.framesSinceAnchor += 1;
    }

    // 6. Advance since-anchor flow accumulator (reset on anchor arrival, otherwise compose)
    const prevSinceIdx = this.sinceAnchorIdx;
    const currSinceIdx = 1 - this.sinceAnchorIdx;
    this.sinceAnchorIdx = currSinceIdx;

    writeAccumParams(
      this.accumSinceAnchorUniformBuf,
      slowTickJustRan || this.frameCounter === 0,
      config.warpEnabled ? 1.0 : 0.0,
    );
    const accumSinceBg = device.createBindGroup({
      layout: this.accumFlowPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.accumSinceAnchorUniformBuf } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: this.sinceAnchorAccum[prevSinceIdx].createView() },
        { binding: 3, resource: this.flowL0[currFlowIdx].createView() },
        { binding: 4, resource: this.sinceAnchorAccum[currSinceIdx].createView() },
      ],
    });
    {
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.accumFlowPipeline);
      pass.setBindGroup(0, accumSinceBg);
      pass.dispatchWorkgroups(ceilDiv(PYR_L0_W, 8), ceilDiv(PYR_L0_H, 8));
      pass.end();
    }

    // 7. Single-hop projection of crisp anchorDepthTex -> displayDepth (no recursive blur!)
    // Smooth temporal crossfade (alpha 0.30 right after anchor update -> 0.55 steady) eliminates pops.
    const prevDispIdx = this.displayDepthIdx;
    const currDispIdx = 1 - this.displayDepthIdx;
    this.displayDepthIdx = currDispIdx;

    const blendAlpha = !this.hasAnchor
      ? 1.0
      : this.framesSinceAnchor < 4
        ? 0.32
        : 0.58;

    const projAb = new ArrayBuffer(16);
    new Uint32Array(projAb, 0, 2).set([DEPTH_TEX_W, DEPTH_TEX_H]);
    new Float32Array(projAb, 8, 2).set([config.warpEnabled ? config.advectGain : 0.0, blendAlpha]);
    device.queue.writeBuffer(this.projectUniformBuf, 0, projAb);

    const projectBg = device.createBindGroup({
      layout: this.projectDepthPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.projectUniformBuf } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: this.anchorDepthTex.createView() },
        { binding: 3, resource: this.sinceAnchorAccum[currSinceIdx].createView() },
        { binding: 4, resource: this.displayDepth[prevDispIdx].createView() },
        { binding: 5, resource: this.displayDepth[currDispIdx].createView() },
      ],
    });
    {
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.projectDepthPipeline);
      pass.setBindGroup(0, projectBg);
      pass.dispatchWorkgroups(ceilDiv(DEPTH_TEX_W, 8), ceilDiv(DEPTH_TEX_H, 8));
      pass.end();
    }

    // 8. Decide if we should launch a slow-lane depth inference tick this frame
    const activeModelSize = this.getActiveEffectiveSize(config);
    const shouldLaunchSlow =
      modelReady && !this.isModelBusy(config) && this.frameCounter % config.cadence === 0;

    if (shouldLaunchSlow && config.ioMode === 'zero-copy') {
      device.queue.writeBuffer(
        this.packUniformBuf,
        0,
        new Uint32Array([activeModelSize, activeModelSize, 0, 0]),
      );
      const packBg = device.createBindGroup({
        layout: this.packDepthPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.packUniformBuf } },
          { binding: 1, resource: this.sampler },
          { binding: 2, resource: this.frameTex.createView() },
          { binding: 3, resource: { buffer: this.modelInputBuf } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.packDepthPipeline);
      pass.setBindGroup(0, packBg);
      pass.dispatchWorkgroups(ceilDiv(activeModelSize, 8), ceilDiv(activeModelSize, 8));
      pass.end();
    }

    // If running worker-isolated on Synth source, render clean frameTex onto tiny offscreen canvas
    if (shouldLaunchSlow && config.ioMode === 'worker-isolated' && !useVideo && this.synthSnapCtx) {
      if (this.synthSnapCanvas.width !== activeModelSize || this.synthSnapCanvas.height !== activeModelSize) {
        this.synthSnapCanvas.width = activeModelSize;
        this.synthSnapCanvas.height = activeModelSize;
      }
      const snapBg = device.createBindGroup({
        layout: this.renderPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.synthSnapUniformBuf } },
          { binding: 1, resource: this.sampler },
          { binding: 2, resource: this.frameTex.createView() },
          { binding: 3, resource: this.displayDepth[currDispIdx].createView() },
          { binding: 4, resource: this.flowL0[currFlowIdx].createView() },
        ],
      });
      const snapPass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: this.synthSnapCtx.getCurrentTexture().createView(),
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
      });
      snapPass.setPipeline(this.renderPipeline);
      snapPass.setBindGroup(0, snapBg);
      snapPass.draw(3);
      snapPass.end();
    }

    // 9. Final artistic / diagnostic render pass
    const aspect = canvasEl.width / Math.max(canvasEl.height, 1);
    const renderUniformData = new ArrayBuffer(16);
    new Float32Array(renderUniformData, 0, 1).set([this.simTime]);
    new Uint32Array(renderUniformData, 4, 1).set([VIEW_MODE_INDEX[config.viewMode]]);
    new Float32Array(renderUniformData, 8, 2).set([config.intensity, aspect]);
    device.queue.writeBuffer(this.renderUniformBuf, 0, renderUniformData);

    const renderBg = device.createBindGroup({
      layout: this.renderPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.renderUniformBuf } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: this.frameTex.createView() },
        { binding: 3, resource: this.displayDepth[currDispIdx].createView() },
        { binding: 4, resource: this.flowL0[currFlowIdx].createView() },
      ],
    });

    const colorView = canvasContext.getCurrentTexture().createView();
    const renderPass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: colorView,
          clearValue: { r: 0.02, g: 0.02, b: 0.03, a: 1.0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
      ...(timerSlot.finalPassWrites ? { timestampWrites: timerSlot.finalPassWrites } : {}),
    });
    renderPass.setPipeline(this.renderPipeline);
    renderPass.setBindGroup(0, renderBg);
    renderPass.draw(3);
    renderPass.end();

    this.timer.resolve(encoder, timerSlot.slot);
    device.queue.submit([encoder.finish()]);
    this.timer.scheduleRead(timerSlot.slot);

    if (disposeAfterSubmit) {
      disposeAfterSubmit();
    }

    // 10. Kick off slow-lane inference AFTER fast-lane submission
    let readbacksThisFrame = 0;
    if (shouldLaunchSlow) {
      this.pendingInFlightReset = true;
      const seqId = ++this.inferSeq;

      if (config.ioMode === 'worker-isolated') {
        readbacksThisFrame = 0; // Main thread does zero CPU mapAsync / getImageData
        const bitmapSource: CanvasImageSource = useVideo ? this.source.video : this.synthSnapCanvas;
        void createImageBitmap(bitmapSource, {
          resizeWidth: activeModelSize,
          resizeHeight: activeModelSize,
          resizeQuality: 'low',
        })
          .then((bitmap) => this.workerClient.inferFromBitmap(bitmap, activeModelSize, seqId))
          .then((res) => {
            if (res) this.pendingWorker = res;
          })
          .catch((err) => {
            if (!this.lastSlowErrorLogged) {
              console.error('[Kinoform] Worker slow-lane inference error:', err);
              this.lastSlowErrorLogged = true;
            }
          });
      } else if (config.ioMode === 'zero-copy') {
        readbacksThisFrame = 0;
        void this.depthEngine
          .runZeroCopy(this.modelInputBuf, activeModelSize)
          .then((res) => {
            if (res) {
              this.pendingZeroCopy?.dispose();
              this.pendingZeroCopy = res;
            }
          })
          .catch((err) => {
            if (!this.lastSlowErrorLogged) {
              console.error('[Kinoform] Zero-copy slow-lane inference error:', err);
              this.lastSlowErrorLogged = true;
            }
          });
      } else {
        readbacksThisFrame = 2; // 1x video getImageData + 1x depth outTensor.getData
        const srcEl: HTMLVideoElement | HTMLCanvasElement = useVideo ? this.source.video : canvasEl;
        void this.depthEngine
          .runNaiveCpu(srcEl, activeModelSize)
          .then((res) => {
            if (res) this.pendingNaive = res;
          })
          .catch((err) => {
            if (!this.lastSlowErrorLogged) {
              console.error('[Kinoform] Naive CPU slow-lane inference error:', err);
              this.lastSlowErrorLogged = true;
            }
          });
      }
    }

    this.frameCounter += 1;

    return {
      fps: 1000 / Math.max(this.smoothFrameMs, 0.1),
      dtMs,
      frameMs: this.smoothFrameMs,
      fastLaneGpuMs: this.timer.lastMs,
      slowLaneMs: this.lastSlowLaneMs,
      readbacksPerFrame: readbacksThisFrame,
      droppedFrames: this.droppedFrames,
      gpuTimersSupported: this.timer.supported,
      modelReady,
      modelBusy: this.isModelBusy(config),
      slowTickJustRan,
      effectiveModelSize:
        config.ioMode === 'worker-isolated'
          ? this.workerClient.effectiveModelSize
          : this.depthEngine.effectiveModelSize,
    };
  }

  destroy(): void {
    this.pendingZeroCopy?.dispose();
    this.timer.destroy();
    this.frameTex.destroy();
    this.synthDepthTex.destroy();
    this.lumaL0.forEach((t) => t.destroy());
    this.lumaL1.forEach((t) => t.destroy());
    this.lumaL2.forEach((t) => t.destroy());
    this.flowL2Tex.destroy();
    this.flowL1Tex.destroy();
    this.flowL0.forEach((t) => t.destroy());
    this.inFlightAccum.forEach((t) => t.destroy());
    this.sinceAnchorAccum.forEach((t) => t.destroy());
    this.rawDepthTex.destroy();
    this.anchorDepthTex.destroy();
    this.displayDepth.forEach((t) => t.destroy());
    this.modelInputBuf.destroy();
    this.uploadDepthBuf.destroy();
    this.boundsBuf.destroy();
    this.unitBoundsBuf.destroy();
  }
}
