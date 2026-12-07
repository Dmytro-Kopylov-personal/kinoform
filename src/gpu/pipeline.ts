import synthWgsl from '../shaders/synth.wgsl?raw';
import blitExternalWgsl from '../shaders/blitExternal.wgsl?raw';
import extractLumaWgsl from '../shaders/extractLuma.wgsl?raw';
import packDepthWgsl from '../shaders/packDepth.wgsl?raw';
import opticalFlowWgsl from '../shaders/opticalFlow.wgsl?raw';
import depthBoundsWgsl from '../shaders/depthBounds.wgsl?raw';
import unpackDepthWgsl from '../shaders/unpackDepth.wgsl?raw';
import warpDepthWgsl from '../shaders/warpDepth.wgsl?raw';
import renderWgsl from '../shaders/render.wgsl?raw';

import type { GpuContext } from './device';
import { GpuPassTimer } from './timers';
import { DEPTH_MODEL_SIZE, DepthEngine, type DepthNaiveResult, type DepthZeroCopyResult } from '../ml/depthEngine';
import type { VideoSourceManager } from '../media/videoSource';
import { VIEW_MODE_INDEX, type PipelineConfig, type TelemetrySnapshot } from '../types';

const FRAME_W = 960;
const FRAME_H = 540;
const FLOW_W = 240;
const FLOW_H = 135;
const DEPTH_TEX_W = 320;
const DEPTH_TEX_H = 180;

function ceilDiv(a: number, b: number): number {
  return Math.ceil(a / b);
}

export class KinoformPipeline {
  private readonly gpu: GpuContext;
  private readonly timer: GpuPassTimer;
  private readonly depthEngine: DepthEngine;
  private readonly source: VideoSourceManager;

  // Compute & Render Pipelines
  private synthPipeline: GPUComputePipeline;
  private blitExternalPipeline: GPUComputePipeline;
  private extractLumaPipeline: GPUComputePipeline;
  private packDepthPipeline: GPUComputePipeline;
  private flowPipeline: GPUComputePipeline;
  private resetBoundsPipeline: GPUComputePipeline;
  private reduceBoundsPipeline: GPUComputePipeline;
  private finalizeBoundsPipeline: GPUComputePipeline;
  private unpackDepthPipeline: GPUComputePipeline;
  private warpDepthPipeline: GPUComputePipeline;
  private renderPipeline: GPURenderPipeline;

  private sampler: GPUSampler;

  // Persistent GPU Textures (zero per-frame allocations)
  private frameTex: GPUTexture;
  private synthDepthTex: GPUTexture;
  private lumaTex: [GPUTexture, GPUTexture];
  private flowTex: [GPUTexture, GPUTexture];
  private depthTex: [GPUTexture, GPUTexture];

  // Persistent GPU Buffers
  private modelInputBuf: GPUBuffer;
  private naiveDepthBuf: GPUBuffer;
  private boundsBuf: GPUBuffer;
  private unitBoundsBuf: GPUBuffer;

  // Uniform Buffers
  private synthUniformBuf: GPUBuffer;
  private blitUniformBuf: GPUBuffer;
  private lumaUniformBuf: GPUBuffer;
  private packUniformBuf: GPUBuffer;
  private flowUniformBuf: GPUBuffer;
  private reduceUniformBuf: GPUBuffer;
  private unpackUniformBuf: GPUBuffer;
  private warpUniformBuf: GPUBuffer;
  private renderUniformBuf: GPUBuffer;

  // Ping-pong state
  private lumaIdx = 0;
  private flowIdx = 0;
  private depthIdx = 0;
  private frameCounter = 0;
  private simTime = 0;

  // Async slow-lane results staged for consumption on the next fast-lane frame
  private pendingZeroCopy: DepthZeroCopyResult | null = null;
  private pendingNaive: DepthNaiveResult | null = null;
  private lastSlowLaneMs: number | null = null;
  private lastSlowErrorLogged = false;

  // Frame pacing telemetry
  private lastRafTs = 0;
  private smoothFrameMs = 16.67;
  private droppedFrames = 0;

  constructor(gpu: GpuContext, depthEngine: DepthEngine, source: VideoSourceManager) {
    this.gpu = gpu;
    this.depthEngine = depthEngine;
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
    this.packDepthPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: packDepthWgsl }), entryPoint: 'packDepthInput' },
    });
    this.flowPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: opticalFlowWgsl }), entryPoint: 'computeFlow' },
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
    this.warpDepthPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: warpDepthWgsl }), entryPoint: 'warpDepth' },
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

    // Allocate persistent textures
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
    this.lumaTex = [makeTex(FLOW_W, FLOW_H, 'rgba16float'), makeTex(FLOW_W, FLOW_H, 'rgba16float')];
    this.flowTex = [makeTex(FLOW_W, FLOW_H, 'rgba16float'), makeTex(FLOW_W, FLOW_H, 'rgba16float')];
    this.depthTex = [makeTex(DEPTH_TEX_W, DEPTH_TEX_H, 'rgba16float'), makeTex(DEPTH_TEX_W, DEPTH_TEX_H, 'rgba16float')];

    // Pre-allocated model IO & reduction buffers
    this.modelInputBuf = device.createBuffer({
      size: 3 * DEPTH_MODEL_SIZE * DEPTH_MODEL_SIZE * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.naiveDepthBuf = device.createBuffer({
      size: DEPTH_MODEL_SIZE * DEPTH_MODEL_SIZE * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.boundsBuf = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    // Static [0, 1] bounds buffer used when unpacking CPU-normalized depth in naive compare mode
    this.unitBoundsBuf = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.unitBoundsBuf, 0, new Float32Array([0, 0, 0.0, 1.0]));

    // Uniform buffers (all 16-byte aligned)
    const makeUniform = (bytes = 16): GPUBuffer =>
      device.createBuffer({
        size: bytes,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

    this.synthUniformBuf = makeUniform(16);
    this.blitUniformBuf = makeUniform(16);
    this.lumaUniformBuf = makeUniform(16);
    this.packUniformBuf = makeUniform(16);
    this.flowUniformBuf = makeUniform(16);
    this.reduceUniformBuf = makeUniform(16);
    this.unpackUniformBuf = makeUniform(16);
    this.warpUniformBuf = makeUniform(16);
    this.renderUniformBuf = makeUniform(16);

    // Static uniform payloads
    device.queue.writeBuffer(this.blitUniformBuf, 0, new Uint32Array([FRAME_W, FRAME_H, 0, 0]));
    device.queue.writeBuffer(this.lumaUniformBuf, 0, new Uint32Array([FLOW_W, FLOW_H, 0, 0]));
    device.queue.writeBuffer(
      this.packUniformBuf,
      0,
      new Uint32Array([DEPTH_MODEL_SIZE, DEPTH_MODEL_SIZE, 0, 0]),
    );
  }

  resetStats(): void {
    this.droppedFrames = 0;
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
        timerSlot.timestampWrites ? { timestampWrites: timerSlot.timestampWrites } : undefined,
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
        timerSlot.timestampWrites ? { timestampWrites: timerSlot.timestampWrites } : undefined,
      );
      pass.setPipeline(this.synthPipeline);
      pass.setBindGroup(0, synthBg);
      pass.dispatchWorkgroups(ceilDiv(FRAME_W, 8), ceilDiv(FRAME_H, 8));
      pass.end();
    }

    // 2. Extract luminance into ping-pong lumaTex[next]
    const prevLumaIdx = this.lumaIdx;
    const currLumaIdx = 1 - this.lumaIdx;
    this.lumaIdx = currLumaIdx;

    const lumaBg = device.createBindGroup({
      layout: this.extractLumaPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.lumaUniformBuf } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: this.frameTex.createView() },
        { binding: 3, resource: this.lumaTex[currLumaIdx].createView() },
      ],
    });
    {
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.extractLumaPipeline);
      pass.setBindGroup(0, lumaBg);
      pass.dispatchWorkgroups(ceilDiv(FLOW_W, 8), ceilDiv(FLOW_H, 8));
      pass.end();
    }

    // 3. Compute dense Lucas-Kanade optical flow into ping-pong flowTex[next]
    const prevFlowIdx = this.flowIdx;
    const currFlowIdx = 1 - this.flowIdx;
    this.flowIdx = currFlowIdx;

    const flowUniformData = new ArrayBuffer(16);
    new Uint32Array(flowUniformData, 0, 2).set([FLOW_W, FLOW_H]);
    new Float32Array(flowUniformData, 8, 2).set([0.45, 10.0]);
    device.queue.writeBuffer(this.flowUniformBuf, 0, flowUniformData);

    const flowBg = device.createBindGroup({
      layout: this.flowPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.flowUniformBuf } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: this.lumaTex[currLumaIdx].createView() },
        { binding: 3, resource: this.lumaTex[prevLumaIdx].createView() },
        { binding: 4, resource: this.flowTex[prevFlowIdx].createView() },
        { binding: 5, resource: this.flowTex[currFlowIdx].createView() },
      ],
    });
    {
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.flowPipeline);
      pass.setBindGroup(0, flowBg);
      pass.dispatchWorkgroups(ceilDiv(FLOW_W, 8), ceilDiv(FLOW_H, 8));
      pass.end();
    }

    // 4. Consume completed slow-lane depth output OR run fast-lane optical-flow warp
    let slowTickJustRan = false;
    let disposeAfterSubmit: (() => void) | null = null;
    const prevDepthIdx = this.depthIdx;
    const currDepthIdx = 1 - this.depthIdx;
    this.depthIdx = currDepthIdx;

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
          { binding: 3, resource: this.depthTex[currDepthIdx].createView() },
        ],
      });
      const unpackPass = encoder.beginComputePass();
      unpackPass.setPipeline(this.unpackDepthPipeline);
      unpackPass.setBindGroup(0, unpackBg);
      unpackPass.dispatchWorkgroups(ceilDiv(DEPTH_TEX_W, 8), ceilDiv(DEPTH_TEX_H, 8));
      unpackPass.end();
    } else if (this.pendingNaive) {
      const res = this.pendingNaive;
      this.pendingNaive = null;
      this.lastSlowLaneMs = res.inferenceMs;
      slowTickJustRan = true;

      device.queue.writeBuffer(this.naiveDepthBuf, 0, res.normalizedDepth.buffer, res.normalizedDepth.byteOffset, res.normalizedDepth.byteLength);
      device.queue.writeBuffer(
        this.unpackUniformBuf,
        0,
        new Uint32Array([res.width, res.height, DEPTH_TEX_W, DEPTH_TEX_H]),
      );
      const unpackBg = device.createBindGroup({
        layout: this.unpackDepthPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.unpackUniformBuf } },
          { binding: 1, resource: { buffer: this.naiveDepthBuf } },
          { binding: 2, resource: { buffer: this.unitBoundsBuf } },
          { binding: 3, resource: this.depthTex[currDepthIdx].createView() },
        ],
      });
      const unpackPass = encoder.beginComputePass();
      unpackPass.setPipeline(this.unpackDepthPipeline);
      unpackPass.setBindGroup(0, unpackBg);
      unpackPass.dispatchWorkgroups(ceilDiv(DEPTH_TEX_W, 8), ceilDiv(DEPTH_TEX_H, 8));
      unpackPass.end();
    } else if (!this.depthEngine.isReady && !useVideo && this.frameCounter % config.cadence === 0) {
      // No ONNX model loaded yet & synth source active: feed synth ground-truth depth at slow cadence
      // so the user can still visually experience dual-lane optical-flow depth warping immediately!
      slowTickJustRan = true;
      const warpUniformData = new ArrayBuffer(16);
      new Uint32Array(warpUniformData, 0, 2).set([DEPTH_TEX_W, DEPTH_TEX_H]);
      new Float32Array(warpUniformData, 8, 2).set([0.0, 0.0]);
      device.queue.writeBuffer(this.warpUniformBuf, 0, warpUniformData);

      const copyBg = device.createBindGroup({
        layout: this.warpDepthPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.warpUniformBuf } },
          { binding: 1, resource: this.sampler },
          { binding: 2, resource: this.synthDepthTex.createView() },
          { binding: 3, resource: this.flowTex[currFlowIdx].createView() },
          { binding: 4, resource: this.depthTex[currDepthIdx].createView() },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.warpDepthPipeline);
      pass.setBindGroup(0, copyBg);
      pass.dispatchWorkgroups(ceilDiv(DEPTH_TEX_W, 8), ceilDiv(DEPTH_TEX_H, 8));
      pass.end();
    } else {
      // Fast-lane optical-flow warp of depthTex between slow-lane depth ticks
      const warpUniformData = new ArrayBuffer(16);
      new Uint32Array(warpUniformData, 0, 2).set([DEPTH_TEX_W, DEPTH_TEX_H]);
      new Float32Array(warpUniformData, 8, 2).set([config.advectGain, config.warpEnabled ? 1.0 : 0.0]);
      device.queue.writeBuffer(this.warpUniformBuf, 0, warpUniformData);

      const warpBg = device.createBindGroup({
        layout: this.warpDepthPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.warpUniformBuf } },
          { binding: 1, resource: this.sampler },
          { binding: 2, resource: this.depthTex[prevDepthIdx].createView() },
          { binding: 3, resource: this.flowTex[currFlowIdx].createView() },
          { binding: 4, resource: this.depthTex[currDepthIdx].createView() },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.warpDepthPipeline);
      pass.setBindGroup(0, warpBg);
      pass.dispatchWorkgroups(ceilDiv(DEPTH_TEX_W, 8), ceilDiv(DEPTH_TEX_H, 8));
      pass.end();
    }

    // 5. If it's a slow-lane tick and the ONNX model is ready + idle, pack zero-copy input buffer
    const shouldLaunchSlow =
      this.depthEngine.isReady &&
      !this.depthEngine.isBusy &&
      this.frameCounter % config.cadence === 0;

    if (shouldLaunchSlow && config.ioMode === 'zero-copy') {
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
      pass.dispatchWorkgroups(ceilDiv(DEPTH_MODEL_SIZE, 8), ceilDiv(DEPTH_MODEL_SIZE, 8));
      pass.end();
    }

    // 6. Final artistic / debug render pass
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
        { binding: 3, resource: this.depthTex[currDepthIdx].createView() },
        { binding: 4, resource: this.flowTex[currFlowIdx].createView() },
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

    // Launch slow-lane async ONNX inference AFTER submitting the fast-lane render pass
    let readbacksThisFrame = 0;
    if (shouldLaunchSlow) {
      if (config.ioMode === 'zero-copy') {
        readbacksThisFrame = 0;
        void this.depthEngine
          .runZeroCopy(this.modelInputBuf)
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
          .runNaiveCpu(srcEl)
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
      frameMs: this.smoothFrameMs,
      fastLaneGpuMs: this.timer.lastMs,
      slowLaneMs: this.lastSlowLaneMs,
      readbacksPerFrame: readbacksThisFrame,
      droppedFrames: this.droppedFrames,
      gpuTimersSupported: this.timer.supported,
      modelReady: this.depthEngine.isReady,
      modelBusy: this.depthEngine.isBusy,
      slowTickJustRan,
    };
  }

  destroy(): void {
    this.pendingZeroCopy?.dispose();
    this.timer.destroy();
    this.frameTex.destroy();
    this.synthDepthTex.destroy();
    this.lumaTex.forEach((t) => t.destroy());
    this.flowTex.forEach((t) => t.destroy());
    this.depthTex.forEach((t) => t.destroy());
    this.modelInputBuf.destroy();
    this.naiveDepthBuf.destroy();
    this.boundsBuf.destroy();
    this.unitBoundsBuf.destroy();
  }
}
