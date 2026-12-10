import synthWgsl from '../shaders/synth.wgsl?raw';
import blitExternalWgsl from '../shaders/blitExternal.wgsl?raw';
import extractLumaWgsl from '../shaders/extractLuma.wgsl?raw';
import pyramidDownWgsl from '../shaders/pyramidDown.wgsl?raw';
import packDepthWgsl from '../shaders/packDepth.wgsl?raw';
import opticalFlowWgsl from '../shaders/opticalFlow.wgsl?raw';
import accumulateFlowWgsl from '../shaders/accumulateFlow.wgsl?raw';
import depthBoundsWgsl from '../shaders/depthBounds.wgsl?raw';
import unpackDepthWgsl from '../shaders/unpackDepth.wgsl?raw';
import unpackMaskWgsl from '../shaders/unpackMask.wgsl?raw';
import warpDepthWgsl from '../shaders/warpDepth.wgsl?raw';
import feedbackWgsl from '../shaders/feedback.wgsl?raw';
import roiCropWgsl from '../shaders/roiCrop.wgsl?raw';
import renderWgsl from '../shaders/render.wgsl?raw';

import type { GpuContext } from './device';
import { GpuPassTimer } from './timers';
import { RenderGraphExecutor, type CorePipelineResources } from './renderGraph';
import { SignalModulationBus } from './signalBus';
import { WebCodecsMp4Recorder } from '../media/mp4Recorder';
import {
  DEPTH_MODEL_SIZE,
  DepthEngine,
  type DepthModelSize,
  type DepthNaiveResult,
  type DepthZeroCopyResult,
} from '../ml/depthEngine';
import type { DepthWorkerClient, WorkerDepthResult } from '../ml/depthWorkerClient';
import { MAX_MASK_SIZE, type MaskWorkerClient, type MaskWorkerResult } from '../ml/maskWorkerClient';
import { POSE_KEYPOINT_COUNT, type PoseWorkerClient, type PoseWorkerResult } from '../ml/poseWorkerClient';
import {
  MAX_BOXES,
  type DetectWorkerClient,
  type DetectWorkerResult,
  type DetectedBox,
} from '../ml/detectWorkerClient';
import type { VideoSourceManager } from '../media/videoSource';
import {
  VIEW_MODE_INDEX,
  type GraphExecutionFlags,
  type Mp4RecorderStatus,
  type PipelineConfig,
  type TelemetrySnapshot,
} from '../types';

const FRAME_W = 960;
const FRAME_H = 540;

const PYR_L0_W = 256;
const PYR_L0_H = 144;
const PYR_L1_W = 128;
const PYR_L1_H = 72;
const PYR_L2_W = 64;
const PYR_L2_H = 36;

const FIELD_W = 320;
const FIELD_H = 180;
const FEEDBACK_W = 480;
const FEEDBACK_H = 270;
const ROI_SIZE = 320;

function ceilDiv(a: number, b: number): number {
  return Math.ceil(a / b);
}

export class KinoformPipeline {
  private readonly gpu: GpuContext;
  private readonly timer: GpuPassTimer;
  private readonly renderGraph: RenderGraphExecutor;
  private readonly signalBus: SignalModulationBus;
  private readonly mp4Recorder: WebCodecsMp4Recorder;
  private readonly depthEngine: DepthEngine;
  private readonly workerClient: DepthWorkerClient;
  private readonly maskClient: MaskWorkerClient;
  private readonly poseClient: PoseWorkerClient;
  private readonly detectClient: DetectWorkerClient;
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
  private unpackMaskPipeline: GPUComputePipeline;
  private catchUpAnchorPipeline: GPUComputePipeline;
  private projectDepthPipeline: GPUComputePipeline;
  private feedbackPipeline: GPUComputePipeline;
  private roiCropPipeline: GPUComputePipeline;
  private renderPipeline: GPURenderPipeline;

  private sampler: GPUSampler;

  // Offscreen WebGPU canvas (with 2D readback fallback) for clean 16:9 synth-frame capture
  private synthSnapCanvas: OffscreenCanvas;
  private synthSnapCtx: GPUCanvasContext | null;
  private synthSnap2dCtx: OffscreenCanvasRenderingContext2D | null = null;
  private synthReadbackBuf: GPUBuffer | null = null;
  private synthReadbackBytesPerRow = 0;
  private synthReadbackInFlight = false;
  private synthSnapUniformBuf: GPUBuffer;

  // Offscreen 320x320 canvas for True 2-Stage ROI -> Depth/Pose neural cascade
  private roiSnapCanvas: OffscreenCanvas;
  private roiSnapCtx: GPUCanvasContext | null;

  // Persistent GPU Textures
  private frameTex: GPUTexture;
  private synthDepthTex: GPUTexture;

  private lumaL0: [GPUTexture, GPUTexture];
  private lumaL1: [GPUTexture, GPUTexture];
  private lumaL2: [GPUTexture, GPUTexture];

  private flowL2Tex: GPUTexture;
  private flowL1Tex: GPUTexture;
  private flowL0: [GPUTexture, GPUTexture];

  private inFlightAccum: [GPUTexture, GPUTexture];
  private sinceAnchorAccum: [GPUTexture, GPUTexture];
  private maskSinceAnchorAccum: [GPUTexture, GPUTexture];

  // Depth field textures
  private rawDepthTex: GPUTexture;
  private anchorDepthTex: GPUTexture;
  private displayDepth: [GPUTexture, GPUTexture];

  // Mask field textures
  private anchorMaskTex: GPUTexture;
  private displayMask: [GPUTexture, GPUTexture];

  // Feedback trail ping-pong textures + GPU ROI crop output texture
  private feedbackTex: [GPUTexture, GPUTexture];
  private roiTex: GPUTexture;

  // Persistent GPU Buffers
  private modelInputBuf: GPUBuffer;
  private uploadDepthBuf: GPUBuffer;
  private uploadMaskBuf: GPUBuffer;
  private posePointsBuf: GPUBuffer;
  private boxesBuf: GPUBuffer;
  private boundsBuf: GPUBuffer;
  private unitBoundsBuf: GPUBuffer;

  // Dedicated per-pass uniform buffers (zero double-writes per encoder)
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
  private accumMaskSinceAnchorUniformBuf: GPUBuffer;
  private reduceUniformBuf: GPUBuffer;
  private unpackUniformBuf: GPUBuffer;
  private unpackMaskUniformBuf: GPUBuffer;
  private catchUpUniformBuf: GPUBuffer;
  private projectUniformBuf: GPUBuffer;
  private projectMaskUniformBuf: GPUBuffer;
  private feedbackUniformBuf: GPUBuffer;
  private roiUniformBuf: GPUBuffer;
  private renderUniformBuf: GPUBuffer;

  // Ping-pong & cadence state
  private lumaIdx = 0;
  private flowIdx = 0;
  private inFlightIdx = 0;
  private sinceAnchorIdx = 0;
  private maskSinceAnchorIdx = 0;
  private displayDepthIdx = 0;
  private displayMaskIdx = 0;
  private feedbackIdx = 0;
  private frameCounter = 0;
  private simTime = 0;
  private inferSeq = 0;
  private framesSinceAnchor = 99;
  private framesSinceMaskAnchor = 99;
  private hasAnchor = false;
  private hasMaskData = false;
  private hasPoseData = false;
  private hasBoxData = false;
  private pendingInFlightReset = false;

  // Staged slow-lane results & async dispatch guards
  private dispatchEpoch = 0;
  private lastTrackedIoMode: PipelineConfig['ioMode'] | null = null;
  private lastTrackedSourceKind: VideoSourceManager['kind'] | null = null;
  private depthDispatching = false;
  private maskDispatching = false;
  private poseDispatching = false;
  private detectDispatching = false;
  private pendingZeroCopy: DepthZeroCopyResult | null = null;
  private pendingNaive: DepthNaiveResult | null = null;
  private pendingWorker: WorkerDepthResult | null = null;
  private pendingMask: MaskWorkerResult | null = null;
  private pendingPose: PoseWorkerResult | null = null;
  private pendingDetect: DetectWorkerResult | null = null;
  private lastSlowLaneMs: number | null = null;
  private lastMaskMs: number | null = null;
  private lastPoseMs: number | null = null;
  private lastDetectMs: number | null = null;
  private lastActiveKeypoints = 0;
  private lastDetectedBoxes: DetectedBox[] = [];
  private lastSlowErrorLogged = false;
  private destroyed = false;

  // Frame pacing telemetry
  private lastRafTs = 0;
  private smoothFrameMs = 16.67;
  private droppedFrames = 0;

  constructor(
    gpu: GpuContext,
    depthEngine: DepthEngine,
    workerClient: DepthWorkerClient,
    maskClient: MaskWorkerClient,
    poseClient: PoseWorkerClient,
    detectClient: DetectWorkerClient,
    source: VideoSourceManager,
  ) {
    this.gpu = gpu;
    this.depthEngine = depthEngine;
    this.workerClient = workerClient;
    this.maskClient = maskClient;
    this.poseClient = poseClient;
    this.detectClient = detectClient;
    this.source = source;
    this.timer = new GpuPassTimer(gpu.device, gpu.hasTimestampQuery);

    const { device, presentationFormat } = gpu;

    this.sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this.renderGraph = new RenderGraphExecutor(device, this.sampler, presentationFormat);
    this.signalBus = new SignalModulationBus(device, this.sampler);
    this.mp4Recorder = new WebCodecsMp4Recorder();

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
    this.unpackMaskPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: unpackMaskWgsl }), entryPoint: 'unpackMask' },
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

    this.feedbackPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: feedbackWgsl }), entryPoint: 'stepFeedback' },
    });
    const roiModule = device.createShaderModule({ label: 'roiCrop.wgsl', code: roiCropWgsl });
    void roiModule
      .getCompilationInfo()
      .then((info) => {
        for (const m of info.messages) {
          if (m.type === 'error') console.error('[WGSL roiCrop.wgsl]', m.lineNum, m.message);
        }
      })
      .catch(() => {});
    this.roiCropPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: roiModule, entryPoint: 'cropRoi' },
    });

    const renderModule = device.createShaderModule({ label: 'render.wgsl', code: renderWgsl });
    void renderModule
      .getCompilationInfo()
      .then((info) => {
        for (const m of info.messages) {
          if (m.type === 'error') console.error('[WGSL render.wgsl]', m.lineNum, m.message);
        }
      })
      .catch(() => {});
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

    this.synthSnapCanvas = new OffscreenCanvas(FRAME_W, FRAME_H);
    this.synthSnapCtx = this.synthSnapCanvas.getContext('webgpu');
    if (this.synthSnapCtx) {
      this.synthSnapCtx.configure({
        device,
        format: presentationFormat,
        alphaMode: 'opaque',
      });
    } else {
      this.synthSnap2dCtx = this.synthSnapCanvas.getContext('2d');
      this.synthReadbackBytesPerRow = Math.ceil((FRAME_W * 4) / 256) * 256;
      this.synthReadbackBuf = device.createBuffer({
        size: this.synthReadbackBytesPerRow * FRAME_H,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }

    this.roiSnapCanvas = new OffscreenCanvas(ROI_SIZE, ROI_SIZE);
    this.roiSnapCtx = this.roiSnapCanvas.getContext('webgpu');
    if (this.roiSnapCtx) {
      this.roiSnapCtx.configure({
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

    this.inFlightAccum = [makeTex(PYR_L0_W, PYR_L0_H, 'rgba16float'), makeTex(PYR_L0_W, PYR_L0_H, 'rgba16float')];
    this.sinceAnchorAccum = [makeTex(PYR_L0_W, PYR_L0_H, 'rgba16float'), makeTex(PYR_L0_W, PYR_L0_H, 'rgba16float')];
    this.maskSinceAnchorAccum = [
      makeTex(PYR_L0_W, PYR_L0_H, 'rgba16float'),
      makeTex(PYR_L0_W, PYR_L0_H, 'rgba16float'),
    ];

    this.rawDepthTex = makeTex(FIELD_W, FIELD_H, 'rgba16float');
    this.anchorDepthTex = makeTex(FIELD_W, FIELD_H, 'rgba16float');
    this.displayDepth = [makeTex(FIELD_W, FIELD_H, 'rgba16float'), makeTex(FIELD_W, FIELD_H, 'rgba16float')];

    this.anchorMaskTex = makeTex(FIELD_W, FIELD_H, 'rgba16float');
    this.displayMask = [makeTex(FIELD_W, FIELD_H, 'rgba16float'), makeTex(FIELD_W, FIELD_H, 'rgba16float')];

    this.feedbackTex = [
      makeTex(FEEDBACK_W, FEEDBACK_H, 'rgba16float'),
      makeTex(FEEDBACK_W, FEEDBACK_H, 'rgba16float'),
    ];
    this.roiTex = makeTex(ROI_SIZE, ROI_SIZE, 'rgba8unorm');

    this.modelInputBuf = device.createBuffer({
      size: 3 * DEPTH_MODEL_SIZE * DEPTH_MODEL_SIZE * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.uploadDepthBuf = device.createBuffer({
      size: DEPTH_MODEL_SIZE * DEPTH_MODEL_SIZE * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.uploadMaskBuf = device.createBuffer({
      size: MAX_MASK_SIZE * MAX_MASK_SIZE * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.posePointsBuf = device.createBuffer({
      size: POSE_KEYPOINT_COUNT * 4 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.boxesBuf = device.createBuffer({
      size: MAX_BOXES * 8 * 4,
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

    this.synthUniformBuf = makeUniform(16);
    this.synthSnapUniformBuf = makeUniform(32);
    this.blitUniformBuf = makeUniform(16);
    this.lumaUniformBuf = makeUniform(16);
    this.downL1UniformBuf = makeUniform(16);
    this.downL2UniformBuf = makeUniform(16);
    this.packUniformBuf = makeUniform(16);
    this.flowL2UniformBuf = makeUniform(16);
    this.flowL1UniformBuf = makeUniform(16);
    this.flowL0UniformBuf = makeUniform(16);
    this.accumInFlightUniformBuf = makeUniform(16);
    this.accumSinceAnchorUniformBuf = makeUniform(16);
    this.accumMaskSinceAnchorUniformBuf = makeUniform(16);
    this.reduceUniformBuf = makeUniform(16);
    this.unpackUniformBuf = makeUniform(16);
    this.unpackMaskUniformBuf = makeUniform(16);
    this.catchUpUniformBuf = makeUniform(16);
    this.projectUniformBuf = makeUniform(16);
    this.projectMaskUniformBuf = makeUniform(16);
    this.feedbackUniformBuf = makeUniform(32);
    this.roiUniformBuf = makeUniform(16);
    this.renderUniformBuf = makeUniform(32);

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

    const snapAb = new ArrayBuffer(32);
    new Float32Array(snapAb, 0, 1).set([0.0]);
    new Uint32Array(snapAb, 4, 1).set([VIEW_MODE_INDEX.source]);
    new Float32Array(snapAb, 8, 6).set([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    device.queue.writeBuffer(this.synthSnapUniformBuf, 0, snapAb);
  }

  resetStats(): void {
    this.droppedFrames = 0;
    this.lastSlowErrorLogged = false;
  }

  /** Resets frame delta baseline after tab hide or view switch so resume never spikes dtMs/droppedFrames. */
  resetTiming(): void {
    this.lastRafTs = 0;
  }

  /** Invalidates any in-flight async ML dispatches and discards staged slow-lane outputs. */
  invalidateInFlight(): void {
    this.dispatchEpoch += 1;
    this.pendingZeroCopy?.dispose();
    this.pendingZeroCopy = null;
    this.pendingNaive = null;
    this.pendingWorker = null;
    this.pendingMask = null;
    this.pendingPose = null;
    this.pendingDetect = null;
    this.pendingInFlightReset = true;
  }

  private ensureUploadBuffer(kind: 'depth' | 'mask', requiredBytes: number): GPUBuffer {
    const current = kind === 'depth' ? this.uploadDepthBuf : this.uploadMaskBuf;
    if (requiredBytes <= current.size) return current;
    const nextSize = Math.ceil(requiredBytes / 256) * 256;
    const next = this.gpu.device.createBuffer({
      size: nextSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    current.destroy();
    if (kind === 'depth') {
      this.uploadDepthBuf = next;
    } else {
      this.uploadMaskBuf = next;
    }
    return next;
  }

  private scheduleSynthReadback(): void {
    if (!this.synthReadbackBuf || !this.synthSnap2dCtx || this.synthReadbackInFlight || this.destroyed) {
      return;
    }
    const buf = this.synthReadbackBuf;
    const ctx2d = this.synthSnap2dCtx;
    const bpr = this.synthReadbackBytesPerRow;
    this.synthReadbackInFlight = true;
    buf
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        if (this.destroyed) {
          buf.unmap();
          return;
        }
        const mapped = new Uint8Array(buf.getMappedRange());
        const img = ctx2d.createImageData(FRAME_W, FRAME_H);
        const dst = img.data;
        const rowBytes = FRAME_W * 4;
        for (let y = 0; y < FRAME_H; y++) {
          const srcOff = y * bpr;
          dst.set(mapped.subarray(srcOff, srcOff + rowBytes), y * rowBytes);
        }
        buf.unmap();
        ctx2d.putImageData(img, 0, 0);
      })
      .catch(() => {
        // Ignore map rejection during device loss / destroy.
      })
      .finally(() => {
        this.synthReadbackInFlight = false;
      });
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
    return (
      this.depthDispatching ||
      (config.ioMode === 'worker-isolated' ? this.workerClient.isBusy : this.depthEngine.isBusy)
    );
  }

  step(
    nowMs: number,
    config: PipelineConfig,
    canvasEl: HTMLCanvasElement,
    flags?: GraphExecutionFlags,
    targetContext?: GPUCanvasContext,
  ): TelemetrySnapshot {
    const f: GraphExecutionFlags = flags ?? {
      useFlow: true,
      useDepth: true,
      useDepthWarp: config.warpEnabled,
      useMask: true,
      useMaskWarp: config.warpEnabled,
      usePose: true,
      useDetect: true,
      useRoi: true,
      useFeedback: true,
      depthFromSynth: false,
    };

    if (
      (this.lastTrackedIoMode !== null && this.lastTrackedIoMode !== config.ioMode) ||
      (this.lastTrackedSourceKind !== null && this.lastTrackedSourceKind !== this.source.kind)
    ) {
      this.invalidateInFlight();
    }
    this.lastTrackedIoMode = config.ioMode;
    this.lastTrackedSourceKind = this.source.kind;

    const dtMs = this.lastRafTs > 0 ? Math.min(200, Math.max(0, nowMs - this.lastRafTs)) : 16.67;
    this.lastRafTs = nowMs;
    this.smoothFrameMs = this.smoothFrameMs * 0.9 + dtMs * 0.1;

    if (this.frameCounter > 15 && dtMs > 25) {
      this.droppedFrames += 1;
    }

    const isPausedHold = this.source.paused && this.frameCounter > 0;
    if (!this.source.paused) {
      this.simTime += dtMs * 0.001;
    }

    const { device, canvasContext } = this.gpu;
    const encoder = device.createCommandEncoder();
    const timerSlot = this.timer.beginSlot();
    let firstPassTimestampUsed = false;

    // 1. Ingest video, WebCodecs stepped VideoFrame, or procedural synth frame
    const wcFrame = this.source.activeWebCodecsFrame;
    const useVideo = this.source.hasReadyVideoFrame();
    if (!isPausedHold || wcFrame) {
      if (wcFrame || useVideo) {
        const extTex = device.importExternalTexture({ source: wcFrame ?? this.source.video });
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
        firstPassTimestampUsed = true;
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
        firstPassTimestampUsed = true;
        pass.setPipeline(this.synthPipeline);
        pass.setBindGroup(0, synthBg);
        pass.dispatchWorkgroups(ceilDiv(FRAME_W, 8), ceilDiv(FRAME_H, 8));
        pass.end();
      }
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
      const pass = encoder.beginComputePass(
        !firstPassTimestampUsed && timerSlot.firstPassWrites
          ? { timestampWrites: timerSlot.firstPassWrites }
          : undefined,
      );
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

    // 3. 3-level coarse-to-fine optical flow (L2 -> L1 -> L0)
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
        { binding: 4, resource: this.flowL0[prevFlowIdx].createView() },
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

    const writeAccumParams = (buf: GPUBuffer, reset: boolean, gain: number) => {
      const ab = new ArrayBuffer(16);
      new Uint32Array(ab, 0, 3).set([PYR_L0_W, PYR_L0_H, reset ? 1 : 0]);
      new Float32Array(ab, 12, 1).set([gain]);
      device.queue.writeBuffer(buf, 0, ab);
    };

    // 4. Advance in-flight depth flow accumulator
    const prevInFlightIdx = this.inFlightIdx;
    const currInFlightIdx = 1 - this.inFlightIdx;
    this.inFlightIdx = currInFlightIdx;

    writeAccumParams(
      this.accumInFlightUniformBuf,
      this.pendingInFlightReset || this.frameCounter === 0 || !f.useFlow,
      f.useFlow && f.useDepthWarp ? 1.0 : 0.0,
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

    // 5. Consume arrived slow-lane depth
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
      device.queue.writeBuffer(this.unpackUniformBuf, 0, new Uint32Array([res.width, res.height, FIELD_W, FIELD_H]));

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
      unpackPass.dispatchWorkgroups(ceilDiv(FIELD_W, 8), ceilDiv(FIELD_H, 8));
      unpackPass.end();
    } else if (this.pendingWorker || this.pendingNaive) {
      const res = this.pendingWorker ?? this.pendingNaive!;
      this.pendingWorker = null;
      this.pendingNaive = null;
      this.lastSlowLaneMs = res.inferenceMs;
      slowTickJustRan = true;

      const uploadDepthBuf = this.ensureUploadBuffer('depth', res.normalizedDepth.byteLength);
      device.queue.writeBuffer(
        uploadDepthBuf,
        0,
        res.normalizedDepth.buffer,
        res.normalizedDepth.byteOffset,
        res.normalizedDepth.byteLength,
      );
      device.queue.writeBuffer(this.unpackUniformBuf, 0, new Uint32Array([res.width, res.height, FIELD_W, FIELD_H]));
      const unpackBg = device.createBindGroup({
        layout: this.unpackDepthPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.unpackUniformBuf } },
          { binding: 1, resource: { buffer: uploadDepthBuf } },
          { binding: 2, resource: { buffer: this.unitBoundsBuf } },
          { binding: 3, resource: this.rawDepthTex.createView() },
        ],
      });
      const unpackPass = encoder.beginComputePass();
      unpackPass.setPipeline(this.unpackDepthPipeline);
      unpackPass.setBindGroup(0, unpackBg);
      unpackPass.dispatchWorkgroups(ceilDiv(FIELD_W, 8), ceilDiv(FIELD_H, 8));
      unpackPass.end();
    } else if ((!modelReady || f.depthFromSynth) && !useVideo && this.frameCounter % config.cadence === 0) {
      slowTickJustRan = true;
    }

    if (slowTickJustRan) {
      const usingSynthDepth = (!modelReady || f.depthFromSynth) && !useVideo;
      const catchUpSrc = usingSynthDepth ? this.synthDepthTex : this.rawDepthTex;
      const catchUpGain = usingSynthDepth ? 0.0 : f.useFlow && f.useDepthWarp ? config.advectGain : 0.0;

      const catchAb = new ArrayBuffer(16);
      new Uint32Array(catchAb, 0, 2).set([FIELD_W, FIELD_H]);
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
      pass.dispatchWorkgroups(ceilDiv(FIELD_W, 8), ceilDiv(FIELD_H, 8));
      pass.end();

      this.framesSinceAnchor = 0;
      this.hasAnchor = true;
    } else {
      this.framesSinceAnchor += 1;
    }

    // 6. Advance since-anchor depth flow & single-hop projectDepth
    const prevSinceIdx = this.sinceAnchorIdx;
    const currSinceIdx = 1 - this.sinceAnchorIdx;
    this.sinceAnchorIdx = currSinceIdx;

    writeAccumParams(
      this.accumSinceAnchorUniformBuf,
      slowTickJustRan || this.frameCounter === 0 || !f.useFlow,
      f.useFlow && f.useDepthWarp ? 1.0 : 0.0,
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

    const prevDispIdx = this.displayDepthIdx;
    const currDispIdx = 1 - this.displayDepthIdx;
    this.displayDepthIdx = currDispIdx;

    const blendAlpha = !this.hasAnchor ? 1.0 : this.framesSinceAnchor < 4 ? 0.32 : 0.58;
    const projAb = new ArrayBuffer(16);
    new Uint32Array(projAb, 0, 2).set([FIELD_W, FIELD_H]);
    new Float32Array(projAb, 8, 2).set([f.useFlow && f.useDepthWarp ? config.advectGain : 0.0, blendAlpha]);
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
      pass.dispatchWorkgroups(ceilDiv(FIELD_W, 8), ceilDiv(FIELD_H, 8));
      pass.end();
    }

    // 7. Consume arrived MaskField (MODNet) & warp smoothly with optical flow
    let maskJustArrived = false;
    if (this.pendingMask) {
      const m = this.pendingMask;
      this.pendingMask = null;
      this.lastMaskMs = m.inferenceMs;
      this.hasMaskData = true;
      maskJustArrived = true;
      this.framesSinceMaskAnchor = 0;

      const uploadMaskBuf = this.ensureUploadBuffer('mask', m.maskData.byteLength);
      device.queue.writeBuffer(
        uploadMaskBuf,
        0,
        m.maskData.buffer,
        m.maskData.byteOffset,
        m.maskData.byteLength,
      );
      device.queue.writeBuffer(
        this.unpackMaskUniformBuf,
        0,
        new Uint32Array([m.width, m.height, FIELD_W, FIELD_H]),
      );
      const unpackMaskBg = device.createBindGroup({
        layout: this.unpackMaskPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.unpackMaskUniformBuf } },
          { binding: 1, resource: { buffer: uploadMaskBuf } },
          { binding: 2, resource: this.anchorMaskTex.createView() },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.unpackMaskPipeline);
      pass.setBindGroup(0, unpackMaskBg);
      pass.dispatchWorkgroups(ceilDiv(FIELD_W, 8), ceilDiv(FIELD_H, 8));
      pass.end();
    } else {
      this.framesSinceMaskAnchor += 1;
    }

    const prevMaskSinceIdx = this.maskSinceAnchorIdx;
    const currMaskSinceIdx = 1 - this.maskSinceAnchorIdx;
    this.maskSinceAnchorIdx = currMaskSinceIdx;

    writeAccumParams(
      this.accumMaskSinceAnchorUniformBuf,
      maskJustArrived || this.frameCounter === 0 || !f.useFlow,
      f.useFlow && f.useMaskWarp ? 1.0 : 0.0,
    );
    const accumMaskSinceBg = device.createBindGroup({
      layout: this.accumFlowPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.accumMaskSinceAnchorUniformBuf } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: this.maskSinceAnchorAccum[prevMaskSinceIdx].createView() },
        { binding: 3, resource: this.flowL0[currFlowIdx].createView() },
        { binding: 4, resource: this.maskSinceAnchorAccum[currMaskSinceIdx].createView() },
      ],
    });
    {
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.accumFlowPipeline);
      pass.setBindGroup(0, accumMaskSinceBg);
      pass.dispatchWorkgroups(ceilDiv(PYR_L0_W, 8), ceilDiv(PYR_L0_H, 8));
      pass.end();
    }

    const prevMaskDispIdx = this.displayMaskIdx;
    const currMaskDispIdx = 1 - this.displayMaskIdx;
    this.displayMaskIdx = currMaskDispIdx;

    const maskBlendAlpha = !this.hasMaskData ? 1.0 : this.framesSinceMaskAnchor < 3 ? 0.42 : 0.65;
    const projMaskAb = new ArrayBuffer(16);
    new Uint32Array(projMaskAb, 0, 2).set([FIELD_W, FIELD_H]);
    new Float32Array(projMaskAb, 8, 2).set([f.useFlow && f.useMaskWarp ? config.advectGain : 0.0, maskBlendAlpha]);
    device.queue.writeBuffer(this.projectMaskUniformBuf, 0, projMaskAb);

    const projectMaskBg = device.createBindGroup({
      layout: this.projectDepthPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.projectMaskUniformBuf } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: this.anchorMaskTex.createView() },
        { binding: 3, resource: this.maskSinceAnchorAccum[currMaskSinceIdx].createView() },
        { binding: 4, resource: this.displayMask[prevMaskDispIdx].createView() },
        { binding: 5, resource: this.displayMask[currMaskDispIdx].createView() },
      ],
    });
    {
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.projectDepthPipeline);
      pass.setBindGroup(0, projectMaskBg);
      pass.dispatchWorkgroups(ceilDiv(FIELD_W, 8), ceilDiv(FIELD_H, 8));
      pass.end();
    }

    // 8. Upload latest Pose PointBuffer + YOLO BoxBuffer & run WGSL GPU ROI Crop
    if (this.pendingPose) {
      const p = this.pendingPose;
      this.pendingPose = null;
      this.lastPoseMs = p.inferenceMs;
      this.lastActiveKeypoints = p.activeKeypoints;
      this.hasPoseData = true;
      this.signalBus.updatePoseBuffer(p.points);
      device.queue.writeBuffer(
        this.posePointsBuf,
        0,
        p.points.buffer,
        p.points.byteOffset,
        p.points.byteLength,
      );
    }

    if (this.pendingDetect) {
      const d = this.pendingDetect;
      this.pendingDetect = null;
      this.lastDetectMs = d.inferenceMs;
      this.lastDetectedBoxes = d.boxes;
      this.hasBoxData = d.boxes.length > 0;
      device.queue.writeBuffer(
        this.boxesBuf,
        0,
        d.boxBuffer.buffer,
        d.boxBuffer.byteOffset,
        d.boxBuffer.byteLength,
      );
    }

    if (f.useRoi) {
      const roiAb = new ArrayBuffer(16);
      new Uint32Array(roiAb, 0, 2).set([ROI_SIZE, ROI_SIZE]);
      new Float32Array(roiAb, 8, 2).set([config.roiPadding, f.useDetect && this.hasBoxData ? 1.0 : 0.0]);
      device.queue.writeBuffer(this.roiUniformBuf, 0, roiAb);

      const roiBg = device.createBindGroup({
        layout: this.roiCropPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.roiUniformBuf } },
          { binding: 1, resource: this.sampler },
          { binding: 2, resource: this.frameTex.createView() },
          { binding: 3, resource: { buffer: this.boxesBuf } },
          { binding: 4, resource: this.roiTex.createView() },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.roiCropPipeline);
      pass.setBindGroup(0, roiBg);
      pass.dispatchWorkgroups(ceilDiv(ROI_SIZE, 8), ceilDiv(ROI_SIZE, 8));
      pass.end();
    }

    // 9. Step 60-120fps Flow-Advected Feedback / Trail buffer + Scalar Signal Bus
    const schedule = f.compiledSchedule ?? null;
    const signalValues = schedule
      ? this.signalBus.evaluate(schedule.signalExtractors, this.simTime, this.lastDetectedBoxes)
      : {};

    const fbModVal =
      schedule?.feedbackModSourceNodeId && schedule.feedbackModTarget === 'decay'
        ? signalValues[schedule.feedbackModSourceNodeId]
        : undefined;
    const effectiveTrailDecay =
      fbModVal !== undefined && Number.isFinite(fbModVal)
        ? Math.max(0.5, Math.min(0.99, fbModVal))
        : config.trailDecay;

    const outModVal =
      schedule?.outputModSourceNodeId && schedule.outputModTarget === 'intensity'
        ? signalValues[schedule.outputModSourceNodeId]
        : undefined;
    const effectiveIntensity =
      outModVal !== undefined && Number.isFinite(outModVal)
        ? Math.max(0.05, Math.min(2.0, outModVal))
        : config.intensity;

    const prevFbIdx = this.feedbackIdx;
    const currFbIdx = f.useFeedback ? 1 - this.feedbackIdx : this.feedbackIdx;
    this.feedbackIdx = currFbIdx;

    if (f.useFeedback) {
      const fbAb = new ArrayBuffer(32);
      new Uint32Array(fbAb, 0, 2).set([FEEDBACK_W, FEEDBACK_H]);
      new Float32Array(fbAb, 8, 6).set([
        this.simTime,
        effectiveTrailDecay,
        f.useFlow ? Math.max(0.25, config.advectGain * 1.25) : 0.0,
        f.useMask && this.hasMaskData ? 1.0 : 0.0,
        f.usePose && this.hasPoseData ? 1.0 : 0.0,
        config.feedbackIntensity ?? effectiveIntensity,
      ]);
      device.queue.writeBuffer(this.feedbackUniformBuf, 0, fbAb);

      const feedbackBg = device.createBindGroup({
        layout: this.feedbackPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.feedbackUniformBuf } },
          { binding: 1, resource: this.sampler },
          { binding: 2, resource: this.feedbackTex[prevFbIdx].createView() },
          { binding: 3, resource: this.frameTex.createView() },
          { binding: 4, resource: this.flowL0[currFlowIdx].createView() },
          { binding: 5, resource: this.displayDepth[currDispIdx].createView() },
          { binding: 6, resource: this.displayMask[currMaskDispIdx].createView() },
          { binding: 7, resource: { buffer: this.posePointsBuf } },
          { binding: 8, resource: this.feedbackTex[currFbIdx].createView() },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.feedbackPipeline);
      pass.setBindGroup(0, feedbackBg);
      pass.dispatchWorkgroups(ceilDiv(FEEDBACK_W, 8), ceilDiv(FEEDBACK_H, 8));
      pass.end();
    }

    // 10. Staggered slow-lane worker scheduling (respecting live graph connections & pause state)
    const activeModelSize = this.getActiveEffectiveSize(config);
    const depthCadence = Math.max(1, config.cadence);
    const maskCadence = Math.max(1, config.maskCadence ?? config.cadence);
    const poseCadence = Math.max(1, config.poseCadence ?? Math.max(1, Math.floor(config.cadence / 2)));
    const detectCadence = Math.max(1, config.detectCadence ?? config.cadence);

    const allowSlowDispatch = !isPausedHold;
    const shouldLaunchDepth =
      allowSlowDispatch &&
      f.useDepth &&
      !f.depthFromSynth &&
      modelReady &&
      !this.isModelBusy(config) &&
      this.frameCounter % depthCadence === 0;
    const shouldLaunchMask =
      allowSlowDispatch &&
      f.useMask &&
      this.maskClient.isReady &&
      !this.maskClient.isBusy &&
      !this.maskDispatching &&
      (this.frameCounter + 1) % maskCadence === 0;
    const shouldLaunchPose =
      allowSlowDispatch &&
      f.usePose &&
      this.poseClient.isReady &&
      !this.poseClient.isBusy &&
      !this.poseDispatching &&
      (this.frameCounter + 2) % poseCadence === 0;
    const shouldLaunchDetect =
      allowSlowDispatch &&
      f.useDetect &&
      this.detectClient.isReady &&
      !this.detectClient.isBusy &&
      !this.detectDispatching &&
      (this.frameCounter + 3) % detectCadence === 0;

    if (shouldLaunchDepth && config.ioMode === 'zero-copy') {
      const depthSourceTex = f.depthFromRoi && f.useRoi ? this.roiTex : this.frameTex;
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
          { binding: 2, resource: depthSourceTex.createView() },
          { binding: 3, resource: { buffer: this.modelInputBuf } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.packDepthPipeline);
      pass.setBindGroup(0, packBg);
      pass.dispatchWorkgroups(ceilDiv(activeModelSize, 8), ceilDiv(activeModelSize, 8));
      pass.end();
    }

    const needsSynthSnap =
      !useVideo &&
      ((shouldLaunchDepth && (config.ioMode === 'worker-isolated' || config.ioMode === 'naive-cpu')) ||
        shouldLaunchMask ||
        shouldLaunchPose ||
        shouldLaunchDetect);

    let scheduledFallbackReadback = false;
    if (needsSynthSnap) {
      if (this.synthSnapCtx) {
        const snapBg = device.createBindGroup({
          layout: this.renderPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.synthSnapUniformBuf } },
            { binding: 1, resource: this.sampler },
            { binding: 2, resource: this.frameTex.createView() },
            { binding: 3, resource: this.displayDepth[currDispIdx].createView() },
            { binding: 4, resource: this.flowL0[currFlowIdx].createView() },
            { binding: 5, resource: this.displayMask[currMaskDispIdx].createView() },
            { binding: 6, resource: this.feedbackTex[currFbIdx].createView() },
            { binding: 7, resource: { buffer: this.posePointsBuf } },
            { binding: 8, resource: { buffer: this.boxesBuf } },
            { binding: 9, resource: this.roiTex.createView() },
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
      } else if (this.synthReadbackBuf && !this.synthReadbackInFlight) {
        encoder.copyTextureToBuffer(
          { texture: this.frameTex },
          { buffer: this.synthReadbackBuf, bytesPerRow: this.synthReadbackBytesPerRow },
          { width: FRAME_W, height: FRAME_H },
        );
        scheduledFallbackReadback = true;
      }
    }

    // 10b. Encode GPU Signal Reduction + Composable DAG Render-Graph Passes + Optional ROI Snap
    const coreResources: CorePipelineResources = {
      frameTex: this.frameTex,
      roiTex: this.roiTex,
      flowTex: this.flowL0[currFlowIdx],
      depthTex: this.displayDepth[currDispIdx],
      maskTex: this.displayMask[currMaskDispIdx],
      trailsTex: this.feedbackTex[currFbIdx],
      posePointsBuf: this.posePointsBuf,
      hasFlow: f.useFlow,
      hasDepth: f.useDepth,
      hasMask: f.useMask && this.hasMaskData,
      hasPose: f.usePose && this.hasPoseData,
    };

    if (schedule && schedule.passes.length > 0) {
      this.renderGraph.executePasses(
        encoder,
        schedule,
        coreResources,
        signalValues,
        this.simTime,
        dtMs / 1000,
        timerSlot,
      );
    }

    // Run GPU signal reduction AFTER executePasses so fieldRemap depth outputs are respected
    const depthSignalExtractor = schedule?.signalExtractors.find(
      (ex) => ex.source === 'depthCentroid' && ex.depthRef?.sourceKind === 'pool',
    );
    const reductionDepthTex = depthSignalExtractor
      ? this.renderGraph.resolveFieldTex(depthSignalExtractor.depthRef, coreResources.depthTex)
      : coreResources.depthTex;

    const reduceSlot = schedule
      ? this.signalBus.encodeReduction(
          encoder,
          coreResources.flowTex,
          reductionDepthTex,
          schedule.signalExtractors,
        )
      : -1;

    const needsRoiSnap =
      f.useRoi &&
      this.roiSnapCtx !== null &&
      ((shouldLaunchDepth && f.depthFromRoi && config.ioMode !== 'zero-copy') ||
        (shouldLaunchPose && f.poseFromRoi));
    if (needsRoiSnap && this.roiSnapCtx) {
      this.renderGraph.encodeRawBlit(
        encoder,
        this.roiSnapCtx.getCurrentTexture().createView(),
        this.roiTex,
      );
    }

    // 11. Final artistic / composable / contact-sheet render pass (closes GPUQuerySet fast-lane span)
    const useComposablePresent = Boolean(
      schedule && (schedule.hasComposableChain || config.contactSheet),
    );
    const aspect = canvasEl.width / Math.max(canvasEl.height, 1);
    const renderAb = new ArrayBuffer(32);
    new Float32Array(renderAb, 0, 1).set([this.simTime]);
    new Uint32Array(renderAb, 4, 1).set([VIEW_MODE_INDEX[config.viewMode]]);
    new Float32Array(renderAb, 8, 6).set([
      effectiveIntensity,
      aspect,
      f.useMask && this.hasMaskData ? 1.0 : 0.0,
      f.usePose && this.hasPoseData ? 1.0 : 0.0,
      f.useDetect && this.hasBoxData ? 1.0 : 0.0,
      f.useRoi ? 1.0 : 0.0,
    ]);
    device.queue.writeBuffer(this.renderUniformBuf, 0, renderAb);

    const renderBg = device.createBindGroup({
      layout: this.renderPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.renderUniformBuf } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: this.frameTex.createView() },
        { binding: 3, resource: this.displayDepth[currDispIdx].createView() },
        { binding: 4, resource: this.flowL0[currFlowIdx].createView() },
        { binding: 5, resource: this.displayMask[currMaskDispIdx].createView() },
        { binding: 6, resource: this.feedbackTex[currFbIdx].createView() },
        { binding: 7, resource: { buffer: this.posePointsBuf } },
        { binding: 8, resource: { buffer: this.boxesBuf } },
        { binding: 9, resource: this.roiTex.createView() },
      ],
    });

    try {
      const activeCtx = targetContext ?? canvasContext;
      const colorView = activeCtx.getCurrentTexture().createView();
      if (useComposablePresent && schedule) {
        this.renderGraph.encodePresent(
          encoder,
          colorView,
          schedule,
          coreResources,
          Boolean(config.contactSheet),
          Math.max(0.7, effectiveIntensity / 0.7),
          timerSlot.finalPassWrites,
        );
      } else {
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
      }

      this.timer.resolve(encoder, timerSlot);
      device.queue.submit([encoder.finish()]);
      this.timer.scheduleRead(timerSlot);
      this.signalBus.scheduleReductionRead(reduceSlot);
      if (!targetContext && this.mp4Recorder.getStatus().state === 'recording') {
        this.mp4Recorder.captureFrame(canvasEl, nowMs);
      }
      if (scheduledFallbackReadback) {
        this.scheduleSynthReadback();
      }
    } finally {
      if (disposeAfterSubmit) {
        disposeAfterSubmit();
      }
    }

    // 12. Dispatch async slow-lane workers AFTER fast-lane submission
    const bitmapSource: CanvasImageSource =
      wcFrame ?? (useVideo ? this.source.video : this.synthSnapCanvas);
    const depthBitmapSource: CanvasImageSource =
      f.depthFromRoi && f.useRoi && this.roiSnapCtx ? this.roiSnapCanvas : bitmapSource;
    const poseBitmapSource: CanvasImageSource =
      f.poseFromRoi && f.useRoi && this.roiSnapCtx ? this.roiSnapCanvas : bitmapSource;
    const epoch = this.dispatchEpoch;
    let readbacksThisFrame = 0;

    if (shouldLaunchDepth) {
      const seqId = ++this.inferSeq;
      this.depthDispatching = true;

      if (config.ioMode === 'worker-isolated') {
        void createImageBitmap(depthBitmapSource, {
          resizeWidth: activeModelSize,
          resizeHeight: activeModelSize,
          resizeQuality: 'low',
        })
          .then((bitmap) => {
            if (epoch !== this.dispatchEpoch || this.destroyed) {
              bitmap.close();
              return null;
            }
            this.pendingInFlightReset = true;
            return this.workerClient.inferFromBitmap(bitmap, activeModelSize, seqId);
          })
          .then((res) => {
            if (res && epoch === this.dispatchEpoch && !this.destroyed) {
              this.pendingWorker = res;
            }
          })
          .catch((err) => {
            if (!this.lastSlowErrorLogged) {
              console.error('[Kinoform] Depth worker error:', err);
              this.lastSlowErrorLogged = true;
            }
          })
          .finally(() => {
            this.depthDispatching = false;
          });
      } else if (config.ioMode === 'zero-copy') {
        this.pendingInFlightReset = true;
        void this.depthEngine
          .runZeroCopy(this.modelInputBuf, activeModelSize)
          .then((res) => {
            if (!res) return;
            if (epoch !== this.dispatchEpoch || this.destroyed) {
              res.dispose();
              return;
            }
            this.pendingZeroCopy?.dispose();
            this.pendingZeroCopy = res;
          })
          .catch((err) => {
            if (!this.lastSlowErrorLogged) {
              console.error('[Kinoform] Depth zero-copy error:', err);
              this.lastSlowErrorLogged = true;
            }
          })
          .finally(() => {
            this.depthDispatching = false;
          });
      } else {
        readbacksThisFrame = 2;
        this.pendingInFlightReset = true;
        void this.depthEngine
          .runNaiveCpu(depthBitmapSource, activeModelSize)
          .then((res) => {
            if (res && epoch === this.dispatchEpoch && !this.destroyed) {
              this.pendingNaive = res;
            }
          })
          .catch((err) => {
            if (!this.lastSlowErrorLogged) {
              console.error('[Kinoform] Depth naive CPU error:', err);
              this.lastSlowErrorLogged = true;
            }
          })
          .finally(() => {
            this.depthDispatching = false;
          });
      }
    }

    if (shouldLaunchMask) {
      const seqId = ++this.inferSeq;
      const maskSize = this.maskClient.effectiveSize ?? config.maskSize;
      this.maskDispatching = true;
      void createImageBitmap(bitmapSource, {
        resizeWidth: maskSize,
        resizeHeight: maskSize,
        resizeQuality: 'low',
      })
        .then((bitmap) => {
          if (epoch !== this.dispatchEpoch || this.destroyed) {
            bitmap.close();
            return null;
          }
          return this.maskClient.inferFromBitmap(bitmap, maskSize, seqId);
        })
        .then((res) => {
          if (res && epoch === this.dispatchEpoch && !this.destroyed) {
            this.pendingMask = res;
          }
        })
        .catch((err) => {
          console.error('[Kinoform] Mask worker error:', err);
        })
        .finally(() => {
          this.maskDispatching = false;
        });
    }

    if (shouldLaunchPose) {
      const seqId = ++this.inferSeq;
      const poseSize = this.poseClient.inputSize;
      this.poseDispatching = true;
      void createImageBitmap(poseBitmapSource, {
        resizeWidth: poseSize,
        resizeHeight: poseSize,
        resizeQuality: 'low',
      })
        .then((bitmap) => {
          if (epoch !== this.dispatchEpoch || this.destroyed) {
            bitmap.close();
            return null;
          }
          return this.poseClient.inferFromBitmap(bitmap, seqId);
        })
        .then((res) => {
          if (res && epoch === this.dispatchEpoch && !this.destroyed) {
            this.pendingPose = res;
          }
        })
        .catch((err) => {
          console.error('[Kinoform] Pose worker error:', err);
        })
        .finally(() => {
          this.poseDispatching = false;
        });
    }

    if (shouldLaunchDetect) {
      const seqId = ++this.inferSeq;
      this.detectDispatching = true;
      void createImageBitmap(bitmapSource)
        .then((bitmap) => {
          if (epoch !== this.dispatchEpoch || this.destroyed) {
            bitmap.close();
            return null;
          }
          return this.detectClient.inferFromBitmap(
            bitmap,
            seqId,
            config.detectConfThreshold,
            config.detectClassFilter,
          );
        })
        .then((res) => {
          if (res && epoch === this.dispatchEpoch && !this.destroyed) {
            this.pendingDetect = res;
          }
        })
        .catch((err) => {
          console.error('[Kinoform] YOLO worker error:', err);
        })
        .finally(() => {
          this.detectDispatching = false;
        });
    }

    this.frameCounter += 1;

    const poolStats = this.renderGraph.getPoolStats();

    return {
      fps: 1000 / Math.max(this.smoothFrameMs, 0.1),
      dtMs,
      frameMs: this.smoothFrameMs,
      fastLaneGpuMs: this.timer.lastMs,
      slowLaneMs: this.lastSlowLaneMs,
      maskMs: this.lastMaskMs,
      poseMs: this.lastPoseMs,
      detectMs: this.lastDetectMs,
      activeKeypoints: this.lastActiveKeypoints,
      detectedBoxes: this.lastDetectedBoxes,
      readbacksPerFrame: readbacksThisFrame,
      droppedFrames: this.droppedFrames,
      gpuTimersSupported: this.timer.supported,
      modelReady,
      maskReady: this.maskClient.isReady,
      poseReady: this.poseClient.isReady,
      detectReady: this.detectClient.isReady,
      modelBusy: this.isModelBusy(config),
      slowTickJustRan,
      effectiveModelSize:
        config.ioMode === 'worker-isolated'
          ? this.workerClient.effectiveModelSize
          : this.depthEngine.effectiveModelSize,
      nodeGpuMs: this.timer.getNodeMsSnapshot(),
      signalValues,
      poolTexturesActive: poolStats.texturesActive,
      poolVramBytes: poolStats.vramBytes,
      customWgslErrors: this.renderGraph.getCustomWgslErrors(),
      recorderStatus: this.mp4Recorder.getStatus(),
    };
  }

  get isAudioActive(): boolean {
    return this.signalBus.isAudioActive;
  }

  async toggleAudioMic(): Promise<boolean> {
    return this.signalBus.toggleAudioMic();
  }

  async startMp4Recording(
    canvas: HTMLCanvasElement,
    options: { codec: string; bitrateMbps: number; fps: number },
  ): Promise<void> {
    await this.mp4Recorder.start(canvas, options);
  }

  async stopMp4Recording(filename?: string): Promise<boolean> {
    return this.mp4Recorder.stopAndDownload(filename);
  }

  getMp4Status(): Mp4RecorderStatus {
    return this.mp4Recorder.getStatus();
  }

  destroy(): void {
    this.destroyed = true;
    this.invalidateInFlight();
    this.timer.destroy();
    this.renderGraph.destroy();
    this.signalBus.destroy();
    this.mp4Recorder.destroy();
    this.synthSnapCtx?.unconfigure();
    this.roiSnapCtx?.unconfigure();
    this.synthReadbackBuf?.destroy();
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
    this.maskSinceAnchorAccum.forEach((t) => t.destroy());
    this.rawDepthTex.destroy();
    this.anchorDepthTex.destroy();
    this.displayDepth.forEach((t) => t.destroy());
    this.anchorMaskTex.destroy();
    this.displayMask.forEach((t) => t.destroy());
    this.feedbackTex.forEach((t) => t.destroy());
    this.roiTex.destroy();
    this.modelInputBuf.destroy();
    this.uploadDepthBuf.destroy();
    this.uploadMaskBuf.destroy();
    this.posePointsBuf.destroy();
    this.boxesBuf.destroy();
    this.boundsBuf.destroy();
    this.unitBoundsBuf.destroy();
    this.synthUniformBuf.destroy();
    this.synthSnapUniformBuf.destroy();
    this.blitUniformBuf.destroy();
    this.lumaUniformBuf.destroy();
    this.downL1UniformBuf.destroy();
    this.downL2UniformBuf.destroy();
    this.packUniformBuf.destroy();
    this.flowL2UniformBuf.destroy();
    this.flowL1UniformBuf.destroy();
    this.flowL0UniformBuf.destroy();
    this.accumInFlightUniformBuf.destroy();
    this.accumSinceAnchorUniformBuf.destroy();
    this.accumMaskSinceAnchorUniformBuf.destroy();
    this.reduceUniformBuf.destroy();
    this.unpackUniformBuf.destroy();
    this.unpackMaskUniformBuf.destroy();
    this.catchUpUniformBuf.destroy();
    this.projectUniformBuf.destroy();
    this.projectMaskUniformBuf.destroy();
    this.feedbackUniformBuf.destroy();
    this.roiUniformBuf.destroy();
    this.renderUniformBuf.destroy();
  }
}
