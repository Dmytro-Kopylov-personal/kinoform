// Topological Render-Graph Executor for Kinoform.
//
// Executes CompiledGraphSchedule passes in Kahn topological order using:
//   - Lifetime-aliased Transient GPUTexture Pools (960x540 rgba16float & 320x180 rgba16float)
//   - Dedicated per-pass uniform buffers (zero writeBuffer hazards inside a single GPUCommandEncoder)
//   - Hot-compiled CustomWGSL compute pipeline cache with last-good fallback & line diagnostics
//   - Stateful GPU simulation pools (65k Particles, 2D Navier-Stokes / Gray-Scott, 2-Pass Fresnel)
//   - Per-node GPUQuerySet timestamps via TimerFrameSession
//   - Fullscreen & 6-tile Contact Sheet presentation

import shaderEffectWgsl from '../shaders/shaderEffect.wgsl?raw';
import blendCompositorWgsl from '../shaders/blendCompositor.wgsl?raw';
import fieldRemapWgsl from '../shaders/fieldRemap.wgsl?raw';
import particlesWgsl from '../shaders/particles.wgsl?raw';
import fluidSimWgsl from '../shaders/fluidSim.wgsl?raw';
import fresnelOpticsWgsl from '../shaders/fresnelOptics.wgsl?raw';
import contactSheetWgsl from '../shaders/contactSheet.wgsl?raw';
import {
  CUSTOM_WGSL_PRELUDE_LINES,
  DEFAULT_CUSTOM_WGSL,
  assembleCustomWgsl,
} from '../shaders/customWgslTemplate';
import type { TimerFrameSession } from './timers';
import type {
  CompiledGraphSchedule,
  CompiledPass,
  CompiledPassInputRef,
  CustomWgslDiagnostic,
} from '../types';

const TEX_W = 960;
const TEX_H = 540;
const FIELD_W = 320;
const FIELD_H = 180;
const FLUID_W = 384;
const FLUID_H = 216;
const FRESNEL_W = 480;
const FRESNEL_H = 270;
const PARTICLE_COUNT = 65_536;
const MAX_UNIFORM_SLOTS = 32;

const EFFECT_INDEX: Record<string, number> = {
  refract: 0,
  chromatic: 1,
  dof: 2,
  sobel: 3,
  kawase: 4,
  dither: 5,
  normalMap: 6,
  filmGrade: 7,
};

const BLEND_INDEX: Record<string, number> = {
  over: 0,
  add: 1,
  screen: 2,
  multiply: 3,
  difference: 4,
  depthMerge: 5,
};

export interface CorePipelineResources {
  frameTex: GPUTexture;
  roiTex: GPUTexture;
  flowTex: GPUTexture;
  depthTex: GPUTexture;
  maskTex: GPUTexture;
  trailsTex: GPUTexture;
  posePointsBuf: GPUBuffer;
  hasFlow: boolean;
  hasDepth: boolean;
  hasMask: boolean;
  hasPose: boolean;
}

interface CustomWgslEntry {
  sourceCode: string;
  compilingCode: string | null;
  pipeline: GPUComputePipeline | null;
  diagnostics: CustomWgslDiagnostic[];
}

interface ParticleSimState {
  buf: GPUBuffer;
  trails: [GPUTexture, GPUTexture];
  trailIdx: number;
}

interface FluidSimState {
  vel: [GPUTexture, GPUTexture];
  pres: [GPUTexture, GPUTexture];
  div: GPUTexture;
  dye: [GPUTexture, GPUTexture];
  rd: [GPUTexture, GPUTexture];
  velIdx: number;
  presIdx: number;
  dyeIdx: number;
  rdIdx: number;
}

function ceilDiv(a: number, b: number): number {
  return Math.ceil(a / b);
}

function numParam(
  params: Record<string, string | number | boolean>,
  key: string,
  fallback: number,
  modTarget: string,
  modValue: number | undefined,
  lo = -Infinity,
  hi = Infinity,
): number {
  let raw = fallback;
  if (modValue !== undefined && Number.isFinite(modValue) && modTarget === key) {
    raw = modValue;
  } else {
    const v = params[key];
    if (typeof v === 'number' && Number.isFinite(v)) {
      raw = v;
    }
  }
  return Math.max(lo, Math.min(hi, raw));
}

export class RenderGraphExecutor {
  private readonly device: GPUDevice;
  private readonly sampler: GPUSampler;

  // Core composable pipelines
  private readonly effectPipeline: GPUComputePipeline;
  private readonly blendPipeline: GPUComputePipeline;
  private readonly remapPipeline: GPUComputePipeline;
  private readonly presentPipeline: GPURenderPipeline;

  // Particle simulation pipelines & per-node GPU state
  private readonly particleFadePipeline: GPUComputePipeline;
  private readonly particleStepPipeline: GPUComputePipeline;
  private readonly particleRenderPipeline: GPURenderPipeline;
  private readonly particleStates = new Map<string, ParticleSimState>();

  // Explicit bind group layouts (prevents layout:'auto' from stripping unused bindings in fluid & custom WGSL)
  private readonly fluidBindGroupLayout: GPUBindGroupLayout;
  private readonly customBindGroupLayout: GPUBindGroupLayout;
  private readonly customPipelineLayout: GPUPipelineLayout;

  // Fluid & Reaction-Diffusion pipelines & per-node GPU state
  private readonly fluidAdvectVelPipeline: GPUComputePipeline;
  private readonly fluidDivPipeline: GPUComputePipeline;
  private readonly fluidJacobiPipeline: GPUComputePipeline;
  private readonly fluidProjectPipeline: GPUComputePipeline;
  private readonly fluidAdvectDyePipeline: GPUComputePipeline;
  private readonly fluidUpsampleDyePipeline: GPUComputePipeline;
  private readonly fluidRdStepPipeline: GPUComputePipeline;
  private readonly fluidRdRenderPipeline: GPUComputePipeline;
  private readonly fluidStates = new Map<string, FluidSimState>();

  // Fresnel wave-optics pipelines & complex intermediate buffers
  private readonly fresnelHPipeline: GPUComputePipeline;
  private readonly fresnelVPipeline: GPUComputePipeline;
  private fresnelReTex: GPUTexture | null = null;
  private fresnelImTex: GPUTexture | null = null;

  // Transient texture pools (grown lazily to match schedule.poolSlotCount / fieldPoolSlotCount)
  private readonly texPool: GPUTexture[] = [];
  private readonly fieldPool: GPUTexture[] = [];

  // Dedicated uniform buffer pool (grown lazily to match pass count, zero write hazards)
  private readonly passUniformBufs: GPUBuffer[] = [];
  private readonly presentUniformBuf: GPUBuffer;
  private readonly roiPresentUniformBuf: GPUBuffer;

  // Live-compiled CustomWGSL cache keyed by nodeId
  private readonly customCache = new Map<string, CustomWgslEntry>();
  private readonly fallbackCustomPipeline: GPUComputePipeline;

  // Pool telemetry
  private activeTexSlots = 0;
  private activeFieldSlots = 0;
  private destroyed = false;

  constructor(device: GPUDevice, sampler: GPUSampler, presentationFormat: GPUTextureFormat) {
    this.device = device;
    this.sampler = sampler;

    this.effectPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: shaderEffectWgsl }), entryPoint: 'csMain' },
    });
    this.blendPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: blendCompositorWgsl }), entryPoint: 'csMain' },
    });
    this.remapPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: fieldRemapWgsl }), entryPoint: 'csMain' },
    });

    const particlesMod = device.createShaderModule({ code: particlesWgsl });
    this.particleFadePipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: particlesMod, entryPoint: 'csFade' },
    });
    this.particleStepPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: particlesMod, entryPoint: 'csStep' },
    });
    this.particleRenderPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: particlesMod, entryPoint: 'vsParticle' },
      fragment: {
        module: particlesMod,
        entryPoint: 'fsParticle',
        targets: [
          {
            format: 'rgba16float',
            blend: {
              color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
            },
          },
        ],
      },
      primitive: { topology: 'triangle-list' },
    });

    const fluidMod = device.createShaderModule({ code: fluidSimWgsl });
    this.fluidBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        {
          binding: 5,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba16float' },
        },
      ],
    });
    const fluidPipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [this.fluidBindGroupLayout],
    });
    this.fluidAdvectVelPipeline = device.createComputePipeline({
      layout: fluidPipelineLayout,
      compute: { module: fluidMod, entryPoint: 'csAdvectVel' },
    });
    this.fluidDivPipeline = device.createComputePipeline({
      layout: fluidPipelineLayout,
      compute: { module: fluidMod, entryPoint: 'csDivergence' },
    });
    this.fluidJacobiPipeline = device.createComputePipeline({
      layout: fluidPipelineLayout,
      compute: { module: fluidMod, entryPoint: 'csJacobiPressure' },
    });
    this.fluidProjectPipeline = device.createComputePipeline({
      layout: fluidPipelineLayout,
      compute: { module: fluidMod, entryPoint: 'csProjectVel' },
    });
    this.fluidAdvectDyePipeline = device.createComputePipeline({
      layout: fluidPipelineLayout,
      compute: { module: fluidMod, entryPoint: 'csAdvectDye' },
    });
    this.fluidUpsampleDyePipeline = device.createComputePipeline({
      layout: fluidPipelineLayout,
      compute: { module: fluidMod, entryPoint: 'csUpsampleDye' },
    });
    this.fluidRdStepPipeline = device.createComputePipeline({
      layout: fluidPipelineLayout,
      compute: { module: fluidMod, entryPoint: 'csReactionDiffusion' },
    });
    this.fluidRdRenderPipeline = device.createComputePipeline({
      layout: fluidPipelineLayout,
      compute: { module: fluidMod, entryPoint: 'csRenderRD' },
    });

    const fresnelMod = device.createShaderModule({ code: fresnelOpticsWgsl });
    this.fresnelHPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: fresnelMod, entryPoint: 'csFresnelH' },
    });
    this.fresnelVPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: fresnelMod, entryPoint: 'csFresnelV' },
    });

    const presentMod = device.createShaderModule({ code: contactSheetWgsl });
    this.presentPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: presentMod, entryPoint: 'vsMain' },
      fragment: {
        module: presentMod,
        entryPoint: 'fsMain',
        targets: [{ format: presentationFormat }],
      },
      primitive: { topology: 'triangle-list' },
    });

    this.customBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        {
          binding: 7,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba16float' },
        },
      ],
    });
    this.customPipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [this.customBindGroupLayout],
    });
    this.fallbackCustomPipeline = device.createComputePipeline({
      layout: this.customPipelineLayout,
      compute: {
        module: device.createShaderModule({ code: assembleCustomWgsl(DEFAULT_CUSTOM_WGSL) }),
        entryPoint: 'csMain',
      },
    });

    for (let i = 0; i < MAX_UNIFORM_SLOTS; i++) {
      this.passUniformBufs.push(
        device.createBuffer({
          size: 64,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        }),
      );
    }
    this.presentUniformBuf = device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.roiPresentUniformBuf = device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  private createPoolTexture(w: number, h: number, renderTarget = false): GPUTexture {
    return this.device.createTexture({
      size: [w, h],
      format: 'rgba16float',
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.STORAGE_BINDING |
        GPUTextureUsage.COPY_SRC |
        GPUTextureUsage.COPY_DST |
        (renderTarget ? GPUTextureUsage.RENDER_ATTACHMENT : 0),
    });
  }

  private ensureTexPool(count: number): void {
    this.activeTexSlots = count;
    while (this.texPool.length < count) {
      this.texPool.push(this.createPoolTexture(TEX_W, TEX_H, true));
    }
  }

  private ensureFieldPool(count: number): void {
    this.activeFieldSlots = count;
    while (this.fieldPool.length < count) {
      this.fieldPool.push(this.createPoolTexture(FIELD_W, FIELD_H, false));
    }
  }

  private getOrCreateParticleState(nodeId: string): ParticleSimState {
    let st = this.particleStates.get(nodeId);
    if (!st) {
      const init = new Float32Array(PARTICLE_COUNT * 8);
      for (let i = 0; i < PARTICLE_COUNT; i++) {
        const b = i * 8;
        init[b] = Math.random();
        init[b + 1] = Math.random();
        init[b + 2] = Math.random();
        init[b + 3] = Math.random() * 100;
        init[b + 4] = 0;
        init[b + 5] = 0;
        init[b + 6] = 0.5;
        init[b + 7] = 1.0;
      }
      const buf = this.device.createBuffer({
        size: init.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(buf, 0, init);
      st = {
        buf,
        trails: [
          this.createPoolTexture(TEX_W, TEX_H, true),
          this.createPoolTexture(TEX_W, TEX_H, true),
        ],
        trailIdx: 0,
      };
      this.particleStates.set(nodeId, st);
    }
    return st;
  }

  private getOrCreateFluidState(nodeId: string): FluidSimState {
    let st = this.fluidStates.get(nodeId);
    if (!st) {
      st = {
        vel: [this.createPoolTexture(FLUID_W, FLUID_H), this.createPoolTexture(FLUID_W, FLUID_H)],
        pres: [this.createPoolTexture(FLUID_W, FLUID_H), this.createPoolTexture(FLUID_W, FLUID_H)],
        div: this.createPoolTexture(FLUID_W, FLUID_H),
        dye: [this.createPoolTexture(FLUID_W, FLUID_H), this.createPoolTexture(FLUID_W, FLUID_H)],
        rd: [this.createPoolTexture(FLUID_W, FLUID_H), this.createPoolTexture(FLUID_W, FLUID_H)],
        velIdx: 0,
        presIdx: 0,
        dyeIdx: 0,
        rdIdx: 0,
      };
      this.fluidStates.set(nodeId, st);
    }
    return st;
  }

  private ensureFresnelResources(): void {
    if (!this.fresnelReTex) {
      this.fresnelReTex = this.createPoolTexture(FRESNEL_W, FRESNEL_H);
      this.fresnelImTex = this.createPoolTexture(FRESNEL_W, FRESNEL_H);
    }
  }

  private resolveTexture(
    ref: CompiledPassInputRef | undefined,
    fallback: GPUTexture,
    core: CorePipelineResources,
    isField = false,
  ): GPUTexture {
    if (!ref) return fallback;
    switch (ref.sourceKind) {
      case 'pool':
        return isField
          ? (this.fieldPool[ref.poolSlot] ?? fallback)
          : (this.texPool[ref.poolSlot] ?? fallback);
      case 'frame':
        return core.frameTex;
      case 'roi':
        return core.roiTex;
      case 'flow':
        return core.flowTex;
      case 'depth':
        return core.depthTex;
      case 'mask':
        return core.maskTex;
      case 'trails':
        return core.trailsTex;
      default:
        return fallback;
    }
  }

  /**
   * Returns the latest valid GPUComputePipeline for a CustomWGSL node, compiling asynchronously
   * whenever `userCode` changes and preserving the last-good pipeline if compilation fails.
   */
  private getOrCompileCustomPipeline(nodeId: string, userCode: string): GPUComputePipeline {
    let entry = this.customCache.get(nodeId);
    if (!entry) {
      entry = {
        sourceCode: '',
        compilingCode: null,
        pipeline: this.fallbackCustomPipeline,
        diagnostics: [],
      };
      this.customCache.set(nodeId, entry);
    }

    if (entry.sourceCode !== userCode && entry.compilingCode !== userCode) {
      entry.compilingCode = userCode;
      const fullSource = assembleCustomWgsl(userCode);
      // Scope shader validation errors so live-typing typos never trigger uncaptured device error banners
      this.device.pushErrorScope('validation');
      const module = this.device.createShaderModule({ code: fullSource });
      void this.device.popErrorScope().catch(() => {});

      void module
        .getCompilationInfo()
        .then((info) => {
          if (this.destroyed || entry.compilingCode !== userCode) return;
          const diagnostics: CustomWgslDiagnostic[] = info.messages.map((m) => ({
            line: Math.max(1, m.lineNum - CUSTOM_WGSL_PRELUDE_LINES),
            column: m.linePos,
            severity: m.type === 'error' ? 'error' : m.type === 'warning' ? 'warning' : 'info',
            message: m.message,
          }));
          entry.diagnostics = diagnostics;
          const hasError = diagnostics.some((d) => d.severity === 'error');
          if (hasError) {
            // Keep last valid pipeline running smoothly without crashing the stage!
            entry.sourceCode = userCode;
            entry.compilingCode = null;
            return;
          }
          return this.device
            .createComputePipelineAsync({
              layout: this.customPipelineLayout,
              compute: { module, entryPoint: 'csMain' },
            })
            .then((pipeline) => {
              if (this.destroyed || entry.compilingCode !== userCode) return;
              entry.pipeline = pipeline;
              entry.sourceCode = userCode;
              entry.compilingCode = null;
            });
        })
        .catch((err) => {
          if (this.destroyed || entry.compilingCode !== userCode) return;
          entry.diagnostics = [
            {
              line: 1,
              column: 1,
              severity: 'error',
              message: err instanceof Error ? err.message : String(err),
            },
          ];
          entry.sourceCode = userCode;
          entry.compilingCode = null;
        });
    }

    return entry.pipeline ?? this.fallbackCustomPipeline;
  }

  getCustomWgslErrors(): Record<string, CustomWgslDiagnostic[]> {
    const out: Record<string, CustomWgslDiagnostic[]> = {};
    for (const [id, entry] of this.customCache.entries()) {
      if (entry.diagnostics.length > 0) {
        out[id] = entry.diagnostics;
      }
    }
    return out;
  }

  getPoolStats(): { texturesActive: number; vramBytes: number } {
    let bytes =
      this.activeTexSlots * TEX_W * TEX_H * 8 + this.activeFieldSlots * FIELD_W * FIELD_H * 8;
    let count = this.activeTexSlots + this.activeFieldSlots;
    const pCount = this.particleStates.size;
    if (pCount > 0) {
      bytes += pCount * (PARTICLE_COUNT * 32 + 2 * TEX_W * TEX_H * 8);
      count += pCount * 2;
    }
    const fCount = this.fluidStates.size;
    if (fCount > 0) {
      bytes += fCount * 9 * FLUID_W * FLUID_H * 8;
      count += fCount * 9;
    }
    if (this.fresnelReTex) {
      bytes += 2 * FRESNEL_W * FRESNEL_H * 8;
      count += 2;
    }
    return { texturesActive: count, vramBytes: bytes };
  }

  resolveFieldTex(ref: CompiledPassInputRef | null | undefined, fallback: GPUTexture): GPUTexture {
    if (ref?.sourceKind === 'pool') {
      return this.fieldPool[ref.poolSlot] ?? fallback;
    }
    return fallback;
  }

  /**
   * Executes all scheduled composable passes in topological order inside `encoder`.
   */
  executePasses(
    encoder: GPUCommandEncoder,
    schedule: CompiledGraphSchedule,
    core: CorePipelineResources,
    signalValues: Record<string, number>,
    simTime: number,
    dtSec: number,
    timerSession: TimerFrameSession,
  ): void {
    this.ensureTexPool(schedule.poolSlotCount);
    this.ensureFieldPool(schedule.fieldPoolSlotCount);

    // Prune deleted CustomWGSL, ParticleSim, and FluidSim entries
    const activeCustomIds = new Set(
      schedule.passes.filter((p) => p.kind === 'customWgsl').map((p) => p.nodeId),
    );
    for (const id of this.customCache.keys()) {
      if (!activeCustomIds.has(id)) this.customCache.delete(id);
    }
    const activeParticleIds = new Set(
      schedule.passes.filter((p) => p.kind === 'particleSim').map((p) => p.nodeId),
    );
    for (const [id, st] of this.particleStates.entries()) {
      if (!activeParticleIds.has(id)) {
        st.buf.destroy();
        st.trails.forEach((t) => t.destroy());
        this.particleStates.delete(id);
      }
    }
    const activeFluidIds = new Set(
      schedule.passes.filter((p) => p.kind === 'fluidSim').map((p) => p.nodeId),
    );
    for (const [id, st] of this.fluidStates.entries()) {
      if (!activeFluidIds.has(id)) {
        st.vel.forEach((t) => t.destroy());
        st.pres.forEach((t) => t.destroy());
        st.div.destroy();
        st.dye.forEach((t) => t.destroy());
        st.rd.forEach((t) => t.destroy());
        this.fluidStates.delete(id);
      }
    }

    let uniformCursor = 0;
    const nextUniformBuf = (): GPUBuffer => {
      const idx = uniformCursor;
      uniformCursor += 1;
      while (this.passUniformBufs.length <= idx) {
        this.passUniformBufs.push(
          this.device.createBuffer({
            size: 64,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
          }),
        );
      }
      return this.passUniformBufs[idx];
    };

    for (const pass of schedule.passes) {
      const modValue =
        pass.modSourceNodeId !== null ? signalValues[pass.modSourceNodeId] : undefined;

      switch (pass.kind) {
        case 'shaderEffect':
          this.runShaderEffect(encoder, pass, core, modValue, simTime, nextUniformBuf(), timerSession);
          break;
        case 'blendCompositor':
          this.runBlend(encoder, pass, core, modValue, nextUniformBuf(), timerSession);
          break;
        case 'fieldRemap':
          this.runFieldRemap(encoder, pass, core, modValue, nextUniformBuf(), timerSession);
          break;
        case 'customWgsl':
          this.runCustomWgsl(encoder, pass, core, modValue, simTime, nextUniformBuf(), timerSession);
          break;
        case 'particleSim':
          this.runParticleSim(encoder, pass, core, modValue, simTime, dtSec, nextUniformBuf(), timerSession);
          break;
        case 'fluidSim':
          this.runFluidSim(encoder, pass, core, modValue, simTime, dtSec, nextUniformBuf(), timerSession);
          break;
        case 'fresnelOptics':
          this.runFresnelOptics(encoder, pass, core, modValue, nextUniformBuf(), timerSession);
          break;
      }
    }
  }

  private runShaderEffect(
    encoder: GPUCommandEncoder,
    pass: CompiledPass,
    core: CorePipelineResources,
    modValue: number | undefined,
    simTime: number,
    uBuf: GPUBuffer,
    timerSession: TimerFrameSession,
  ): void {
    const inTex = this.resolveTexture(pass.inputs.in, core.frameTex, core);
    const depthTex = this.resolveTexture(pass.inputs.depth, core.depthTex, core, true);
    const flowTex = this.resolveTexture(pass.inputs.flow, core.flowTex, core);
    const maskTex = this.resolveTexture(pass.inputs.mask, core.maskTex, core);
    const outTex = this.texPool[pass.outputPoolSlot];

    const effectKey = String(pass.params.effect ?? 'refract');
    const modeIdx = EFFECT_INDEX[effectKey] ?? 0;
    const strength = numParam(pass.params, 'strength', 0.75, pass.modTarget, modValue, 0, 2);
    const paramA = numParam(pass.params, 'paramA', 0.45, pass.modTarget, modValue, 0, 1);
    const paramB = numParam(pass.params, 'paramB', 0.35, pass.modTarget, modValue, 0, 1);

    const buf = new ArrayBuffer(32);
    const u32 = new Uint32Array(buf);
    const f32 = new Float32Array(buf);
    u32[0] = modeIdx;
    u32[1] = pass.inputs.depth ? 1 : 0;
    u32[2] = pass.inputs.flow ? 1 : 0;
    u32[3] = pass.inputs.mask ? 1 : 0;
    f32[4] = strength;
    f32[5] = paramA;
    f32[6] = paramB;
    f32[7] = simTime;
    this.device.queue.writeBuffer(uBuf, 0, buf);

    const bg = this.device.createBindGroup({
      layout: this.effectPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.sampler },
        { binding: 1, resource: inTex.createView() },
        { binding: 2, resource: depthTex.createView() },
        { binding: 3, resource: flowTex.createView() },
        { binding: 4, resource: maskTex.createView() },
        { binding: 5, resource: { buffer: uBuf, size: 32 } },
        { binding: 6, resource: outTex.createView() },
      ],
    });
    const cp = encoder.beginComputePass({
      timestampWrites: timerSession.allocatePass(pass.nodeId),
    });
    cp.setPipeline(this.effectPipeline);
    cp.setBindGroup(0, bg);
    cp.dispatchWorkgroups(ceilDiv(TEX_W, 8), ceilDiv(TEX_H, 8));
    cp.end();
  }

  private runBlend(
    encoder: GPUCommandEncoder,
    pass: CompiledPass,
    core: CorePipelineResources,
    modValue: number | undefined,
    uBuf: GPUBuffer,
    timerSession: TimerFrameSession,
  ): void {
    const texA = this.resolveTexture(pass.inputs.a, core.frameTex, core);
    const texB = this.resolveTexture(pass.inputs.b, core.frameTex, core);
    const maskTex = this.resolveTexture(pass.inputs.mask, core.maskTex, core);
    const depthTex = this.resolveTexture(pass.inputs.depth, core.depthTex, core, true);
    const outTex = this.texPool[pass.outputPoolSlot];

    const modeIdx = BLEND_INDEX[String(pass.params.blendMode ?? 'screen')] ?? 2;
    const mixVal = numParam(pass.params, 'mix', 0.7, pass.modTarget, modValue, 0, 1);
    const depthSplit = numParam(pass.params, 'depthSplit', 0.5, pass.modTarget, modValue, 0.05, 0.95);

    const buf = new ArrayBuffer(32);
    const u32 = new Uint32Array(buf);
    const f32 = new Float32Array(buf);
    u32[0] = modeIdx;
    u32[1] = pass.inputs.mask ? 1 : 0;
    u32[2] = pass.inputs.depth ? 1 : 0;
    u32[3] = 0;
    f32[4] = mixVal;
    f32[5] = depthSplit;
    f32[6] = 0;
    f32[7] = 0;
    this.device.queue.writeBuffer(uBuf, 0, buf);

    const bg = this.device.createBindGroup({
      layout: this.blendPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.sampler },
        { binding: 1, resource: texA.createView() },
        { binding: 2, resource: texB.createView() },
        { binding: 3, resource: maskTex.createView() },
        { binding: 4, resource: depthTex.createView() },
        { binding: 5, resource: { buffer: uBuf, size: 32 } },
        { binding: 6, resource: outTex.createView() },
      ],
    });
    const cp = encoder.beginComputePass({
      timestampWrites: timerSession.allocatePass(pass.nodeId),
    });
    cp.setPipeline(this.blendPipeline);
    cp.setBindGroup(0, bg);
    cp.dispatchWorkgroups(ceilDiv(TEX_W, 8), ceilDiv(TEX_H, 8));
    cp.end();
  }

  private runFieldRemap(
    encoder: GPUCommandEncoder,
    pass: CompiledPass,
    core: CorePipelineResources,
    modValue: number | undefined,
    uBuf: GPUBuffer,
    timerSession: TimerFrameSession,
  ): void {
    const inField = this.resolveTexture(pass.inputs.in, core.depthTex, core, true);
    const outField = this.fieldPool[pass.outputPoolSlot];

    const lo = numParam(pass.params, 'lo', 0.08, pass.modTarget, modValue, 0, 0.95);
    const hi = Math.max(lo + 0.02, numParam(pass.params, 'hi', 0.92, pass.modTarget, modValue, 0.05, 1));
    const gamma = numParam(pass.params, 'gamma', 1.0, pass.modTarget, modValue, 0.2, 3.0);
    const posterize = numParam(pass.params, 'posterize', 0, pass.modTarget, modValue, 0, 24);
    const invert = pass.params.invert === true ? 1 : 0;

    const buf = new ArrayBuffer(32);
    const f32 = new Float32Array(buf);
    const u32 = new Uint32Array(buf);
    f32[0] = lo;
    f32[1] = hi;
    f32[2] = gamma;
    f32[3] = posterize;
    u32[4] = invert;
    this.device.queue.writeBuffer(uBuf, 0, buf);

    const bg = this.device.createBindGroup({
      layout: this.remapPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.sampler },
        { binding: 1, resource: inField.createView() },
        { binding: 2, resource: { buffer: uBuf, size: 32 } },
        { binding: 3, resource: outField.createView() },
      ],
    });
    const cp = encoder.beginComputePass({
      timestampWrites: timerSession.allocatePass(pass.nodeId),
    });
    cp.setPipeline(this.remapPipeline);
    cp.setBindGroup(0, bg);
    cp.dispatchWorkgroups(ceilDiv(FIELD_W, 8), ceilDiv(FIELD_H, 8));
    cp.end();
  }

  private runCustomWgsl(
    encoder: GPUCommandEncoder,
    pass: CompiledPass,
    core: CorePipelineResources,
    modValue: number | undefined,
    simTime: number,
    uBuf: GPUBuffer,
    timerSession: TimerFrameSession,
  ): void {
    const userCode =
      typeof pass.params.code === 'string' && pass.params.code.trim().length > 0
        ? pass.params.code
        : DEFAULT_CUSTOM_WGSL;
    const pipeline = this.getOrCompileCustomPipeline(pass.nodeId, userCode);

    const tex0 = this.resolveTexture(pass.inputs.tex0, core.frameTex, core);
    const tex1 = this.resolveTexture(pass.inputs.tex1, tex0, core);
    const depth = this.resolveTexture(pass.inputs.depth, core.depthTex, core, true);
    const flow = this.resolveTexture(pass.inputs.flow, core.flowTex, core);
    const mask = this.resolveTexture(pass.inputs.mask, core.maskTex, core);
    const outTex = this.texPool[pass.outputPoolSlot];

    const u0 = numParam(pass.params, 'u0', 0.65, pass.modTarget, modValue, -4, 4);
    const u1 = numParam(pass.params, 'u1', 0.45, pass.modTarget, modValue, -4, 4);
    const u2 = numParam(pass.params, 'u2', 0.35, pass.modTarget, modValue, -4, 4);
    const u3 = numParam(pass.params, 'u3', 0.4, pass.modTarget, modValue, -4, 4);

    const safeMod = modValue !== undefined && Number.isFinite(modValue) ? modValue : 0;
    const data = new Float32Array([TEX_W, TEX_H, simTime, safeMod, u0, u1, u2, u3]);
    this.device.queue.writeBuffer(uBuf, 0, data);

    const bg = this.device.createBindGroup({
      layout: this.customBindGroupLayout,
      entries: [
        { binding: 0, resource: this.sampler },
        { binding: 1, resource: tex0.createView() },
        { binding: 2, resource: tex1.createView() },
        { binding: 3, resource: depth.createView() },
        { binding: 4, resource: flow.createView() },
        { binding: 5, resource: mask.createView() },
        { binding: 6, resource: { buffer: uBuf, size: 32 } },
        { binding: 7, resource: outTex.createView() },
      ],
    });
    const cp = encoder.beginComputePass({
      timestampWrites: timerSession.allocatePass(pass.nodeId),
    });
    cp.setPipeline(pipeline);
    cp.setBindGroup(0, bg);
    cp.dispatchWorkgroups(ceilDiv(TEX_W, 8), ceilDiv(TEX_H, 8));
    cp.end();
  }

  private runParticleSim(
    encoder: GPUCommandEncoder,
    pass: CompiledPass,
    core: CorePipelineResources,
    modValue: number | undefined,
    simTime: number,
    dtSec: number,
    uBuf: GPUBuffer,
    timerSession: TimerFrameSession,
  ): void {
    const st = this.getOrCreateParticleState(pass.nodeId);
    const trails = st.trails;
    const prevTrail = trails[st.trailIdx];
    const nextIdx = 1 - st.trailIdx;
    const nextTrail = trails[nextIdx];
    st.trailIdx = nextIdx;

    const frameTex = this.resolveTexture(pass.inputs.frame, core.frameTex, core);
    const flowTex = this.resolveTexture(pass.inputs.flow, core.flowTex, core);
    const depthTex = this.resolveTexture(pass.inputs.depth, core.depthTex, core, true);
    const maskTex = this.resolveTexture(pass.inputs.mask, core.maskTex, core);
    const outTex = this.texPool[pass.outputPoolSlot];

    const turbulence = numParam(pass.params, 'turbulence', 0.55, pass.modTarget, modValue, 0, 3);
    const flowForce = numParam(pass.params, 'flowForce', 1.15, pass.modTarget, modValue, 0, 3);
    const decay = numParam(pass.params, 'decay', 0.91, pass.modTarget, modValue, 0.5, 0.99);
    const pointSize = numParam(pass.params, 'pointSize', 1.5, pass.modTarget, modValue, 0.5, 4);

    const buf = new ArrayBuffer(48);
    const f32 = new Float32Array(buf);
    const u32 = new Uint32Array(buf);
    f32[0] = dtSec;
    f32[1] = simTime;
    f32[2] = turbulence;
    f32[3] = flowForce;
    f32[4] = decay;
    f32[5] = pointSize;
    u32[6] = pass.inputs.flow ? 1 : 0;
    u32[7] = pass.inputs.depth ? 1 : 0;
    u32[8] = pass.inputs.mask ? 1 : 0;
    u32[9] = pass.inputs.pose && core.hasPose ? 1 : 0;
    f32[10] = TEX_W;
    f32[11] = TEX_H;
    this.device.queue.writeBuffer(uBuf, 0, buf);

    const span = timerSession.allocateSpan(pass.nodeId);

    // 1. Decay previous trail texture -> nextTrail
    const fadeBg = this.device.createBindGroup({
      layout: this.particleFadePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.sampler },
        { binding: 1, resource: prevTrail.createView() },
        { binding: 2, resource: frameTex.createView() },
        { binding: 3, resource: { buffer: uBuf, size: 48 } },
        { binding: 4, resource: nextTrail.createView() },
      ],
    });
    const fadePass = encoder.beginComputePass({ timestampWrites: span.beginWrites });
    fadePass.setPipeline(this.particleFadePipeline);
    fadePass.setBindGroup(0, fadeBg);
    fadePass.dispatchWorkgroups(ceilDiv(TEX_W, 8), ceilDiv(TEX_H, 8));
    fadePass.end();

    // 2. Step 65,536 particles in compute shader
    const stepBg = this.device.createBindGroup({
      layout: this.particleStepPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.sampler },
        { binding: 1, resource: frameTex.createView() },
        { binding: 2, resource: flowTex.createView() },
        { binding: 3, resource: depthTex.createView() },
        { binding: 4, resource: maskTex.createView() },
        { binding: 5, resource: { buffer: core.posePointsBuf } },
        { binding: 6, resource: { buffer: st.buf } },
        { binding: 7, resource: { buffer: uBuf, size: 48 } },
      ],
    });
    const stepPass = encoder.beginComputePass();
    stepPass.setPipeline(this.particleStepPipeline);
    stepPass.setBindGroup(0, stepBg);
    stepPass.dispatchWorkgroups(ceilDiv(PARTICLE_COUNT, 256));
    stepPass.end();

    // 3. Additive instanced render into nextTrail
    const renderBg = this.device.createBindGroup({
      layout: this.particleRenderPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.sampler },
        { binding: 1, resource: frameTex.createView() },
        { binding: 2, resource: { buffer: st.buf } },
        { binding: 3, resource: { buffer: uBuf, size: 48 } },
      ],
    });
    const rp = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: nextTrail.createView(),
          loadOp: 'load',
          storeOp: 'store',
        },
      ],
      timestampWrites: span.endRenderWrites,
    });
    rp.setPipeline(this.particleRenderPipeline);
    rp.setBindGroup(0, renderBg);
    rp.draw(6, PARTICLE_COUNT);
    rp.end();

    // Copy trail state into the DAG's assigned transient output slot
    encoder.copyTextureToTexture(
      { texture: nextTrail },
      { texture: outTex },
      { width: TEX_W, height: TEX_H },
    );
  }

  private runFluidSim(
    encoder: GPUCommandEncoder,
    pass: CompiledPass,
    core: CorePipelineResources,
    modValue: number | undefined,
    simTime: number,
    dtSec: number,
    uBuf: GPUBuffer,
    timerSession: TimerFrameSession,
  ): void {
    const st = this.getOrCreateFluidState(pass.nodeId);
    const frameTex = this.resolveTexture(pass.inputs.frame, core.frameTex, core);
    const flowTex = this.resolveTexture(pass.inputs.flow, core.flowTex, core);
    const maskTex = this.resolveTexture(pass.inputs.mask, core.maskTex, core);
    const outTex = this.texPool[pass.outputPoolSlot];

    const isRd = pass.params.simMode === 'reactionDiffusion';
    const viscosity = numParam(pass.params, 'viscosity', 0.985, pass.modTarget, modValue, 0.85, 0.999);
    const forceGain = numParam(pass.params, 'forceGain', 1.4, pass.modTarget, modValue, 0.1, 3.0);
    const dyeFade = numParam(pass.params, 'dyeFade', 0.96, pass.modTarget, modValue, 0.85, 0.999);

    const buf = new ArrayBuffer(32);
    const f32 = new Float32Array(buf);
    const u32 = new Uint32Array(buf);
    f32[0] = Math.min(0.033, Math.max(0.004, dtSec));
    f32[1] = viscosity;
    f32[2] = forceGain;
    f32[3] = dyeFade;
    u32[4] = pass.inputs.flow ? 1 : 0;
    u32[5] = pass.inputs.mask ? 1 : 0;
    u32[6] = isRd ? 1 : 0;
    f32[7] = simTime;
    this.device.queue.writeBuffer(uBuf, 0, buf);

    const dispatchFluid = (
      pipeline: GPUComputePipeline,
      texA: GPUTexture,
      texB: GPUTexture,
      texC: GPUTexture,
      out: GPUTexture,
      w: number,
      h: number,
      tsWrites?: GPUComputePassTimestampWrites,
    ) => {
      const bg = this.device.createBindGroup({
        layout: this.fluidBindGroupLayout,
        entries: [
          { binding: 0, resource: this.sampler },
          { binding: 1, resource: texA.createView() },
          { binding: 2, resource: texB.createView() },
          { binding: 3, resource: texC.createView() },
          { binding: 4, resource: { buffer: uBuf, size: 32 } },
          { binding: 5, resource: out.createView() },
        ],
      });
      const cp = encoder.beginComputePass({ timestampWrites: tsWrites });
      cp.setPipeline(pipeline);
      cp.setBindGroup(0, bg);
      cp.dispatchWorkgroups(ceilDiv(w, 8), ceilDiv(h, 8));
      cp.end();
    };

    const span = timerSession.allocateSpan(pass.nodeId);

    if (isRd) {
      // 4 Gray-Scott substeps per frame for rapid organic evolution
      const rd = st.rd;
      for (let s = 0; s < 4; s++) {
        const src = rd[st.rdIdx];
        const dstIdx = 1 - st.rdIdx;
        const dst = rd[dstIdx];
        st.rdIdx = dstIdx;
        dispatchFluid(
          this.fluidRdStepPipeline,
          src,
          frameTex,
          flowTex,
          dst,
          FLUID_W,
          FLUID_H,
          s === 0 ? span.beginWrites : undefined,
        );
      }
      dispatchFluid(
        this.fluidRdRenderPipeline,
        rd[st.rdIdx],
        frameTex,
        flowTex,
        outTex,
        TEX_W,
        TEX_H,
        span.endWrites,
      );
      return;
    }

    // Navier-Stokes Chorin Projection
    const { vel, pres, div, dye } = st;

    // 1. Velocity advection + OpticalFlow force injection
    const velNext = 1 - st.velIdx;
    dispatchFluid(
      this.fluidAdvectVelPipeline,
      vel[st.velIdx],
      flowTex,
      maskTex,
      vel[velNext],
      FLUID_W,
      FLUID_H,
      span.beginWrites,
    );
    st.velIdx = velNext;

    // 2. Divergence
    dispatchFluid(this.fluidDivPipeline, vel[st.velIdx], flowTex, maskTex, div, FLUID_W, FLUID_H);

    // 3. 8 Jacobi pressure iterations
    for (let it = 0; it < 8; it++) {
      const pNext = 1 - st.presIdx;
      dispatchFluid(
        this.fluidJacobiPipeline,
        pres[st.presIdx],
        div,
        maskTex,
        pres[pNext],
        FLUID_W,
        FLUID_H,
      );
      st.presIdx = pNext;
    }

    // 4. Pressure gradient projection -> divergence-free velocity
    const velProj = 1 - st.velIdx;
    dispatchFluid(
      this.fluidProjectPipeline,
      vel[st.velIdx],
      pres[st.presIdx],
      maskTex,
      vel[velProj],
      FLUID_W,
      FLUID_H,
    );
    st.velIdx = velProj;

    // 5. Advect RGB dye at fluid resolution, then clean linear upsample into full 960x540 outTex
    const dyeNext = 1 - st.dyeIdx;
    dispatchFluid(
      this.fluidAdvectDyePipeline,
      dye[st.dyeIdx],
      vel[st.velIdx],
      frameTex,
      dye[dyeNext],
      FLUID_W,
      FLUID_H,
    );
    st.dyeIdx = dyeNext;

    dispatchFluid(
      this.fluidUpsampleDyePipeline,
      dye[st.dyeIdx],
      vel[st.velIdx],
      frameTex,
      outTex,
      TEX_W,
      TEX_H,
      span.endWrites,
    );
  }

  private runFresnelOptics(
    encoder: GPUCommandEncoder,
    pass: CompiledPass,
    core: CorePipelineResources,
    modValue: number | undefined,
    uBuf: GPUBuffer,
    timerSession: TimerFrameSession,
  ): void {
    this.ensureFresnelResources();
    const frameTex = this.resolveTexture(pass.inputs.frame, core.frameTex, core);
    const depthTex = this.resolveTexture(pass.inputs.depth, core.depthTex, core, true);
    const outTex = this.texPool[pass.outputPoolSlot];

    const propagation = numParam(pass.params, 'propagation', 0.55, pass.modTarget, modValue, 0.05, 2.0);
    const phaseDepth = numParam(pass.params, 'phaseDepth', 1.1, pass.modTarget, modValue, 0.1, 3.0);
    const dispersion = numParam(pass.params, 'dispersion', 0.45, pass.modTarget, modValue, 0, 2.0);

    const buf = new ArrayBuffer(16);
    const f32 = new Float32Array(buf);
    const u32 = new Uint32Array(buf);
    f32[0] = propagation;
    f32[1] = phaseDepth;
    f32[2] = dispersion;
    u32[3] = pass.inputs.depth ? 1 : 0;
    this.device.queue.writeBuffer(uBuf, 0, buf);

    const span = timerSession.allocateSpan(pass.nodeId);

    // Pass 1: Horizontal Fresnel complex chirp propagation -> (re, im)
    const hBg = this.device.createBindGroup({
      layout: this.fresnelHPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.sampler },
        { binding: 1, resource: frameTex.createView() },
        { binding: 2, resource: depthTex.createView() },
        { binding: 3, resource: { buffer: uBuf, size: 16 } },
        { binding: 4, resource: this.fresnelReTex!.createView() },
        { binding: 5, resource: this.fresnelImTex!.createView() },
      ],
    });
    const hPass = encoder.beginComputePass({ timestampWrites: span.beginWrites });
    hPass.setPipeline(this.fresnelHPipeline);
    hPass.setBindGroup(0, hBg);
    hPass.dispatchWorkgroups(ceilDiv(FRESNEL_W, 8), ceilDiv(FRESNEL_H, 8));
    hPass.end();

    // Pass 2: Vertical Fresnel propagation & |U_z|^2 irradiance reconstruction -> outTex
    const vBg = this.device.createBindGroup({
      layout: this.fresnelVPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.sampler },
        { binding: 1, resource: this.fresnelReTex!.createView() },
        { binding: 2, resource: this.fresnelImTex!.createView() },
        { binding: 3, resource: frameTex.createView() },
        { binding: 4, resource: { buffer: uBuf, size: 16 } },
        { binding: 5, resource: outTex.createView() },
      ],
    });
    const vPass = encoder.beginComputePass({ timestampWrites: span.endWrites });
    vPass.setPipeline(this.fresnelVPipeline);
    vPass.setBindGroup(0, vBg);
    vPass.dispatchWorkgroups(ceilDiv(TEX_W, 8), ceilDiv(TEX_H, 8));
    vPass.end();
  }

  /**
   * Un-tonemapped passthrough blit using its own dedicated uniform buffer (safe alongside encodePresent).
   */
  encodeRawBlit(
    encoder: GPUCommandEncoder,
    targetView: GPUTextureView,
    sourceTex: GPUTexture,
  ): void {
    const buf = new ArrayBuffer(48);
    const u32 = new Uint32Array(buf);
    const f32 = new Float32Array(buf);
    u32[0] = 2; // mode 2 = raw un-tonemapped passthrough
    u32[1] = 1;
    f32[2] = 1.0;
    this.device.queue.writeBuffer(this.roiPresentUniformBuf, 0, buf);

    const view = sourceTex.createView();
    const bg = this.device.createBindGroup({
      layout: this.presentPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.sampler },
        { binding: 1, resource: view },
        { binding: 2, resource: view },
        { binding: 3, resource: view },
        { binding: 4, resource: view },
        { binding: 5, resource: view },
        { binding: 6, resource: view },
        { binding: 7, resource: { buffer: this.roiPresentUniformBuf, size: 48 } },
      ],
    });
    const rp = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: targetView,
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    });
    rp.setPipeline(this.presentPipeline);
    rp.setBindGroup(0, bg);
    rp.draw(3);
    rp.end();
  }

  /**
   * Presents either the final composable texture (mode=0) or the live 6-tile Contact Sheet (mode=1).
   */
  encodePresent(
    encoder: GPUCommandEncoder,
    targetView: GPUTextureView,
    schedule: CompiledGraphSchedule,
    core: CorePipelineResources,
    contactSheet: boolean,
    exposure: number,
    finalPassWrites?: GPURenderPassTimestampWrites,
  ): void {
    const tiles: GPUTexture[] = [];
    const kinds: number[] = [0, 0, 0, 0, 0, 0];

    if (contactSheet) {
      for (let i = 0; i < Math.min(6, schedule.contactSheetTiles.length); i++) {
        const spec = schedule.contactSheetTiles[i];
        switch (spec.sourceKind) {
          case 'frame':
            tiles.push(core.frameTex);
            kinds[i] = 0;
            break;
          case 'flow':
            tiles.push(core.flowTex);
            kinds[i] = 1;
            break;
          case 'depth':
            tiles.push(core.depthTex);
            kinds[i] = 2;
            break;
          case 'mask':
            tiles.push(core.maskTex);
            kinds[i] = 3;
            break;
          case 'roi':
            tiles.push(core.roiTex);
            kinds[i] = 0;
            break;
          case 'pool':
            tiles.push(this.texPool[spec.poolSlot] ?? core.frameTex);
            kinds[i] = 0;
            break;
        }
      }
    } else {
      const finalTex = this.resolveTexture(
        schedule.finalOutputRef ?? undefined,
        core.frameTex,
        core,
      );
      tiles.push(finalTex);
      kinds[0] = 0;
    }

    const tileCount = Math.max(1, tiles.length);
    while (tiles.length < 6) {
      tiles.push(core.frameTex);
    }

    const buf = new ArrayBuffer(48);
    const u32 = new Uint32Array(buf);
    const f32 = new Float32Array(buf);
    u32[0] = contactSheet ? 1 : 0;
    u32[1] = tileCount;
    f32[2] = Math.max(0.5, Math.min(2.2, exposure));
    u32[3] = 0;
    u32[4] = kinds[0];
    u32[5] = kinds[1];
    u32[6] = kinds[2];
    u32[7] = kinds[3];
    u32[8] = kinds[4];
    u32[9] = kinds[5];
    u32[10] = 0;
    u32[11] = 0;
    this.device.queue.writeBuffer(this.presentUniformBuf, 0, buf);

    const bg = this.device.createBindGroup({
      layout: this.presentPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.sampler },
        { binding: 1, resource: tiles[0].createView() },
        { binding: 2, resource: tiles[1].createView() },
        { binding: 3, resource: tiles[2].createView() },
        { binding: 4, resource: tiles[3].createView() },
        { binding: 5, resource: tiles[4].createView() },
        { binding: 6, resource: tiles[5].createView() },
        { binding: 7, resource: { buffer: this.presentUniformBuf, size: 48 } },
      ],
    });

    const rp = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: targetView,
          clearValue: { r: 0.05, g: 0.05, b: 0.05, a: 1.0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
      timestampWrites: finalPassWrites,
    });
    rp.setPipeline(this.presentPipeline);
    rp.setBindGroup(0, bg);
    rp.draw(3);
    rp.end();
  }

  destroy(): void {
    this.destroyed = true;
    for (const t of this.texPool) t.destroy();
    for (const t of this.fieldPool) t.destroy();
    for (const b of this.passUniformBufs) b.destroy();
    this.presentUniformBuf.destroy();
    this.roiPresentUniformBuf.destroy();
    for (const st of this.particleStates.values()) {
      st.buf.destroy();
      st.trails.forEach((t) => t.destroy());
    }
    this.particleStates.clear();
    for (const st of this.fluidStates.values()) {
      st.vel.forEach((t) => t.destroy());
      st.pres.forEach((t) => t.destroy());
      st.div.destroy();
      st.dye.forEach((t) => t.destroy());
      st.rd.forEach((t) => t.destroy());
    }
    this.fluidStates.clear();
    this.fresnelReTex?.destroy();
    this.fresnelImTex?.destroy();
    this.customCache.clear();
  }
}
