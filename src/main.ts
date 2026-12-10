import './ui/studio.css';
import './story/story.css';
import { initWebGPU, type GpuContext } from './gpu/device';
import { KinoformPipeline } from './gpu/pipeline';
import { BenchmarkRecorder, downloadBenchmarkJson, type BenchmarkReport } from './gpu/benchmark';
import { DepthEngine, type DepthModelSize } from './ml/depthEngine';
import { DepthWorkerClient } from './ml/depthWorkerClient';
import { MaskWorkerClient } from './ml/maskWorkerClient';
import { PoseWorkerClient } from './ml/poseWorkerClient';
import { DetectWorkerClient, YOLOV8N_URL } from './ml/detectWorkerClient';
import { VideoSourceManager } from './media/videoSource';
import {
  NODE_CATALOG,
  addNode,
  connectPorts,
  decodeGraphFromHash,
  deserializeGraph,
  disconnectEdge,
  encodeGraphToHash,
  moveNode,
  removeNode,
  serializeGraph,
  toggleNodeBypass,
  updateNodeParams,
  type NodeKind,
  type PatchGraph,
} from './graph/schema';
import { PATCH_PRESETS, getPresetById } from './graph/presets';
import { compilePatchGraph, type CompiledPatchPlan } from './graph/compiler';
import { Lab0PipelineView } from './lab0/pipelineView';
import { StoryView, type LiveChapterId, type StoryLiveState } from './story/storyView';
import { KINOFORM_LABS, buildWireXRay, type LabStep, type WireXRayInfo } from './labs/curriculum';
import { PatchCanvas, type NodeRuntimeBadge } from './ui/patchCanvas';
import { NodeInspector, type InspectorModelState } from './ui/inspector';
import type {
  GraphExecutionFlags,
  IoMode,
  PipelineConfig,
  SourceKind,
  TelemetrySnapshot,
  ViewMode,
  WorkspaceMode,
} from './types';

const DEFAULT_DEPTH_URL =
  'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_fp16.onnx';
const MODNET_URL = 'https://huggingface.co/Xenova/modnet/resolve/main/onnx/model.onnx';
const MOVENET_URL = 'https://huggingface.co/onnx-community/movenet-lightning-web/resolve/main/onnx/model.onnx';

function must<T extends HTMLElement>(selector: string): T {
  const el = document.querySelector<T>(selector);
  if (!el) throw new Error(`Missing DOM element: ${selector}`);
  return el;
}

class Sparkline {
  private readonly ctx: CanvasRenderingContext2D;
  private readonly w: number;
  private readonly h: number;
  private readonly samples: Array<{ ms: number; slow: boolean }> = [];

  constructor(canvas: HTMLCanvasElement) {
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Missing 2D context for sparkline.');
    this.ctx = ctx;
    this.w = canvas.width;
    this.h = canvas.height;
  }

  push(ms: number, slow: boolean): void {
    this.samples.push({ ms, slow });
    if (this.samples.length > this.w / 2) {
      this.samples.shift();
    }
    this.draw();
  }

  private draw(): void {
    const { ctx, w, h } = this;
    ctx.clearRect(0, 0, w, h);

    const y60 = h - (16.67 / 40) * h;
    ctx.strokeStyle = 'rgba(36, 104, 80, 0.38)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, y60);
    ctx.lineTo(w, y60);
    ctx.stroke();

    const barW = 2;
    const startX = w - this.samples.length * barW;
    for (let i = 0; i < this.samples.length; i++) {
      const s = this.samples[i];
      const barH = Math.min(h, (s.ms / 40) * h);
      ctx.fillStyle = s.ms > 24 ? '#b6382b' : s.slow ? '#96601a' : '#1f5673';
      ctx.fillRect(startX + i * barW, h - barH, barW - 0.5, barH);
    }
  }
}

async function boot(): Promise<void> {
  const appEl = must<HTMLElement>('#app');
  const stage = must<HTMLCanvasElement>('#stage');
  const storyLayer = must<HTMLElement>('#story-layer');
  const lab0Layer = must<HTMLElement>('#lab0-layer');
  const patchLayer = must<HTMLElement>('#patch-layer');
  const sidebar = must<HTMLElement>('#studio-sidebar');
  const inspectorRoot = must<HTMLElement>('#inspector-root');
  const kinoformMark = must<HTMLElement>('#kinoform-mark');
  const toastEl = must<HTMLElement>('#toast');
  const errorBanner = must<HTMLElement>('#error-banner');
  const errorBannerText = must<HTMLElement>('#error-banner-text');
  const errorBannerDismiss = must<HTMLButtonElement>('#error-banner-dismiss');

  const labPillsNav = must<HTMLElement>('#lab-pills');
  const missionBar = must<HTMLElement>('#lab-mission-bar');
  const missionCode = must<HTMLElement>('#lab-mission-code');
  const missionTitle = must<HTMLElement>('#lab-mission-title');
  const missionText = must<HTMLElement>('#lab-mission-text');
  const btnNextLab = must<HTMLButtonElement>('#btn-next-lab');
  const btnDismissLab = must<HTMLButtonElement>('#btn-dismiss-lab');
  const peekPill = must<HTMLElement>('#peek-pill');

  const selectPreset = must<HTMLSelectElement>('#select-preset');
  const btnQuickWebcam = must<HTMLButtonElement>('#btn-quick-webcam');
  const btnShareUrl = must<HTMLButtonElement>('#btn-share-url');
  const btnExportJson = must<HTMLButtonElement>('#btn-export-json');
  const btnImportJson = must<HTMLButtonElement>('#btn-import-json');
  const btnToggleSidebar = must<HTMLButtonElement>('#btn-toggle-sidebar');

  const inputPatchJson = must<HTMLInputElement>('#input-patch-json');
  const inputVideo = must<HTMLInputElement>('#input-video');
  const inputOnnx = must<HTMLInputElement>('#input-onnx');

  const mFps = must<HTMLElement>('#m-fps');
  const mFast = must<HTMLElement>('#m-fast');
  const mSlow = must<HTMLElement>('#m-slow');
  const mExtra = must<HTMLElement>('#m-extra');
  const mReadbacks = must<HTMLElement>('#m-readbacks');
  const mDrops = must<HTMLElement>('#m-drops');
  const sparkline = new Sparkline(must<HTMLCanvasElement>('#sparkline'));
  const btnBench = must<HTMLButtonElement>('#btn-bench');
  const btnExportBench = must<HTMLButtonElement>('#btn-export-bench');
  const benchSummary = must<HTMLElement>('#bench-summary');

  let toastTimer = 0;
  const showToast = (msg: string): void => {
    toastEl.textContent = msg;
    toastEl.hidden = false;
    toastEl.classList.add('show');
    window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => {
      toastEl.classList.remove('show');
      toastEl.hidden = true;
    }, 2400);
  };

  const showError = (msg: string): void => {
    errorBannerText.textContent = msg;
    errorBanner.hidden = false;
  };
  errorBannerDismiss.addEventListener('click', () => {
    errorBanner.hidden = true;
  });

  let gpu: GpuContext | null = null;
  let deviceLost = false;
  try {
    gpu = await initWebGPU(stage);
  } catch (err) {
    const baseMsg = err instanceof Error ? err.message : String(err);
    showError(`${baseMsg} Story Part I sims & the 12-stage Reference remain interactive.`);
  }

  let firstGpuErrorShown = false;
  if (gpu) {
    gpu.device.addEventListener('uncapturederror', (ev) => {
      const msg = ev.error.message;
      console.error('[Kinoform] WebGPU uncaptured error:', msg);
      if (!firstGpuErrorShown) {
        firstGpuErrorShown = true;
        showError(`WebGPU error: ${msg}`);
      }
    });
  }

  const depthEngine = gpu ? new DepthEngine() : null;
  const workerClient = gpu ? new DepthWorkerClient() : null;
  const maskClient = gpu ? new MaskWorkerClient() : null;
  const poseClient = gpu ? new PoseWorkerClient() : null;
  const detectClient = gpu ? new DetectWorkerClient() : null;
  const source = new VideoSourceManager();
  const pipeline =
    gpu && depthEngine && workerClient && maskClient && poseClient && detectClient
      ? new KinoformPipeline(
          gpu,
          depthEngine,
          workerClient,
          maskClient,
          poseClient,
          detectClient,
          source,
        )
      : null;
  const benchmark = new BenchmarkRecorder();
  let lastReport: BenchmarkReport | null = null;
  let rafId = 0;

  const stopLoop = (): void => {
    if (rafId !== 0) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
  };

  if (gpu) {
    void gpu.device.lost.then((info) => {
      deviceLost = true;
      stopLoop();
      if (info.reason === 'destroyed') return;
      showError(
        `WebGPU device lost (${info.reason || 'unknown'}). Reload the page to restore live GPU rendering.`,
      );
    });
  }

  for (const preset of PATCH_PRESETS) {
    const opt = document.createElement('option');
    opt.value = preset.id;
    opt.textContent = `Preset: ${preset.label}`;
    selectPreset.appendChild(opt);
  }

  for (const lab of KINOFORM_LABS) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'lab-pill';
    btn.dataset.labId = lab.id;
    btn.textContent = lab.number;
    btn.title = `Lab ${lab.number}: ${lab.title}`;
    labPillsNav.appendChild(btn);
  }

  const rawHash = window.location.hash.trim();
  const hashGraph = decodeGraphFromHash(rawHash);
  const presetMatch = rawHash.match(/^#preset=([a-z0-9-]+)$/i);
  const hashPreset = presetMatch ? getPresetById(presetMatch[1]) : undefined;
  let graph: PatchGraph = hashGraph ?? hashPreset?.create() ?? PATCH_PRESETS[0].create();
  let workspace: WorkspaceMode = hashGraph || hashPreset
    ? 'patcher'
    : rawHash === '#reference' || rawHash === '#pipeline'
      ? 'pipeline'
      : rawHash === '#workbench' || rawHash === '#patcher'
        ? 'patcher'
        : rawHash === '#stage'
          ? 'stage'
          : 'story';
  let activeLab: LabStep | null = hashGraph || hashPreset ? null : KINOFORM_LABS[1];
  let missionDismissed = Boolean(hashPreset);
  const deepLinkChapterId =
    workspace === 'story' && /^#story-[a-z0-9-]+$/i.test(rawHash) ? rawHash.slice(1) : null;

  if (hashGraph) {
    showToast(`Loaded shared patch "${hashGraph.name}"`);
  } else if (hashPreset) {
    selectPreset.value = hashPreset.id;
    showToast(`Loaded preset "${hashPreset.label}"`);
  }

  // Immutable 40-step Undo/Redo history stack for Workbench edits
  const MAX_HISTORY = 40;
  const undoStack: PatchGraph[] = [];
  const redoStack: PatchGraph[] = [];
  const pushUndo = (prevGraph: PatchGraph): void => {
    undoStack.push(prevGraph);
    if (undoStack.length > MAX_HISTORY) undoStack.shift();
    redoStack.length = 0;
  };

  let selectedNodeId: string | null = graph.nodes.find((n) => n.kind === 'outputStage')?.id ?? null;
  let selectedEdgeId: string | null = null;
  let peekNodeId: string | null = null;
  let plan: CompiledPatchPlan = compilePatchGraph(graph, null);
  let latestSnap: TelemetrySnapshot | null = null;

  // Story chapter state & dedicated per-slot WebGPU canvas contexts (zero DOM reparenting!)
  let activeStoryChapter: LiveChapterId = 'ch2';
  const storyTargets = new Map<LiveChapterId, { canvas: HTMLCanvasElement; ctx: GPUCanvasContext }>();
  const storyWarmedUp = new Set<LiveChapterId>();
  let storyDepthSize: DepthModelSize = 252;
  let storyDepthIoMode: IoMode = 'worker-isolated';
  let storyWarpEnabled = true;
  let storyCh4View: 'refract' | 'contours' | 'trails' = 'refract';
  let storyIntensity = 0.70;
  let storyClassFilter = -1;

  const resizeStageCanvas = (): void => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    stage.width = Math.max(1, Math.floor(window.innerWidth * dpr));
    stage.height = Math.max(1, Math.floor(window.innerHeight * dpr));
    for (const [ch, { canvas }] of storyTargets.entries()) {
      const parent = canvas.parentElement;
      if (!parent) continue;
      const rect = parent.getBoundingClientRect();
      if (rect.width > 16 && rect.height > 16) {
        const w = Math.max(1, Math.floor(rect.width * dpr));
        const h = Math.max(1, Math.floor(rect.height * dpr));
        if (canvas.width !== w || canvas.height !== h) {
          canvas.width = w;
          canvas.height = h;
          storyWarmedUp.delete(ch);
        }
      }
    }
  };
  resizeStageCanvas();
  window.addEventListener('resize', resizeStageCanvas);

  // Rolling 90-frame dt buffer for honest live p99 readout in Story Chapter 2
  const dtRing: number[] = [];
  const computeLiveP99 = (): number => {
    if (dtRing.length === 0) return 16.67;
    const sorted = [...dtRing].sort((a, b) => a - b);
    const idx = Math.min(sorted.length - 1, Math.floor(sorted.length * 0.99));
    return sorted[idx];
  };

  const modelState: InspectorModelState = {
    sourceKind: 'synth',
    paused: false,
    webcodecsStep: source.getWebCodecsInfo(),
    depthStatus: 'Idle — synthetic depth + 3-level WGSL flow active',
    depthReady: false,
    depthLoading: false,
    maskStatus: 'Idle — portrait matte (MODNet 256px)',
    maskReady: false,
    maskLoading: false,
    poseStatus: 'Idle — 17 COCO keypoints (MoveNet 192px)',
    poseReady: false,
    poseLoading: false,
    detectStatus: 'Idle — YOLOv8n / YOLO11n object detector (640px)',
    detectReady: false,
    detectLoading: false,
    detectedBoxes: [],
    audioActive: false,
    recorderStatus: {
      state: typeof VideoEncoder === 'undefined' ? 'unsupported' : 'idle',
      framesEncoded: 0,
      durationSec: 0,
      estimatedBytes: 0,
      codec: 'avc1.640028',
    },
    signalValues: {},
    customWgslErrors: {},
    nodeGpuMs: {},
    poolTexturesActive: 0,
    poolVramBytes: 0,
  };

  const getPeekView = (): ViewMode | null => {
    if (!peekNodeId) return null;
    const node = graph.nodes.find((n) => n.id === peekNodeId);
    if (!node) return null;
    return NODE_CATALOG[node.kind].peekView ?? null;
  };

  const updateLiveMark = (): void => {
    const anyLive = Boolean(
      workerClient?.isReady ||
        depthEngine?.isReady ||
        maskClient?.isReady ||
        poseClient?.isReady ||
        detectClient?.isReady,
    );
    kinoformMark.classList.toggle('live', anyLive);
  };

  let activeDepthBytes: Uint8Array | null = null;
  let lastForcedNotified: DepthModelSize | null = null;

  const getCachedDepthBytes = (): Uint8Array | null =>
    activeDepthBytes ??
    workerClient?.getCachedModelBytes() ??
    depthEngine?.getCachedModelBytes() ??
    null;

  const getActiveDepthIoMode = (): IoMode =>
    workspace === 'story' ? storyDepthIoMode : plan.config.ioMode;

  const syncModelReadiness = (): void => {
    const mode = getActiveDepthIoMode();
    modelState.depthReady =
      mode === 'worker-isolated'
        ? Boolean(workerClient?.isReady)
        : Boolean(depthEngine?.isReady);
    modelState.maskReady = Boolean(maskClient?.isReady);
    modelState.poseReady = Boolean(poseClient?.isReady);
    modelState.detectReady = Boolean(detectClient?.isReady);
  };

  const buildSelectedWireXRay = (): WireXRayInfo | null => {
    if (!selectedEdgeId) return null;
    const edge = graph.edges.find((e) => e.id === selectedEdgeId);
    if (!edge) return null;
    const fromNode = graph.nodes.find((n) => n.id === edge.fromNode);
    const toNode = graph.nodes.find((n) => n.id === edge.toNode);
    if (!fromNode || !toNode) return null;
    const outPort = NODE_CATALOG[fromNode.kind].outputs.find((p) => p.id === edge.fromPort);
    return buildWireXRay({
      edgeId: edge.id,
      fromKind: fromNode.kind,
      fromPort: edge.fromPort,
      toKind: toNode.kind,
      toPort: edge.toPort,
      portType: outPort?.type ?? 'Texture2D',
      isReadback: plan.readbackEdgeIds.has(edge.id),
      displayFps: latestSnap?.fps ?? 60,
      slowDepthMs: latestSnap?.slowLaneMs ?? null,
      maskMs: latestSnap?.maskMs ?? null,
      poseMs: latestSnap?.poseMs ?? null,
      detectMs: latestSnap?.detectMs ?? null,
      modelSize: plan.config.modelSize,
      maskSize: plan.config.maskSize,
      ioMode: plan.config.ioMode,
    });
  };

  const buildStoryLiveState = (): StoryLiveState => {
    syncModelReadiness();
    return {
      sourceKind: modelState.sourceKind,
      paused: modelState.paused,
      fps: latestSnap?.fps ?? 60,
      p99ApproxMs: computeLiveP99(),
      fastGpuMs: latestSnap?.fastLaneGpuMs ?? null,
      depthReady: modelState.depthReady,
      depthLoading: modelState.depthLoading,
      depthStatus: modelState.depthStatus,
      depthMs: latestSnap?.slowLaneMs ?? null,
      depthSize: storyDepthSize,
      depthIoMode: storyDepthIoMode,
      warpEnabled: storyWarpEnabled,
      maskReady: modelState.maskReady,
      maskLoading: modelState.maskLoading,
      maskStatus: modelState.maskStatus,
      detectReady: modelState.detectReady,
      detectLoading: modelState.detectLoading,
      detectStatus: modelState.detectStatus,
      detectMs: latestSnap?.detectMs ?? null,
      detectedBoxes: modelState.detectedBoxes,
      ch4View: storyCh4View,
      intensity: storyIntensity,
      classFilter: storyClassFilter,
    };
  };

  const syncStoryState = (): void => {
    if (workspace === 'story') {
      storyView.updateLiveState(buildStoryLiveState());
    }
  };

  const syncWorkspaceDom = (): void => {
    const isStory = workspace === 'story';
    const isPipeline = workspace === 'pipeline';
    const isPatcher = workspace === 'patcher';
    const isStage = workspace === 'stage';

    storyLayer.hidden = !isStory;
    storyView.setVisible(isStory);

    lab0Layer.hidden = !isPipeline;
    lab0View.setVisible(isPipeline);

    patchLayer.classList.toggle('hidden', !isPatcher);
    patchCanvas.setVisible(isPatcher);

    sidebar.hidden = !isPatcher;
    appEl.classList.toggle('stage-only', isStage);
    appEl.classList.toggle('workspace-story', isStory);
    appEl.classList.toggle('workspace-pipeline', isPipeline);
    appEl.classList.toggle('workspace-stage', isStage);

    const showMission = isPatcher && activeLab !== null && activeLab.id !== 'lab0' && !missionDismissed;
    missionBar.hidden = !showMission;
    appEl.classList.toggle('has-mission-bar', showMission);

    if (showMission && activeLab) {
      missionCode.textContent = `LAB ${activeLab.number}`;
      missionTitle.textContent = activeLab.shortTitle.toUpperCase();
      missionText.textContent = `${activeLab.experiment} → ${activeLab.observe}`;
      btnNextLab.hidden = !activeLab.nextLabId;
    }

    for (const btn of document.querySelectorAll<HTMLButtonElement>('[data-workspace]')) {
      btn.classList.toggle('active', btn.dataset.workspace === workspace);
    }
    for (const btn of labPillsNav.querySelectorAll<HTMLButtonElement>('[data-lab-id]')) {
      btn.classList.toggle('active', activeLab !== null && btn.dataset.labId === activeLab.id);
    }

    if (isStory) {
      resizeStageCanvas();
      syncStoryState();
    } else {
      resizeStageCanvas();
    }
    ensureLoopRunning();
  };

  const syncUi = (fit = false): void => {
    const peekView = getPeekView();
    plan = compilePatchGraph(graph, peekView);
    syncModelReadiness();
    peekPill.hidden = !peekView;
    if (peekView) {
      peekPill.textContent = `PEEK: ${peekView.toUpperCase()}`;
    }

    // Unhide/layout workspace containers BEFORE patchCanvas.fitView measures clientWidth/clientHeight.
    syncWorkspaceDom();
    patchCanvas.render(graph, plan, selectedNodeId, peekNodeId, selectedEdgeId);
    if (fit) {
      patchCanvas.fitView(graph);
    }

    const selectedNode = selectedNodeId ? graph.nodes.find((n) => n.id === selectedNodeId) ?? null : null;
    const wireXRay = buildSelectedWireXRay();
    inspector.render(selectedNode, modelState, Boolean(selectedNode && peekNodeId === selectedNode.id), wireXRay);
  };

  const enterLab = (labId: string): void => {
    const lab = KINOFORM_LABS.find((l) => l.id === labId);
    if (!lab) return;
    activeLab = lab;
    missionDismissed = false;

    if (lab.workspace === 'pipeline') {
      workspace = 'pipeline';
      syncWorkspaceDom();
      return;
    }

    workspace = 'patcher';
    if (lab.presetId) {
      const preset = getPresetById(lab.presetId);
      if (preset) {
        graph = preset.create();
        selectPreset.value = preset.id;
      }
    }
    if (lab.initialViewMode) {
      const outNode = graph.nodes.find((n) => n.kind === 'outputStage');
      if (outNode) {
        graph = updateNodeParams(graph, outNode.id, { viewMode: lab.initialViewMode });
      }
    }
    peekNodeId = null;
    selectedEdgeId = null;
    selectedNodeId =
      (lab.focusNodeKind ? graph.nodes.find((n) => n.kind === lab.focusNodeKind)?.id : null) ??
      graph.nodes.find((n) => n.kind === 'outputStage')?.id ??
      null;
    syncUi(true);
    hotSwapDepthBackendIfNeeded(getActiveDepthIoMode());
  };

  const syncSourceMode = async (kind: SourceKind): Promise<void> => {
    if (!pipeline) {
      showError('WebGPU is required for live video / webcam GPU ingestion.');
      return;
    }
    try {
      if (kind === 'synth') {
        source.useSynth();
      } else if (kind === 'webcam') {
        await source.useWebcam();
      }
      pipeline.invalidateInFlight();
      modelState.sourceKind = source.kind;
      modelState.paused = source.paused;
      btnQuickWebcam.classList.toggle('active', source.kind === 'webcam');
      btnQuickWebcam.textContent = source.kind === 'webcam' ? 'Webcam ON' : 'Webcam';

      const srcNode = graph.nodes.find((n) => n.kind === 'videoSource');
      if (srcNode) {
        graph = updateNodeParams(graph, srcNode.id, { sourceKind: source.kind });
      }
      inspector.updateStatus(modelState);
      syncStoryState();
      syncUi();
    } catch (err) {
      showError(`Source error: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const loadDepthFromUrl = async (url: string): Promise<void> => {
    if (!pipeline || !workerClient || !depthEngine) {
      showError('WebGPU is required to run Depth Anything V2.');
      return;
    }
    lastForcedNotified = null;
    modelState.depthLoading = true;
    syncModelReadiness();
    inspector.updateStatus(modelState);
    syncStoryState();
    try {
      const onStatus = (msg: string) => {
        modelState.depthStatus = msg;
        inspector.updateStatus(modelState);
        syncStoryState();
      };
      if (getActiveDepthIoMode() === 'worker-isolated') {
        await workerClient.loadFromUrl(url, onStatus);
        activeDepthBytes = workerClient.getCachedModelBytes();
      } else {
        const bytes = await depthEngine.loadFromUrl(url, onStatus);
        activeDepthBytes = bytes;
      }
      pipeline.invalidateInFlight();
      pipeline.resetStats();
      syncModelReadiness();
      updateLiveMark();
      showToast('Depth Anything V2 loaded');
    } catch (err) {
      modelState.depthStatus = `Error: ${err instanceof Error ? err.message : String(err)}`;
      syncModelReadiness();
    } finally {
      modelState.depthLoading = false;
      syncModelReadiness();
      inspector.updateStatus(modelState);
      syncStoryState();
    }
  };

  const loadDepthFromBytes = async (
    bytes: Uint8Array,
    label?: string,
    targetMode?: IoMode,
  ): Promise<void> => {
    if (!pipeline || !workerClient || !depthEngine) {
      showError('WebGPU is required to run Depth Anything V2.');
      return;
    }
    lastForcedNotified = null;
    activeDepthBytes = bytes;
    modelState.depthLoading = true;
    if (label) modelState.depthStatus = `Loading ${label}...`;
    syncModelReadiness();
    inspector.updateStatus(modelState);
    syncStoryState();
    try {
      const onStatus = (msg: string) => {
        modelState.depthStatus = msg;
        inspector.updateStatus(modelState);
        syncStoryState();
      };
      const mode = targetMode ?? getActiveDepthIoMode();
      if (mode === 'worker-isolated') {
        await workerClient.loadFromBytes(bytes, onStatus);
      } else {
        await depthEngine.loadFromBytes(bytes, onStatus);
      }
      pipeline.invalidateInFlight();
      pipeline.resetStats();
      syncModelReadiness();
      updateLiveMark();
    } catch (err) {
      modelState.depthStatus = `Error: ${err instanceof Error ? err.message : String(err)}`;
      syncModelReadiness();
    } finally {
      modelState.depthLoading = false;
      syncModelReadiness();
      inspector.updateStatus(modelState);
      syncStoryState();
    }
  };

  const hotSwapDepthBackendIfNeeded = (nextMode: IoMode): void => {
    if (!workerClient || !depthEngine) return;
    const cached = getCachedDepthBytes();
    if (!cached) {
      syncModelReadiness();
      return;
    }
    if (nextMode === 'worker-isolated' && !workerClient.isReady) {
      void loadDepthFromBytes(cached, 'cached model into Worker', nextMode);
    } else if (nextMode !== 'worker-isolated' && !depthEngine.isReady) {
      void loadDepthFromBytes(cached, 'cached model into Main GPU', nextMode);
    } else {
      syncModelReadiness();
    }
  };

  const loadMask = async (): Promise<void> => {
    if (!pipeline || !maskClient) {
      showError('WebGPU is required to run MODNet matting.');
      return;
    }
    modelState.maskLoading = true;
    syncModelReadiness();
    inspector.updateStatus(modelState);
    syncStoryState();
    try {
      await maskClient.loadFromUrl(MODNET_URL, (msg) => {
        modelState.maskStatus = msg;
        inspector.updateStatus(modelState);
        syncStoryState();
      });
      pipeline.resetStats();
      syncModelReadiness();
      updateLiveMark();
      showToast('MODNet MaskField loaded');
    } catch (err) {
      modelState.maskStatus = `Error: ${err instanceof Error ? err.message : String(err)}`;
      syncModelReadiness();
    } finally {
      modelState.maskLoading = false;
      syncModelReadiness();
      inspector.updateStatus(modelState);
      syncStoryState();
    }
  };

  const loadPose = async (): Promise<void> => {
    if (!pipeline || !poseClient) {
      showError('WebGPU is required to run MoveNet pose detection.');
      return;
    }
    modelState.poseLoading = true;
    syncModelReadiness();
    inspector.updateStatus(modelState);
    try {
      await poseClient.loadFromUrl(MOVENET_URL, (msg) => {
        modelState.poseStatus = msg;
        inspector.updateStatus(modelState);
      });
      pipeline.resetStats();
      syncModelReadiness();
      updateLiveMark();
      showToast('MoveNet Pose PointBuffer loaded');
    } catch (err) {
      modelState.poseStatus = `Error: ${err instanceof Error ? err.message : String(err)}`;
      syncModelReadiness();
    } finally {
      modelState.poseLoading = false;
      syncModelReadiness();
      inspector.updateStatus(modelState);
    }
  };

  const loadDetectUrl = async (url: string): Promise<void> => {
    if (!pipeline || !detectClient) {
      showError('WebGPU is required to run YOLO object detection.');
      return;
    }
    modelState.detectLoading = true;
    syncModelReadiness();
    inspector.updateStatus(modelState);
    syncStoryState();
    try {
      await detectClient.loadFromUrl(url, (msg) => {
        modelState.detectStatus = msg;
        inspector.updateStatus(modelState);
        syncStoryState();
      });
      pipeline.resetStats();
      syncModelReadiness();
      updateLiveMark();
      showToast('YOLO BoxBuffer detector loaded');
    } catch (err) {
      modelState.detectStatus = `Error: ${err instanceof Error ? err.message : String(err)}`;
      syncModelReadiness();
    } finally {
      modelState.detectLoading = false;
      syncModelReadiness();
      inspector.updateStatus(modelState);
      syncStoryState();
    }
  };

  const storyView = new StoryView(storyLayer, gpu?.adapter ?? null, {
    onActiveStageSlot: (chapter) => {
      activeStoryChapter = chapter;
      resizeStageCanvas();
    },
    onSelectSource: (kind) => {
      void syncSourceMode(kind);
    },
    onTogglePause: () => {
      modelState.paused = source.togglePause();
      inspector.updateStatus(modelState);
      syncStoryState();
    },
    onLoadDepth: () => {
      void loadDepthFromUrl(DEFAULT_DEPTH_URL);
    },
    onSetDepthSize: (size) => {
      storyDepthSize = size;
      pipeline?.resetStats();
      syncStoryState();
    },
    onSetDepthIoMode: (mode) => {
      storyDepthIoMode = mode;
      pipeline?.invalidateInFlight();
      pipeline?.resetStats();
      hotSwapDepthBackendIfNeeded(mode);
      syncStoryState();
    },
    onSetWarpEnabled: (enabled) => {
      storyWarpEnabled = enabled;
      syncStoryState();
    },
    onLoadMask: () => {
      void loadMask();
    },
    onSetCh4View: (view) => {
      storyCh4View = view;
      syncStoryState();
    },
    onSetIntensity: (val) => {
      storyIntensity = val;
    },
    onLoadDetect: () => {
      void loadDetectUrl(YOLOV8N_URL);
    },
    onSetClassFilter: (classId) => {
      storyClassFilter = classId;
      syncStoryState();
    },
    onOpenWorkbench: (presetId) => {
      const preset = getPresetById(presetId ?? 'full-studio') ?? PATCH_PRESETS[0];
      graph = preset.create();
      selectPreset.value = preset.id;
      workspace = 'patcher';
      activeLab = KINOFORM_LABS[5];
      missionDismissed = true;
      peekNodeId = null;
      selectedEdgeId = null;
      selectedNodeId = graph.nodes.find((n) => n.kind === 'outputStage')?.id ?? null;
      syncUi(true);
      hotSwapDepthBackendIfNeeded(getActiveDepthIoMode());
    },
    onOpenReference: () => {
      workspace = 'pipeline';
      activeLab = KINOFORM_LABS[0];
      syncWorkspaceDom();
    },
  });

  // Create one permanent WebGPU canvas per live Story chapter slot on the shared GPUDevice
  const storySlotResizeObs = new ResizeObserver(() => resizeStageCanvas());
  if (gpu) {
    for (const ch of ['ch2', 'ch3', 'ch4', 'ch5'] as const) {
      const slotEl = storyView.getSlotElement(ch);
      if (!slotEl) continue;
      const c = document.createElement('canvas');
      c.className = 'story-gpu-canvas';
      c.width = 960;
      c.height = 540;
      slotEl.appendChild(c);
      const ctx = c.getContext('webgpu');
      if (ctx) {
        ctx.configure({
          device: gpu.device,
          format: gpu.presentationFormat,
          alphaMode: 'opaque',
        });
        storyTargets.set(ch, { canvas: c, ctx });
        storySlotResizeObs.observe(slotEl);
      }
    }
  }
  resizeStageCanvas();

  const lab0View = new Lab0PipelineView(lab0Layer, {
    adapter: gpu?.adapter ?? null,
    onLaunchPatcher: (labId) => {
      enterLab(labId ?? 'lab1');
    },
  });

  const patchCanvas = new PatchCanvas(patchLayer, {
    onSelectNode: (nodeId) => {
      selectedNodeId = nodeId;
      selectedEdgeId = null;
      syncUi();
    },
    onSelectEdge: (edgeId) => {
      selectedEdgeId = edgeId;
      selectedNodeId = null;
      syncUi();
    },
    onMoveNode: (nodeId, x, y) => {
      graph = moveNode(graph, nodeId, x, y);
    },
    onConnect: (fromNode, fromPort, toNode, toPort) => {
      const next = connectPorts(graph, fromNode, fromPort, toNode, toPort);
      if (next !== graph) {
        pushUndo(graph);
        graph = next;
      }
      syncUi();
    },
    onDisconnect: (edgeId) => {
      const next = disconnectEdge(graph, edgeId);
      if (next !== graph) {
        pushUndo(graph);
        graph = next;
      }
      if (selectedEdgeId === edgeId) selectedEdgeId = null;
      syncUi();
    },
    onAddNode: (kind: NodeKind, x: number, y: number) => {
      pushUndo(graph);
      const added = addNode(graph, kind, x, y);
      graph = added.graph;
      selectedNodeId = added.node.id;
      selectedEdgeId = null;
      syncUi();
    },
    onRemoveNode: (nodeId) => {
      const next = removeNode(graph, nodeId);
      if (next !== graph) {
        pushUndo(graph);
        graph = next;
      }
      if (selectedNodeId === nodeId) selectedNodeId = null;
      if (peekNodeId === nodeId) peekNodeId = null;
      syncUi();
    },
    onPeekNode: (nodeId) => {
      peekNodeId = peekNodeId === nodeId ? null : nodeId;
      syncUi();
    },
  });

  const inspector = new NodeInspector(inspectorRoot, {
    onUpdateParams: (nodeId, patch) => {
      const prevIoMode = plan.config.ioMode;
      const prevReadbackKey = [...plan.readbackEdgeIds].sort().join(',');
      const prevActiveKey = `${plan.activeNodeIds.size}:${plan.activeEdgeIds.size}`;
      graph = updateNodeParams(graph, nodeId, patch);
      const nextPlan = compilePatchGraph(graph, getPeekView());
      plan = nextPlan;

      // Sync latest immutable node params into Inspector without destroying textarea focus
      const updatedNode = graph.nodes.find((n) => n.id === nodeId) ?? null;
      inspector.syncCurrentNode(updatedNode);

      // Avoid 60 Hz full DOM rebuilds of PatchCanvas during continuous slider drags
      const nextReadbackKey = [...plan.readbackEdgeIds].sort().join(',');
      const nextActiveKey = `${plan.activeNodeIds.size}:${plan.activeEdgeIds.size}`;
      if (nextReadbackKey !== prevReadbackKey || nextActiveKey !== prevActiveKey) {
        patchCanvas.render(graph, plan, selectedNodeId, peekNodeId, selectedEdgeId);
      }

      if (patch.ioMode && patch.ioMode !== prevIoMode) {
        pipeline?.invalidateInFlight();
        pipeline?.resetStats();
        hotSwapDepthBackendIfNeeded(patch.ioMode as IoMode);
      }
      if (patch.modelSize) {
        pipeline?.resetStats();
      }
    },
    onSelectSource: (kind) => {
      void syncSourceMode(kind);
    },
    onPickVideoFile: () => inputVideo.click(),
    onTogglePause: () => {
      modelState.paused = source.togglePause();
      inspector.updateStatus(modelState);
    },
    onLoadDepthUrl: (url) => {
      void loadDepthFromUrl(url);
    },
    onPickLocalDepthOnnx: () => inputOnnx.click(),
    onLoadMask: () => {
      void loadMask();
    },
    onLoadPose: () => {
      void loadPose();
    },
    onLoadDetectUrl: (url) => {
      void loadDetectUrl(url);
    },
    onTogglePeek: (nodeId) => {
      peekNodeId = peekNodeId === nodeId ? null : nodeId;
      syncUi();
    },
    onToggleBypass: (nodeId) => {
      const next = toggleNodeBypass(graph, nodeId);
      if (next !== graph) {
        pushUndo(graph);
        graph = next;
        syncUi();
      }
    },
    onStepFrame: (delta) => {
      void source.stepFrame(delta).then((info) => {
        if (!info) {
          showToast('Load an .mp4 file to step frame-by-frame with WebCodecs');
          return;
        }
        modelState.paused = true;
        modelState.webcodecsStep = info;
        inspector.updateStatus(modelState);
      });
    },
    onDisconnectEdge: (edgeId) => {
      const next = disconnectEdge(graph, edgeId);
      if (next !== graph) {
        pushUndo(graph);
        graph = next;
      }
      if (selectedEdgeId === edgeId) selectedEdgeId = null;
      syncUi();
    },
    onToggleAudioMic: () => {
      if (!pipeline) return;
      void pipeline
        .toggleAudioMic()
        .then((active) => {
          modelState.audioActive = active;
          inspector.updateStatus(modelState);
          showToast(active ? 'Mic Audio FFT enabled' : 'Mic Audio FFT stopped');
        })
        .catch((err) => {
          showError(`Mic FFT failed: ${err instanceof Error ? err.message : String(err)}`);
        });
    },
    onStartMp4: (codec, bitrateMbps, fps) => {
      if (!pipeline) return;
      if (!plan.useMp4Export) {
        showToast('Wire a Texture2D into WebCodecs MP4.Stage In first');
        return;
      }
      void pipeline
        .startMp4Recording(stage, { codec, bitrateMbps, fps })
        .then(() => {
          modelState.recorderStatus = pipeline.getMp4Status();
          inspector.updateStatus(modelState);
          if (modelState.recorderStatus.state === 'recording') {
            showToast(`Recording MP4 (${modelState.recorderStatus.codec})`);
          } else if (modelState.recorderStatus.errorMessage) {
            showError(modelState.recorderStatus.errorMessage);
          }
        });
    },
    onStopMp4: () => {
      if (!pipeline) return;
      void pipeline.stopMp4Recording('kinoform-capture.mp4').then((ok) => {
        modelState.recorderStatus = pipeline.getMp4Status();
        inspector.updateStatus(modelState);
        showToast(ok ? 'Downloaded +faststart kinoform-capture.mp4' : 'MP4 capture stopped');
      });
    },
  });

  for (const btn of document.querySelectorAll<HTMLButtonElement>('[data-workspace]')) {
    btn.addEventListener('click', () => {
      const next = btn.dataset.workspace as WorkspaceMode;
      workspace = next;
      if (next === 'pipeline') {
        activeLab = KINOFORM_LABS[0];
      } else if (next === 'patcher' && (!activeLab || activeLab.id === 'lab0')) {
        activeLab = KINOFORM_LABS[1];
      }
      syncUi(next === 'patcher');
      if (next !== 'pipeline') {
        hotSwapDepthBackendIfNeeded(getActiveDepthIoMode());
      }
    });
  }

  labPillsNav.addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('[data-lab-id]');
    if (btn?.dataset.labId) {
      enterLab(btn.dataset.labId);
    }
  });

  btnNextLab.addEventListener('click', () => {
    if (activeLab?.nextLabId) {
      enterLab(activeLab.nextLabId);
    }
  });

  btnDismissLab.addEventListener('click', () => {
    missionDismissed = true;
    syncWorkspaceDom();
  });

  btnQuickWebcam.addEventListener('click', () => {
    void syncSourceMode(source.kind === 'webcam' ? 'synth' : 'webcam');
  });

  selectPreset.addEventListener('change', () => {
    const preset = getPresetById(selectPreset.value);
    if (!preset) return;
    graph = preset.create();
    workspace = 'patcher';
    peekNodeId = null;
    selectedEdgeId = null;
    selectedNodeId = graph.nodes.find((n) => n.kind === 'outputStage')?.id ?? null;
    syncUi(true);
    hotSwapDepthBackendIfNeeded(getActiveDepthIoMode());
    showToast(`Switched to "${preset.label}"`);
  });

  btnShareUrl.addEventListener('click', async () => {
    const hash = encodeGraphToHash(graph);
    window.history.replaceState(null, '', hash);
    try {
      await navigator.clipboard.writeText(window.location.href);
      showToast('Shareable patch URL copied');
    } catch {
      showToast('Updated URL hash — copy from address bar');
    }
  });

  btnExportJson.addEventListener('click', () => {
    const json = serializeGraph(graph);
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `kinoform-${graph.name.toLowerCase().replace(/[^a-z0-9]+/g, '-')}.json`;
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    showToast('Exported patch JSON');
  });

  btnImportJson.addEventListener('click', () => inputPatchJson.click());
  inputPatchJson.addEventListener('change', async () => {
    const file = inputPatchJson.files?.[0];
    if (!file) return;
    try {
      graph = deserializeGraph(await file.text());
      workspace = 'patcher';
      peekNodeId = null;
      selectedEdgeId = null;
      selectedNodeId = graph.nodes.find((n) => n.kind === 'outputStage')?.id ?? null;
      syncUi(true);
      hotSwapDepthBackendIfNeeded(getActiveDepthIoMode());
      showToast(`Imported "${graph.name}"`);
    } catch (err) {
      showError(`Invalid patch JSON: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      inputPatchJson.value = '';
    }
  });

  btnToggleSidebar.addEventListener('click', () => sidebar.classList.toggle('collapsed'));

  inputVideo.addEventListener('change', async () => {
    const file = inputVideo.files?.[0];
    if (!file) return;
    try {
      await source.useFile(file);
      pipeline?.invalidateInFlight();
      modelState.sourceKind = 'file';
      modelState.paused = false;
      btnQuickWebcam.classList.remove('active');
      btnQuickWebcam.textContent = 'Webcam';
      inspector.updateStatus(modelState);
      syncStoryState();
      showToast(`Loaded video: ${file.name}`);
    } catch (err) {
      showError(`Could not load video: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      inputVideo.value = '';
    }
  });

  inputOnnx.addEventListener('change', async () => {
    const file = inputOnnx.files?.[0];
    if (!file) return;
    try {
      const bytes = new Uint8Array(await file.arrayBuffer());
      await loadDepthFromBytes(bytes, file.name);
    } catch (err) {
      showError(`Could not read ONNX file: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      inputOnnx.value = '';
    }
  });

  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', async (e) => {
    e.preventDefault();
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    const name = file.name.toLowerCase();
    if (name.endsWith('.onnx')) {
      try {
        const bytes = new Uint8Array(await file.arrayBuffer());
        await loadDepthFromBytes(bytes, file.name);
      } catch (err) {
        showError(`Could not read ONNX file: ${err instanceof Error ? err.message : String(err)}`);
      }
    } else if (name.endsWith('.json')) {
      try {
        graph = deserializeGraph(await file.text());
        workspace = 'patcher';
        peekNodeId = null;
        selectedEdgeId = null;
        selectedNodeId = graph.nodes.find((n) => n.kind === 'outputStage')?.id ?? null;
        syncUi(true);
        hotSwapDepthBackendIfNeeded(getActiveDepthIoMode());
        showToast(`Loaded patch "${graph.name}"`);
      } catch (err) {
        showError(`Invalid patch JSON: ${err instanceof Error ? err.message : String(err)}`);
      }
    } else if (file.type.startsWith('video/')) {
      try {
        await source.useFile(file);
        pipeline?.invalidateInFlight();
        modelState.sourceKind = 'file';
        modelState.paused = false;
        btnQuickWebcam.classList.remove('active');
        btnQuickWebcam.textContent = 'Webcam';
        inspector.updateStatus(modelState);
        syncStoryState();
        showToast(`Loaded video: ${file.name}`);
      } catch (err) {
        showError(`Could not load video: ${err instanceof Error ? err.message : String(err)}`);
      }
    }
  });

  btnBench.addEventListener('click', () => {
    if (!pipeline || benchmark.isRecording) return;
    pipeline.resetStats();
    btnBench.disabled = true;
    btnBench.textContent = 'Recording 5s...';
    benchSummary.textContent = 'Capturing 5.0s frame pacing...';
    benchmark.start(5000, {
      patch: graph.name,
      source: source.kind,
      ioMode: plan.config.ioMode,
      modelSize: plan.config.modelSize,
      cadence: plan.config.cadence,
      warpEnabled: plan.useDepthWarp,
      viewMode: plan.config.viewMode,
      maskActive: plan.useMask && Boolean(maskClient?.isReady),
      poseActive: plan.usePose && Boolean(poseClient?.isReady),
      detectActive: plan.useDetect && Boolean(detectClient?.isReady),
    });
  });

  btnExportBench.addEventListener('click', () => {
    if (lastReport) downloadBenchmarkJson(lastReport);
  });

  const keyViewMap: Record<string, ViewMode> = {
    '1': 'refract',
    '2': 'contours',
    '3': 'kaleido',
    '4': 'depth',
    '5': 'flow',
    '6': 'source',
    '7': 'split',
    '8': 'trails',
    '9': 'posefield',
    '0': 'mask',
  };

  window.addEventListener('keydown', (e) => {
    const target = e.target;
    if (
      target instanceof HTMLInputElement ||
      target instanceof HTMLSelectElement ||
      target instanceof HTMLTextAreaElement ||
      (target instanceof HTMLElement && target.isContentEditable)
    ) {
      return;
    }
    if ((e.metaKey || e.ctrlKey) && (e.key === 'z' || e.key === 'Z') && workspace === 'patcher') {
      e.preventDefault();
      if (e.shiftKey) {
        const next = redoStack.pop();
        if (next) {
          undoStack.push(graph);
          graph = next;
          syncUi();
          showToast('Redo');
        }
      } else {
        const prev = undoStack.pop();
        if (prev) {
          redoStack.push(graph);
          graph = prev;
          syncUi();
          showToast('Undo');
        }
      }
      return;
    }
    if ((e.metaKey || e.ctrlKey) && (e.key === 'y' || e.key === 'Y') && workspace === 'patcher') {
      e.preventDefault();
      const next = redoStack.pop();
      if (next) {
        undoStack.push(graph);
        graph = next;
        syncUi();
        showToast('Redo');
      }
      return;
    }
    if (e.key === 'Tab' && (workspace === 'patcher' || workspace === 'stage')) {
      e.preventDefault();
      workspace = workspace === 'stage' ? 'patcher' : 'stage';
      syncUi(workspace === 'patcher');
    } else if ((e.key === 'h' || e.key === 'H') && workspace === 'patcher') {
      sidebar.classList.toggle('collapsed');
    } else if ((e.key === 'b' || e.key === 'B') && workspace === 'patcher' && selectedNodeId) {
      const next = toggleNodeBypass(graph, selectedNodeId);
      if (next !== graph) {
        pushUndo(graph);
        graph = next;
        syncUi();
        const n = graph.nodes.find((x) => x.id === selectedNodeId);
        showToast(n?.bypassed ? 'Node bypassed (0 GPU passes)' : 'Node active');
      }
    } else if ((e.key === 'ArrowLeft' || e.key === 'ArrowRight') && (workspace === 'patcher' || workspace === 'stage')) {
      if (source.kind === 'file' && source.webcodecsStepper.isLoaded) {
        e.preventDefault();
        const delta = e.key === 'ArrowRight' ? 1 : -1;
        void source.stepFrame(delta).then((info) => {
          if (info) {
            modelState.paused = true;
            modelState.webcodecsStep = info;
            inspector.updateStatus(modelState);
          }
        });
      }
    } else if (
      e.key === ' ' &&
      (workspace === 'patcher' || workspace === 'stage') &&
      !(target instanceof HTMLButtonElement) &&
      !(target instanceof HTMLAnchorElement)
    ) {
      e.preventDefault();
      modelState.paused = source.togglePause();
      inspector.updateStatus(modelState);
    } else if (
      e.key === 'Escape' &&
      (workspace === 'patcher' || workspace === 'stage') &&
      (peekNodeId || selectedEdgeId)
    ) {
      peekNodeId = null;
      selectedEdgeId = null;
      syncUi();
    } else if ((e.key === 'c' || e.key === 'C') && (workspace === 'patcher' || workspace === 'stage')) {
      const outNode = graph.nodes.find((n) => n.kind === 'outputStage');
      if (outNode) {
        const cur = outNode.params.contactSheet === true;
        graph = updateNodeParams(graph, outNode.id, { contactSheet: !cur });
        syncUi();
        showToast(!cur ? 'Contact Sheet ON (6-tile GPU breakdown)' : 'Contact Sheet OFF');
      }
    } else if (keyViewMap[e.key] && (workspace === 'patcher' || workspace === 'stage')) {
      peekNodeId = null;
      const outNode = graph.nodes.find((n) => n.kind === 'outputStage');
      if (outNode) {
        graph = updateNodeParams(graph, outNode.id, { viewMode: keyViewMap[e.key] });
        syncUi();
      }
    }
  });

  let lastHudUpdate = 0;
  let maxReadbacksWindow = 0;

  const buildNodeBadges = (snap: TelemetrySnapshot): Record<string, NodeRuntimeBadge> => {
    const badges: Record<string, NodeRuntimeBadge> = {};
    for (const node of graph.nodes) {
      if (node.bypassed) {
        badges[node.id] = { text: 'BYPASS', state: 'idle' };
        continue;
      }
      switch (node.kind) {
        case 'videoSource':
          badges[node.id] = {
            text: source.paused ? 'PAUSED' : source.kind.toUpperCase(),
            state: source.paused ? 'idle' : 'fast',
          };
          break;
        case 'opticalFlow':
          badges[node.id] = {
            text: plan.useFlow ? 'FAST 120Hz' : 'UNWIRED',
            state: plan.useFlow ? 'fast' : 'idle',
          };
          break;
        case 'depthModel': {
          const isNaive = node.params.ioMode === 'naive-cpu';
          if (isNaive && snap.modelReady) {
            badges[node.id] = {
              text: snap.slowLaneMs !== null ? `READBACK ${snap.slowLaneMs.toFixed(0)}ms` : 'CPU READBACK',
              state: 'warn',
            };
          } else if (snap.modelReady) {
            badges[node.id] = {
              text: snap.slowLaneMs !== null ? `LIVE ${snap.slowLaneMs.toFixed(0)}ms` : 'LIVE',
              state: 'live',
            };
          } else {
            badges[node.id] = { text: modelState.depthLoading ? 'LOADING' : 'IDLE', state: 'idle' };
          }
          break;
        }
        case 'maskModel':
          badges[node.id] = snap.maskReady
            ? { text: snap.maskMs !== null ? `LIVE ${snap.maskMs.toFixed(0)}ms` : 'LIVE', state: 'live' }
            : { text: modelState.maskLoading ? 'LOADING' : 'IDLE', state: 'idle' };
          break;
        case 'poseModel':
          badges[node.id] = snap.poseReady
            ? {
                text:
                  snap.poseMs !== null
                    ? `${snap.activeKeypoints}kp · ${snap.poseMs.toFixed(0)}ms`
                    : 'LIVE',
                state: 'live',
              }
            : { text: modelState.poseLoading ? 'LOADING' : 'IDLE', state: 'idle' };
          break;
        case 'detectModel':
          badges[node.id] = snap.detectReady
            ? {
                text:
                  snap.detectMs !== null
                    ? `${snap.detectedBoxes.length} box · ${snap.detectMs.toFixed(0)}ms`
                    : 'LIVE',
                state: 'live',
              }
            : { text: modelState.detectLoading ? 'LOADING' : 'IDLE', state: 'idle' };
          break;
        case 'roiCrop':
          badges[node.id] = {
            text: plan.useRoi ? 'GPU 320px' : 'UNWIRED',
            state: plan.useRoi ? 'fast' : 'idle',
          };
          break;
        case 'feedbackTrail':
          badges[node.id] = {
            text: plan.useFeedback ? 'FAST 120Hz' : 'UNWIRED',
            state: plan.useFeedback ? 'fast' : 'idle',
          };
          break;
        case 'shaderEffect':
        case 'blendCompositor':
        case 'fieldRemap':
        case 'particleSim':
        case 'fluidSim':
        case 'fresnelOptics': {
          const isActive = plan.activeNodeIds.has(node.id);
          const ms = snap.nodeGpuMs[node.id];
          const label =
            ms !== undefined
              ? `${ms.toFixed(2)} ms`
              : isActive
                ? 'FAST GPU'
                : 'UNWIRED';
          badges[node.id] = { text: label, state: isActive ? 'fast' : 'idle' };
          break;
        }
        case 'customWgsl': {
          const errs = snap.customWgslErrors[node.id] ?? [];
          const hasErr = errs.some((e) => e.severity === 'error');
          const ms = snap.nodeGpuMs[node.id];
          badges[node.id] = hasErr
            ? { text: `WGSL ERR (${errs.length})`, state: 'warn' }
            : {
                text: ms !== undefined ? `WGSL ${ms.toFixed(2)}ms` : plan.activeNodeIds.has(node.id) ? 'WGSL LIVE' : 'UNWIRED',
                state: plan.activeNodeIds.has(node.id) ? 'fast' : 'idle',
              };
          break;
        }
        case 'signalExtractor': {
          const v = snap.signalValues[node.id];
          badges[node.id] =
            v !== undefined
              ? { text: `SIG ${v.toFixed(2)}`, state: 'live' }
              : { text: 'UNWIRED', state: 'idle' };
          break;
        }
        case 'mp4Export': {
          const rec = snap.recorderStatus;
          badges[node.id] =
            rec.state === 'recording'
              ? { text: `REC ${rec.framesEncoded}f`, state: 'warn' }
              : rec.state === 'unsupported'
                ? { text: 'NO WEBCODECS', state: 'idle' }
                : { text: plan.useMp4Export ? 'READY' : 'UNWIRED', state: plan.useMp4Export ? 'fast' : 'idle' };
          break;
        }
        case 'outputStage':
          badges[node.id] = {
            text: plan.config.contactSheet ? `SHEET · ${snap.fps.toFixed(0)} fps` : `${snap.fps.toFixed(0)} fps`,
            state: snap.droppedFrames > 0 ? 'warn' : 'fast',
          };
          break;
      }
    }
    return badges;
  };

  const getStoryStepArgs = (chapter: LiveChapterId = activeStoryChapter): {
    config: PipelineConfig;
    flags: GraphExecutionFlags;
  } => {
    const viewMode: ViewMode =
      chapter === 'ch2'
        ? 'depth'
        : chapter === 'ch3'
          ? 'split'
          : chapter === 'ch4'
            ? storyCh4View
            : 'detect';

    const config: PipelineConfig = {
      viewMode,
      ioMode: storyDepthIoMode,
      modelSize: storyDepthSize,
      maskSize: 256,
      cadence: chapter === 'ch3' ? 8 : 3,
      warpEnabled: chapter === 'ch3' ? storyWarpEnabled : true,
      intensity: storyIntensity,
      advectGain: 0.85,
      trailDecay: 0.93,
      detectConfThreshold: 0.35,
      detectClassFilter: storyClassFilter,
      roiPadding: 0.08,
    };

    const flags: GraphExecutionFlags = {
      useFlow: true,
      useDepth: chapter !== 'ch5',
      useDepthWarp: chapter === 'ch3' ? storyWarpEnabled : true,
      useMask: chapter === 'ch4',
      useMaskWarp: chapter === 'ch4',
      usePose: false,
      useDetect: chapter === 'ch5',
      useRoi: chapter === 'ch5',
      useFeedback: chapter === 'ch4' && storyCh4View === 'trails',
      depthFromSynth: false,
    };

    return { config, flags };
  };

  const updateHud = (snap: TelemetrySnapshot, now: number): void => {
    latestSnap = snap;
    dtRing.push(snap.dtMs);
    if (dtRing.length > 90) dtRing.shift();

    maxReadbacksWindow = Math.max(maxReadbacksWindow, snap.readbacksPerFrame);
    if (workspace === 'patcher') {
      sparkline.push(snap.dtMs, snap.slowTickJustRan);
    }

    if (benchmark.isRecording) {
      const report = benchmark.record({
        dtMs: snap.dtMs,
        fastLaneGpuMs: snap.fastLaneGpuMs,
        slowLaneMs: snap.slowLaneMs,
        slowTickJustRan: snap.slowTickJustRan,
        readbacks: snap.readbacksPerFrame,
      });
      if (report) {
        lastReport = report;
        btnBench.disabled = false;
        btnBench.textContent = 'Bench 5s';
        btnExportBench.disabled = false;
        benchSummary.textContent = report.summaryText;
        console.info('[Kinoform Benchmark]', report);
      } else {
        btnBench.textContent = `Bench ${Math.round(benchmark.progress * 100)}%`;
      }
    }

    if (snap.effectiveModelSize && snap.effectiveModelSize !== lastForcedNotified) {
      lastForcedNotified = snap.effectiveModelSize;
      storyDepthSize = snap.effectiveModelSize;
      const depthNode = graph.nodes.find((n) => n.kind === 'depthModel');
      if (depthNode) {
        graph = updateNodeParams(graph, depthNode.id, { modelSize: snap.effectiveModelSize });
      }
      modelState.depthStatus = `Fixed-shape ONNX export — locked to ${snap.effectiveModelSize}px`;
      syncUi();
    }

    if (now - lastHudUpdate < 125) return;
    lastHudUpdate = now;

    modelState.detectedBoxes = snap.detectedBoxes;
    modelState.webcodecsStep = source.getWebCodecsInfo();
    modelState.signalValues = snap.signalValues;
    modelState.customWgslErrors = snap.customWgslErrors;
    modelState.nodeGpuMs = snap.nodeGpuMs;
    modelState.recorderStatus = snap.recorderStatus;
    modelState.poolTexturesActive = snap.poolTexturesActive;
    modelState.poolVramBytes = snap.poolVramBytes;

    if (workspace === 'story') {
      storyView.updateLiveState(buildStoryLiveState());
      return;
    }

    if (selectedNodeId && workspace === 'patcher') {
      inspector.updateStatus(modelState);
    }

    mFps.textContent = snap.fps.toFixed(1);
    mFast.textContent =
      snap.fastLaneGpuMs !== null ? `${snap.fastLaneGpuMs.toFixed(2)} ms` : `${snap.frameMs.toFixed(1)} ms`;
    const depthStr = snap.slowLaneMs !== null ? `${snap.slowLaneMs.toFixed(0)}ms` : '--';
    const detStr = snap.detectMs !== null ? `${snap.detectMs.toFixed(0)}ms` : '--';
    mSlow.textContent = `${depthStr} / ${detStr}`;
    const maskStr = snap.maskMs !== null ? `${snap.maskMs.toFixed(0)}ms` : '--';
    const poseStr = snap.poseMs !== null ? `${snap.poseMs.toFixed(0)}ms` : '--';
    mExtra.textContent = `${maskStr} / ${poseStr}`;
    mReadbacks.textContent = String(maxReadbacksWindow);
    mReadbacks.classList.toggle('warn', maxReadbacksWindow > 0);
    mDrops.textContent = String(snap.droppedFrames);
    mDrops.classList.toggle('warn', snap.droppedFrames > 0);
    maxReadbacksWindow = 0;

    if (workspace === 'patcher') {
      patchCanvas.updateBadges(buildNodeBadges(snap));
    }
  };

  const shouldRunLoop = (): boolean =>
    Boolean(pipeline) && !deviceLost && !document.hidden && workspace !== 'pipeline';

  const loop = (now: number): void => {
    rafId = 0;
    if (!shouldRunLoop() || !pipeline) return;

    if (workspace === 'story') {
      // Warm up each chapter canvas once so none starts as a blank black frame before scrolling
      let chapterToRender: LiveChapterId = activeStoryChapter;
      for (const ch of ['ch2', 'ch3', 'ch4', 'ch5'] as const) {
        if (!storyWarmedUp.has(ch) && storyTargets.has(ch)) {
          chapterToRender = ch;
          storyWarmedUp.add(ch);
          break;
        }
      }
      const target = storyTargets.get(chapterToRender);
      if (target) {
        const args = getStoryStepArgs(chapterToRender);
        const snap = pipeline.step(now, args.config, target.canvas, args.flags, target.ctx);
        updateHud(snap, now);
      }
    } else {
      const snap = pipeline.step(now, plan.config, stage, {
        useFlow: plan.useFlow,
        useDepth: plan.useDepth,
        useDepthWarp: plan.useDepthWarp,
        useMask: plan.useMask,
        useMaskWarp: plan.useMaskWarp,
        usePose: plan.usePose,
        useDetect: plan.useDetect,
        useRoi: plan.useRoi,
        useFeedback: plan.useFeedback,
        depthFromSynth: plan.depthFromSynth,
        depthFromRoi: plan.depthFromRoi,
        poseFromRoi: plan.poseFromRoi,
        useMp4Export: plan.useMp4Export,
        compiledSchedule: plan.schedule,
      });
      updateHud(snap, now);
    }

    if (shouldRunLoop()) {
      rafId = requestAnimationFrame(loop);
    }
  };

  function ensureLoopRunning(): void {
    if (!shouldRunLoop()) {
      stopLoop();
      return;
    }
    if (rafId === 0) {
      pipeline?.resetTiming();
      rafId = requestAnimationFrame(loop);
    }
  }

  document.addEventListener('visibilitychange', () => {
    ensureLoopRunning();
  });

  window.addEventListener('pagehide', () => {
    stopLoop();
    storySlotResizeObs.disconnect();
    pipeline?.destroy();
    void depthEngine?.dispose();
    workerClient?.dispose();
    maskClient?.dispose();
    poseClient?.dispose();
    detectClient?.dispose();
    source.destroy();
    storyView.destroy();
    lab0View.destroy();
    patchCanvas.destroy();
  });

  syncUi(true);
  if (deepLinkChapterId) {
    requestAnimationFrame(() => {
      const targetEl = document.getElementById(deepLinkChapterId);
      targetEl?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  }

  // Live deep-link hash router (supports in-tab #reference, #preset=..., #story-ch..., #patch=...)
  window.addEventListener('hashchange', () => {
    const h = window.location.hash.trim();
    const shared = decodeGraphFromHash(h);
    if (shared) {
      pushUndo(graph);
      graph = shared;
      workspace = 'patcher';
      peekNodeId = null;
      selectedEdgeId = null;
      selectedNodeId = graph.nodes.find((n) => n.kind === 'outputStage')?.id ?? null;
      syncUi(true);
      hotSwapDepthBackendIfNeeded(getActiveDepthIoMode());
      return;
    }
    const pm = h.match(/^#preset=([a-z0-9-]+)$/i);
    if (pm) {
      const p = getPresetById(pm[1]);
      if (p) {
        pushUndo(graph);
        graph = p.create();
        selectPreset.value = p.id;
        workspace = 'patcher';
        missionDismissed = true;
        peekNodeId = null;
        selectedEdgeId = null;
        selectedNodeId = graph.nodes.find((n) => n.kind === 'outputStage')?.id ?? null;
        syncUi(true);
        hotSwapDepthBackendIfNeeded(getActiveDepthIoMode());
        return;
      }
    }
    if (h === '#reference' || h === '#pipeline') {
      workspace = 'pipeline';
      activeLab = KINOFORM_LABS[0];
      syncWorkspaceDom();
    } else if (h === '#workbench' || h === '#patcher') {
      workspace = 'patcher';
      syncUi(true);
    } else if (h === '#stage') {
      workspace = 'stage';
      syncUi(false);
    } else if (h === '' || h === '#story' || /^#story-[a-z0-9-]+$/i.test(h)) {
      workspace = 'story';
      syncWorkspaceDom();
      if (/^#story-[a-z0-9-]+$/i.test(h)) {
        const el = document.getElementById(h.slice(1));
        el?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    }
  });
  if (!pipeline) {
    btnBench.disabled = true;
    btnQuickWebcam.disabled = true;
  }
  ensureLoopRunning();
}

void boot();
