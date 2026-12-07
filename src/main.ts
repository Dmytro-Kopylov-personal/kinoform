import './ui/studio.css';
import { initWebGPU } from './gpu/device';
import { KinoformPipeline } from './gpu/pipeline';
import { BenchmarkRecorder, downloadBenchmarkJson, type BenchmarkReport } from './gpu/benchmark';
import { DepthEngine, type DepthModelSize } from './ml/depthEngine';
import { DepthWorkerClient } from './ml/depthWorkerClient';
import { MaskWorkerClient } from './ml/maskWorkerClient';
import { PoseWorkerClient } from './ml/poseWorkerClient';
import { DetectWorkerClient } from './ml/detectWorkerClient';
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
  updateNodeParams,
  type NodeKind,
  type PatchGraph,
} from './graph/schema';
import { PATCH_PRESETS, getPresetById } from './graph/presets';
import { compilePatchGraph, type CompiledPatchPlan } from './graph/compiler';
import { Lab0PipelineView } from './lab0/pipelineView';
import { KINOFORM_LABS, buildWireXRay, type LabStep, type WireXRayInfo } from './labs/curriculum';
import { PatchCanvas, type NodeRuntimeBadge } from './ui/patchCanvas';
import { NodeInspector, type InspectorModelState } from './ui/inspector';
import type { IoMode, SourceKind, TelemetrySnapshot, ViewMode, WorkspaceMode } from './types';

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

    // 16.67ms (60fps) & 8.33ms (120fps) guide lines
    const y60 = h - (16.67 / 40) * h;
    ctx.strokeStyle = 'rgba(110, 231, 183, 0.25)';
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
      ctx.fillStyle = s.ms > 24 ? '#fb7185' : s.slow ? '#fbbf24' : '#38bdf8';
      ctx.fillRect(startX + i * barW, h - barH, barW - 0.5, barH);
    }
  }
}

async function boot(): Promise<void> {
  const appEl = must<HTMLElement>('#app');
  const stage = must<HTMLCanvasElement>('#stage');
  const lab0Layer = must<HTMLElement>('#lab0-layer');
  const patchLayer = must<HTMLElement>('#patch-layer');
  const sidebar = must<HTMLElement>('#studio-sidebar');
  const inspectorRoot = must<HTMLElement>('#inspector-root');
  const kinoformMark = must<HTMLElement>('#kinoform-mark');
  const toastEl = must<HTMLElement>('#toast');
  const errorBanner = must<HTMLElement>('#error-banner');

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
    errorBanner.textContent = msg;
    errorBanner.hidden = false;
  };

  const resizeCanvas = (): void => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    stage.width = Math.max(1, Math.floor(window.innerWidth * dpr));
    stage.height = Math.max(1, Math.floor(window.innerHeight * dpr));
  };
  resizeCanvas();
  window.addEventListener('resize', resizeCanvas);

  let gpu;
  try {
    gpu = await initWebGPU(stage);
  } catch (err) {
    showError(err instanceof Error ? err.message : String(err));
    return;
  }

  const depthEngine = new DepthEngine();
  const workerClient = new DepthWorkerClient();
  const maskClient = new MaskWorkerClient();
  const poseClient = new PoseWorkerClient();
  const detectClient = new DetectWorkerClient();
  const source = new VideoSourceManager();
  const pipeline = new KinoformPipeline(
    gpu,
    depthEngine,
    workerClient,
    maskClient,
    poseClient,
    detectClient,
    source,
  );
  const benchmark = new BenchmarkRecorder();
  let lastReport: BenchmarkReport | null = null;

  // Populate presets dropdown
  for (const preset of PATCH_PRESETS) {
    const opt = document.createElement('option');
    opt.value = preset.id;
    opt.textContent = `Preset: ${preset.label}`;
    selectPreset.appendChild(opt);
  }

  // Build Lab 00..05 pills in topbar
  for (const lab of KINOFORM_LABS) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'lab-pill';
    btn.dataset.labId = lab.id;
    btn.textContent = lab.number;
    btn.title = `Lab ${lab.number}: ${lab.title}`;
    labPillsNav.appendChild(btn);
  }

  const hashGraph = decodeGraphFromHash(window.location.hash);
  let graph: PatchGraph = hashGraph ?? PATCH_PRESETS[0].create();
  let workspace: WorkspaceMode = hashGraph ? 'patcher' : 'pipeline';
  let activeLab: LabStep | null = hashGraph ? null : KINOFORM_LABS[0];
  let missionDismissed = false;

  if (hashGraph) {
    showToast(`Loaded shared patch "${hashGraph.name}"`);
  }

  let selectedNodeId: string | null = graph.nodes.find((n) => n.kind === 'outputStage')?.id ?? null;
  let selectedEdgeId: string | null = null;
  let peekNodeId: string | null = null;
  let plan: CompiledPatchPlan = compilePatchGraph(graph, null);
  let latestSnap: TelemetrySnapshot | null = null;

  const modelState: InspectorModelState = {
    sourceKind: 'synth',
    paused: false,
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
  };

  const getPeekView = (): ViewMode | null => {
    if (!peekNodeId) return null;
    const node = graph.nodes.find((n) => n.id === peekNodeId);
    if (!node) return null;
    return NODE_CATALOG[node.kind].peekView ?? null;
  };

  const updateLiveMark = (): void => {
    const anyLive =
      workerClient.isReady ||
      depthEngine.isReady ||
      maskClient.isReady ||
      poseClient.isReady ||
      detectClient.isReady;
    kinoformMark.classList.toggle('live', anyLive);
  };

  const getCachedDepthBytes = (): Uint8Array | null =>
    workerClient.getCachedModelBytes() ?? depthEngine.getCachedModelBytes();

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

  const syncWorkspaceDom = (): void => {
    const isPipeline = workspace === 'pipeline';
    const isPatcher = workspace === 'patcher';
    const isStage = workspace === 'stage';

    lab0Layer.hidden = !isPipeline;
    lab0View.setVisible(isPipeline);

    patchLayer.classList.toggle('hidden', !isPatcher);
    patchCanvas.setVisible(isPatcher);

    sidebar.hidden = isPipeline || isStage;
    appEl.classList.toggle('stage-only', isStage);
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
  };

  const syncUi = (fit = false): void => {
    const peekView = getPeekView();
    plan = compilePatchGraph(graph, peekView);
    peekPill.hidden = !peekView;
    if (peekView) {
      peekPill.textContent = `PEEK: ${peekView.toUpperCase()}`;
    }

    patchCanvas.render(graph, plan, selectedNodeId, peekNodeId, selectedEdgeId);
    if (fit) {
      patchCanvas.fitView(graph);
    }

    const selectedNode = selectedNodeId ? graph.nodes.find((n) => n.id === selectedNodeId) ?? null : null;
    const wireXRay = buildSelectedWireXRay();
    inspector.render(selectedNode, modelState, Boolean(selectedNode && peekNodeId === selectedNode.id), wireXRay);
    syncWorkspaceDom();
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
  };

  const lab0View = new Lab0PipelineView(lab0Layer, {
    adapter: gpu.adapter,
    onLaunchPatcher: (labId) => {
      enterLab(labId ?? 'lab1');
    },
  });

  const syncSourceMode = async (kind: SourceKind): Promise<void> => {
    try {
      if (kind === 'synth') {
        source.useSynth();
      } else if (kind === 'webcam') {
        await source.useWebcam();
      }
      modelState.sourceKind = source.kind;
      modelState.paused = source.paused;
      btnQuickWebcam.classList.toggle('active', source.kind === 'webcam');
      btnQuickWebcam.textContent = source.kind === 'webcam' ? 'Webcam ON' : 'Webcam';

      const srcNode = graph.nodes.find((n) => n.kind === 'videoSource');
      if (srcNode) {
        graph = updateNodeParams(graph, srcNode.id, { sourceKind: source.kind });
      }
      inspector.updateStatus(modelState);
      syncUi();
    } catch (err) {
      showError(`Source error: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const loadDepthFromUrl = async (url: string): Promise<void> => {
    modelState.depthLoading = true;
    inspector.updateStatus(modelState);
    try {
      const onStatus = (msg: string) => {
        modelState.depthStatus = msg;
        inspector.updateStatus(modelState);
      };
      if (plan.config.ioMode === 'worker-isolated') {
        await workerClient.loadFromUrl(url, onStatus);
      } else {
        await depthEngine.loadFromUrl(url, onStatus);
      }
      modelState.depthReady = true;
      pipeline.resetStats();
      updateLiveMark();
      showToast('Depth Anything V2 loaded');
    } catch (err) {
      modelState.depthStatus = `Error: ${err instanceof Error ? err.message : String(err)}`;
    } finally {
      modelState.depthLoading = false;
      inspector.updateStatus(modelState);
    }
  };

  const loadDepthFromBytes = async (bytes: Uint8Array, label?: string): Promise<void> => {
    modelState.depthLoading = true;
    if (label) modelState.depthStatus = `Loading ${label}...`;
    inspector.updateStatus(modelState);
    try {
      const onStatus = (msg: string) => {
        modelState.depthStatus = msg;
        inspector.updateStatus(modelState);
      };
      if (plan.config.ioMode === 'worker-isolated') {
        await workerClient.loadFromBytes(bytes, onStatus);
      } else {
        await depthEngine.loadFromBytes(bytes, onStatus);
      }
      modelState.depthReady = true;
      pipeline.resetStats();
      updateLiveMark();
    } catch (err) {
      modelState.depthStatus = `Error: ${err instanceof Error ? err.message : String(err)}`;
    } finally {
      modelState.depthLoading = false;
      inspector.updateStatus(modelState);
    }
  };

  const loadMask = async (): Promise<void> => {
    modelState.maskLoading = true;
    inspector.updateStatus(modelState);
    try {
      await maskClient.loadFromUrl(MODNET_URL, (msg) => {
        modelState.maskStatus = msg;
        inspector.updateStatus(modelState);
      });
      modelState.maskReady = true;
      pipeline.resetStats();
      updateLiveMark();
      showToast('MODNet MaskField loaded');
    } catch (err) {
      modelState.maskStatus = `Error: ${err instanceof Error ? err.message : String(err)}`;
    } finally {
      modelState.maskLoading = false;
      inspector.updateStatus(modelState);
    }
  };

  const loadPose = async (): Promise<void> => {
    modelState.poseLoading = true;
    inspector.updateStatus(modelState);
    try {
      await poseClient.loadFromUrl(MOVENET_URL, (msg) => {
        modelState.poseStatus = msg;
        inspector.updateStatus(modelState);
      });
      modelState.poseReady = true;
      pipeline.resetStats();
      updateLiveMark();
      showToast('MoveNet Pose PointBuffer loaded');
    } catch (err) {
      modelState.poseStatus = `Error: ${err instanceof Error ? err.message : String(err)}`;
    } finally {
      modelState.poseLoading = false;
      inspector.updateStatus(modelState);
    }
  };

  const loadDetectUrl = async (url: string): Promise<void> => {
    modelState.detectLoading = true;
    inspector.updateStatus(modelState);
    try {
      await detectClient.loadFromUrl(url, (msg) => {
        modelState.detectStatus = msg;
        inspector.updateStatus(modelState);
      });
      modelState.detectReady = true;
      pipeline.resetStats();
      updateLiveMark();
      showToast('YOLO BoxBuffer detector loaded');
    } catch (err) {
      modelState.detectStatus = `Error: ${err instanceof Error ? err.message : String(err)}`;
    } finally {
      modelState.detectLoading = false;
      inspector.updateStatus(modelState);
    }
  };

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
      graph = connectPorts(graph, fromNode, fromPort, toNode, toPort);
      syncUi();
    },
    onDisconnect: (edgeId) => {
      graph = disconnectEdge(graph, edgeId);
      if (selectedEdgeId === edgeId) selectedEdgeId = null;
      syncUi();
    },
    onAddNode: (kind: NodeKind, x: number, y: number) => {
      const added = addNode(graph, kind, x, y);
      graph = added.graph;
      selectedNodeId = added.node.id;
      selectedEdgeId = null;
      syncUi();
    },
    onRemoveNode: (nodeId) => {
      graph = removeNode(graph, nodeId);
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
      graph = updateNodeParams(graph, nodeId, patch);
      const nextPlan = compilePatchGraph(graph, getPeekView());
      plan = nextPlan;
      patchCanvas.render(graph, plan, selectedNodeId, peekNodeId, selectedEdgeId);

      if (patch.ioMode && patch.ioMode !== prevIoMode) {
        pipeline.resetStats();
        const nextMode = patch.ioMode as IoMode;
        const cached = getCachedDepthBytes();
        if (cached) {
          if (nextMode === 'worker-isolated' && !workerClient.isReady) {
            void loadDepthFromBytes(cached, 'cached model into Worker');
          } else if (nextMode !== 'worker-isolated' && !depthEngine.isReady) {
            void loadDepthFromBytes(cached, 'cached model into Main GPU');
          }
        }
      }
      if (patch.modelSize) {
        pipeline.resetStats();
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
    onDisconnectEdge: (edgeId) => {
      graph = disconnectEdge(graph, edgeId);
      if (selectedEdgeId === edgeId) selectedEdgeId = null;
      syncUi();
    },
  });

  // Topbar workspace & lab navigation
  for (const btn of document.querySelectorAll<HTMLButtonElement>('[data-workspace]')) {
    btn.addEventListener('click', () => {
      const next = btn.dataset.workspace as WorkspaceMode;
      workspace = next;
      if (next === 'pipeline') {
        activeLab = KINOFORM_LABS[0];
      } else if (activeLab?.id === 'lab0') {
        activeLab = KINOFORM_LABS[1];
      }
      syncUi(next === 'patcher');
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
    URL.revokeObjectURL(url);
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
      modelState.sourceKind = 'file';
      modelState.paused = false;
      btnQuickWebcam.classList.remove('active');
      btnQuickWebcam.textContent = 'Webcam';
      inspector.updateStatus(modelState);
      showToast(`Loaded video: ${file.name}`);
    } catch (err) {
      showError(`Could not load video: ${err instanceof Error ? err.message : String(err)}`);
    }
  });

  inputOnnx.addEventListener('change', async () => {
    const file = inputOnnx.files?.[0];
    if (!file) return;
    const bytes = new Uint8Array(await file.arrayBuffer());
    await loadDepthFromBytes(bytes, file.name);
  });

  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', async (e) => {
    e.preventDefault();
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    const name = file.name.toLowerCase();
    if (name.endsWith('.onnx')) {
      const bytes = new Uint8Array(await file.arrayBuffer());
      await loadDepthFromBytes(bytes, file.name);
    } else if (name.endsWith('.json')) {
      try {
        graph = deserializeGraph(await file.text());
        workspace = 'patcher';
        peekNodeId = null;
        selectedEdgeId = null;
        syncUi(true);
        showToast(`Loaded patch "${graph.name}"`);
      } catch (err) {
        showError(`Invalid patch JSON: ${err instanceof Error ? err.message : String(err)}`);
      }
    } else if (file.type.startsWith('video/')) {
      await source.useFile(file);
      modelState.sourceKind = 'file';
      inspector.updateStatus(modelState);
      showToast(`Loaded video: ${file.name}`);
    }
  });

  btnBench.addEventListener('click', () => {
    if (benchmark.isRecording) return;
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
      maskActive: plan.useMask && maskClient.isReady,
      poseActive: plan.usePose && poseClient.isReady,
      detectActive: plan.useDetect && detectClient.isReady,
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
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
    if (e.key === 'Tab') {
      e.preventDefault();
      workspace = workspace === 'stage' ? 'patcher' : 'stage';
      syncUi(workspace === 'patcher');
    } else if (e.key === 'h' || e.key === 'H') {
      sidebar.classList.toggle('collapsed');
    } else if (e.key === ' ') {
      e.preventDefault();
      modelState.paused = source.togglePause();
      inspector.updateStatus(modelState);
    } else if (e.key === 'Escape' && (peekNodeId || selectedEdgeId)) {
      peekNodeId = null;
      selectedEdgeId = null;
      syncUi();
    } else if (keyViewMap[e.key] && workspace !== 'pipeline') {
      peekNodeId = null;
      const outNode = graph.nodes.find((n) => n.kind === 'outputStage');
      if (outNode) {
        graph = updateNodeParams(graph, outNode.id, { viewMode: keyViewMap[e.key] });
        syncUi();
      }
    }
  });

  // Initial sync
  syncUi(true);

  let lastHudUpdate = 0;
  let maxReadbacksWindow = 0;
  let lastForcedNotified: DepthModelSize | null = null;

  const buildNodeBadges = (snap: TelemetrySnapshot): Record<string, NodeRuntimeBadge> => {
    const badges: Record<string, NodeRuntimeBadge> = {};
    for (const node of graph.nodes) {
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
        case 'outputStage':
          badges[node.id] = {
            text: `${snap.fps.toFixed(0)} fps`,
            state: snap.droppedFrames > 0 ? 'warn' : 'fast',
          };
          break;
      }
    }
    return badges;
  };

  const updateHud = (snap: TelemetrySnapshot, now: number): void => {
    latestSnap = snap;
    maxReadbacksWindow = Math.max(maxReadbacksWindow, snap.readbacksPerFrame);
    sparkline.push(snap.dtMs, snap.slowTickJustRan);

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

  const loop = (now: number): void => {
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
    });
    updateHud(snap, now);
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}

void boot();
