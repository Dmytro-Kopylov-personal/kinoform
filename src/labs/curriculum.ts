import blitExternalWgsl from '../shaders/blitExternal.wgsl?raw';
import opticalFlowWgsl from '../shaders/opticalFlow.wgsl?raw';
import warpDepthWgsl from '../shaders/warpDepth.wgsl?raw';
import roiCropWgsl from '../shaders/roiCrop.wgsl?raw';
import feedbackWgsl from '../shaders/feedback.wgsl?raw';
import renderWgsl from '../shaders/render.wgsl?raw';

export type ExtendedNodeKind =
  | 'videoSource'
  | 'opticalFlow'
  | 'depthModel'
  | 'maskModel'
  | 'poseModel'
  | 'detectModel'
  | 'roiCrop'
  | 'feedbackTrail'
  | 'outputStage';

export interface LabStep {
  id: 'lab0' | 'lab1' | 'lab2' | 'lab3' | 'lab4' | 'lab5';
  number: string; // '00'..'05'
  title: string;
  shortTitle: string;
  workspace: 'pipeline' | 'patcher';
  presetId?: string;
  initialViewMode?: string;
  focusNodeKind?: ExtendedNodeKind;
  objective: string;
  experiment: string;
  observe: string;
  nextLabId?: LabStep['id'];
}

export const KINOFORM_LABS: readonly LabStep[] = [
  {
    id: 'lab0',
    number: '00',
    title: 'Browser Video Pipeline',
    shortTitle: 'Video Pipeline',
    workspace: 'pipeline',
    objective:
      'Trace how decoded video traverses the four browser memory domains (Bitstream, HW Surface, GPU VRAM, CPU Heap) across WebCodecs, MediaStreamTrackProcessor, WebRTC Encoded Transform, and GPUExternalTexture.',
    experiment:
      'Step through the pipeline stages in the Browser Video Pipeline view and compare the zero-copy GPU import path against legacy CPU canvas readbacks.',
    observe:
      'GPUExternalTexture binds the hardware decoder surface for a single JS task turn; one compute blit (blitExternal.wgsl) persists it into rgba8unorm VRAM without touching the CPU heap.',
    nextLabId: 'lab1',
  },
  {
    id: 'lab1',
    number: '01',
    title: 'The Hidden Readback Tax',
    shortTitle: 'Readback Tax',
    workspace: 'patcher',
    presetId: 'optical-glass',
    focusNodeKind: 'depthModel',
    objective:
      'Measure the synchronization stall incurred when neural inference pulls frame buffers across the GPU-to-CPU memory boundary.',
    experiment:
      'Load Depth Anything V2 Small on the Depth node, then switch I/O Mode between Worker Isolated, Zero-Copy (Main), and Naive CPU while watching the telemetry bar and graph wires.',
    observe:
      'In Naive CPU, both the incoming Frame → Depth and outgoing Depth I/O wires pulse crimson (CPU READBACK), readbacks/tick jump from 0 to 2, and display p99 frame time spikes as the main thread waits on host synchronization.',
    nextLabId: 'lab2',
  },
  {
    id: 'lab2',
    number: '02',
    title: 'The O(N²) ViT Wall',
    shortTitle: 'O(N²) ViT Wall',
    workspace: 'patcher',
    presetId: 'optical-glass',
    focusNodeKind: 'depthModel',
    objective:
      'Observe quadratic Vision Transformer self-attention scaling on the slow neural lane while the fast WebGPU lane remains decoupled.',
    experiment:
      'On the active Depth Anything V2 node, step input size from 224px up to 518px (14×14 patch grid: 256 → 1,369 tokens, ~28.6× self-attention pairs).',
    observe:
      'Slow-lane inference latency climbs sharply as token count squares, yet the fast GPU render lane stays locked at display refresh rate (60–120 Hz) with zero stutter.',
    nextLabId: 'lab3',
  },
  {
    id: 'lab3',
    number: '03',
    title: 'Time-Travel Pop & Flow Catch-Up',
    shortTitle: 'Flow Catch-Up',
    workspace: 'patcher',
    presetId: 'optical-glass',
    initialViewMode: 'split',
    focusNodeKind: 'opticalFlow',
    objective:
      'Demonstrate how dual-accumulator optical flow catch-up eliminates stale-timestamp depth snapback from asynchronous inference.',
    experiment:
      'In Split Alignment view, click the Flow → Depth.Flow Warp wire and press Del to disconnect it while motion is active, then reconnect Optical Flow.Flow → Depth.Flow Warp.',
    observe:
      'Disconnected, cyan depth contours trail live edges and snap backward on every slow arrival; reconnected, inFlightAccumFlow + sinceAnchorFlow warp the anchor forward in one crisp hop.',
    nextLabId: 'lab4',
  },
  {
    id: 'lab4',
    number: '04',
    title: 'Multi-Model Cascade (YOLO → GPU ROI)',
    shortTitle: 'YOLO → ROI',
    workspace: 'patcher',
    presetId: 'yolo-cascade',
    initialViewMode: 'detect',
    focusNodeKind: 'detectModel',
    objective:
      'Chain YOLOv8n object detection into a pure WGSL GPU region-of-interest cropper (roiCrop.wgsl) with zero CPU canvas slicing.',
    experiment:
      'Load YOLOv8n on the Detect node in Cascade Detect view, click the BoxBuffer and ROI wires to inspect Wire X-Ray, and watch primary target tracking.',
    observe:
      'YOLOv8n publishes up to 8 boxes in a 256 B BoxBuffer; roiCrop.wgsl extracts a live 320×320 VRAM crop into the bottom-left PiP while render.wgsl refracts strictly inside the primary box.',
    nextLabId: 'lab5',
  },
  {
    id: 'lab5',
    number: '05',
    title: 'Full Multi-Field Sandbox',
    shortTitle: 'Full Sandbox',
    workspace: 'patcher',
    presetId: 'full-studio',
    focusNodeKind: 'outputStage',
    objective:
      'Compose Depth, MODNet Matte, MoveNet Pose, Optical Flow, and HDR Feedback Trails (plus optional YOLOv8n Detect + GPU ROI Crop from the palette) in one inspectable WebGPU graph.',
    experiment:
      'Rewire fields across Feedback Trail and Output Stage, click any wire to audit its format, VRAM footprint, and Hz in Wire X-Ray, and copy the URL hash to share the patch.',
    observe:
      'Every slow model operates on its own asynchronous cadence while all fast compute passes and the fullscreen composite remain strictly GPU-resident at display refresh.',
  },
];

export interface NodeTechDoc {
  laneLabel: string;
  memoryDomain: 'BITSTREAM' | 'HW_SURFACE' | 'GPU_VRAM' | 'CPU_HEAP';
  contract: string;
  mechanics: string[];
  wgslFile?: string;
  wgslSource?: string;
}

export const NODE_TECH_DOCS: Record<ExtendedNodeKind, NodeTechDoc> = {
  videoSource: {
    laneLabel: 'SOURCE · 60–120 Hz',
    memoryDomain: 'HW_SURFACE',
    contract: 'GPUExternalTexture / Synth -> rgba8unorm 960×540 (2,074 KB)',
    mechanics: [
      'Live webcam and video elements enter via device.importExternalTexture(), binding the hardware decoder surface with zero CPU copies.',
      'Because GPUExternalTexture expires at the end of the current JS microtask turn, blitExternal.wgsl persists it into a durable rgba8unorm 960×540 VRAM texture.',
      'Synthetic scene mode renders procedurally on GPU and emits an exact analytical Synth Depth field alongside the RGB frame.',
      'All downstream fast passes and async worker snapshots fan out from this single GPU-resident frameTex.',
    ],
    wgslFile: 'src/shaders/blitExternal.wgsl',
    wgslSource: blitExternalWgsl,
  },
  opticalFlow: {
    laneLabel: 'FAST GPU · 60–120 Hz',
    memoryDomain: 'GPU_VRAM',
    contract: 'rgba8unorm 960×540 -> rgba16float 256×144 (295 KB)',
    mechanics: [
      'Builds a 3-level Rec.709 luminance pyramid (256×144 → 128×72 → 64×36) on GPU each display frame.',
      'Runs coarse-to-fine warped residual Lucas-Kanade (5×5 Gaussian window, Tikhonov regularization) across L2 → L1 → L0.',
      'Writes backward-warp UV displacement (du, dv), pixel speed magnitude, and texture confidence into rgba16float VRAM.',
      'Maintains dual flow accumulators (inFlightAccumFlow and sinceAnchorFlow) to align slow neural outputs to the live frame.',
    ],
    wgslFile: 'src/shaders/opticalFlow.wgsl',
    wgslSource: opticalFlowWgsl,
  },
  depthModel: {
    laneLabel: 'SLOW NEURAL · 4–20 Hz (ASYNC)',
    memoryDomain: 'GPU_VRAM',
    contract: 'NCHW [1,3,S,S] -> rgba16float 320×180 (461 KB)',
    mechanics: [
      'Executes Depth Anything V2 Small (ViT-S/14); patch count scales quadratically with input size S ((S/14)² tokens, O(N²) self-attention).',
      'Worker Isolated mode runs ONNX Runtime WebGPU on a dedicated worker GPUDevice to isolate slow dispatches from display pacing.',
      'Zero-Copy (Main) packs directly from frameTex via packDepth.wgsl into a WebGPU tensor; Naive CPU triggers 2 host readbacks per tick.',
      'When Flow Warp is connected, warpDepth.wgsl runs single-hop catchUpAnchor (T → T+k) and edge-preserving projectDepth with zero recursive blur.',
    ],
    wgslFile: 'src/shaders/warpDepth.wgsl',
    wgslSource: warpDepthWgsl,
  },
  maskModel: {
    laneLabel: 'SLOW NEURAL · 5–25 Hz (ASYNC)',
    memoryDomain: 'GPU_VRAM',
    contract: 'MODNet [1,3,M,M] -> rgba16float 320×180 (461 KB)',
    mechanics: [
      'Runs trimap-free MODNet portrait matting inside an isolated Web Worker to infer continuous foreground alpha in [0, 1].',
      'Unpacks worker output into anchorMaskTex via unpackMask.wgsl and optionally projects it forward every display frame with warpDepth.wgsl.',
      'Drives crisp silhouette emitters in feedback.wgsl and Sobel matte boundary rims in render.wgsl without stalling the render thread.',
      'Adjusting mask input size M (256–512px) trades fine hair-edge resolution directly against slow-lane inference latency.',
    ],
    wgslFile: 'src/shaders/warpDepth.wgsl',
    wgslSource: warpDepthWgsl,
  },
  poseModel: {
    laneLabel: 'SLOW NEURAL · 10–30 Hz (ASYNC)',
    memoryDomain: 'GPU_VRAM',
    contract: 'MoveNet [1,1,17,3] -> storage vec4<f32>[17] (0.27 KB)',
    mechanics: [
      'Runs MoveNet SinglePose Lightning (192×192) on an asynchronous worker to localize 17 COCO body keypoints.',
      'Tracks per-joint velocity and uploads (u, v, confidence, speed) into a 272-byte GPU storage buffer (17 × 16 bytes).',
      'Tiny 0.27 KB payload makes GPU storage upload effectively free while feeding both feedback.wgsl orbs and render.wgsl dipole fields.',
      'Confidence thresholding suppresses occluded keypoints so shaders never inject stray singularities.',
    ],
  },
  detectModel: {
    laneLabel: 'SLOW NEURAL · 8–25 Hz (ASYNC)',
    memoryDomain: 'GPU_VRAM',
    contract: 'YOLOv8n [1,3,640,640] -> storage vec4<f32>[16] (256 B)',
    mechanics: [
      'Runs YOLOv8n/YOLO11n object detection asynchronously in a Web Worker with 640×640 letterbox preprocessing and Greedy NMS (8,400 anchors → top 8).',
      'Packs up to 8 detections into a 256-byte BoxBuffer (array<vec4<f32>, 16>: rect [x0,y0,x1,y1] + boxInfo [score,classId,0,0]).',
      'Separates semantic box localization from pixel extraction so downstream GPU shaders read coordinates directly from VRAM.',
      'Feeds roiCrop.wgsl for zero-readback GPU cropping and render.wgsl Mode 10 for selective refraction and corner-bracket telemetry.',
    ],
  },
  roiCrop: {
    laneLabel: 'FAST GPU · 60–120 Hz',
    memoryDomain: 'GPU_VRAM',
    contract: 'frameTex + BoxBuffer (256 B) -> rgba8unorm 320×320 (410 KB)',
    mechanics: [
      'Pure WGSL compute shader that reads primary detection boxes[0] and score boxes[1].x directly from the GPU BoxBuffer.',
      'Samples frameTex with hardware bilinear filtering and writes a stretched 320×320 rgba8unorm ROI crop straight into VRAM.',
      'Eliminates 2D canvas drawImage() / getImageData() roundtrips, establishing a zero-readback multi-model cascade primitive.',
      'Falls back cleanly to a centered crop when no detection exceeds confidence threshold so downstream bindings stay deterministic.',
    ],
    wgslFile: 'src/shaders/roiCrop.wgsl',
    wgslSource: roiCropWgsl,
  },
  feedbackTrail: {
    laneLabel: 'FAST GPU · 60–120 Hz',
    memoryDomain: 'GPU_VRAM',
    contract: 'Ping-pong rgba16float 480×270 (1,037 KB × 2)',
    mechanics: [
      'Uses double-buffered rgba16float ping-pong textures (480×270) to accumulate HDR luminous wakes above 1.0 without banding.',
      'Advects prior trails backward along optical flow plus curl buoyancy drift through a 5-tap velvety diffusion kernel.',
      'Injects spectral pigment along moving foreground edges (MODNet matte or depth fallback) and high-velocity MoveNet pose keypoints.',
      'Swaps ping-pong handles each frame entirely on GPU with configurable exponential decay and zero CPU synchronization.',
    ],
    wgslFile: 'src/shaders/feedback.wgsl',
    wgslSource: feedbackWgsl,
  },
  outputStage: {
    laneLabel: 'DISPLAY SINK · 60–120 Hz',
    memoryDomain: 'GPU_VRAM',
    contract: 'Multi-field BindGroup -> swapchain (fullscreen triangle)',
    mechanics: [
      'Draws a single fullscreen triangle (3 procedural vertices, zero vertex buffers) compositing all wired GPU fields.',
      'Branches strictly on uniform u.viewMode (0..10) and hoists all textureSample() and fwidth() calls into WGSL uniform control flow.',
      'Unifies optical refraction, topographic isolines, kaleidoscope, depth/flow diagnostics, alignment split, trails, pose dipole, matte, and cascade detect.',
      'Presents straight to the WebGPU swapchain surface with zero readbacks on the display path.',
    ],
    wgslFile: 'src/shaders/render.wgsl',
    wgslSource: renderWgsl,
  },
};

export interface WireXRayInfo {
  edgeId: string;
  fromLabel: string;
  toLabel: string;
  portType: string;
  format: string;
  dimensions: string;
  vramKB: number;
  cadenceHz: string;
  transferPath: string;
  isReadback: boolean;
  notes: string;
}

const NODE_DISPLAY_NAMES: Record<ExtendedNodeKind, string> = {
  videoSource: 'Video Source',
  opticalFlow: 'Optical Flow',
  depthModel: 'Depth Anything V2',
  maskModel: 'Foreground Matte',
  poseModel: 'Pose Keypoints',
  detectModel: 'YOLOv8n Detect',
  roiCrop: 'GPU ROI Crop',
  feedbackTrail: 'Feedback Trail',
  outputStage: 'Output Stage',
};

const PORT_DISPLAY_NAMES: Record<string, string> = {
  frame: 'Frame',
  synthDepth: 'Synth Depth',
  flow: 'Flow',
  depth: 'Depth',
  mask: 'Mask',
  pose: 'Pose',
  boxes: 'Boxes',
  roi: 'ROI',
  trails: 'Trails',
};

function formatPortEndpoint(kind: ExtendedNodeKind, portId: string): string {
  const nodeName = NODE_DISPLAY_NAMES[kind];
  let portName = PORT_DISPLAY_NAMES[portId] ?? portId;
  if (portId === 'flow' && (kind === 'depthModel' || kind === 'maskModel')) {
    portName = 'Flow Warp';
  }
  return `${nodeName}.${portName}`;
}

function formatDisplayHz(fps: number): string {
  const safe = Number.isFinite(fps) && fps > 0 ? Math.round(fps) : 60;
  return `${safe} Hz`;
}

function formatSlowHz(ms: number | null, fallbackLabel: string): string {
  if (ms === null || !Number.isFinite(ms) || ms <= 0) {
    return fallbackLabel;
  }
  const hz = 1000 / ms;
  return `${hz.toFixed(1)} Hz (${ms.toFixed(1)} ms)`;
}

export interface BuildWireXRayArgs {
  edgeId: string;
  fromKind: ExtendedNodeKind;
  fromPort: string;
  toKind: ExtendedNodeKind;
  toPort: string;
  portType: string;
  isReadback: boolean;
  displayFps: number;
  slowDepthMs: number | null;
  maskMs: number | null;
  poseMs: number | null;
  detectMs: number | null;
  modelSize: number;
  maskSize: number;
  ioMode: string;
}

export function buildWireXRay(args: BuildWireXRayArgs): WireXRayInfo {
  const {
    edgeId,
    fromKind,
    fromPort,
    toKind,
    toPort,
    portType,
    isReadback,
    displayFps,
    slowDepthMs,
    maskMs,
    poseMs,
    detectMs,
    modelSize,
    maskSize,
    ioMode,
  } = args;

  const fromLabel = formatPortEndpoint(fromKind, fromPort);
  const toLabel = formatPortEndpoint(toKind, toPort);
  const fastHz = `${formatDisplayHz(displayFps)} (Fast GPU)`;

  switch (portType) {
    case 'Texture2D': {
      if (fromKind === 'roiCrop' || fromPort === 'roi') {
        return {
          edgeId,
          fromLabel,
          toLabel,
          portType,
          format: 'rgba8unorm (32 bpp)',
          dimensions: '320×320',
          vramKB: 410,
          cadenceHz: fastHz,
          transferPath: 'VRAM → VRAM (Zero-Copy GPU Compute Crop)',
          isReadback: false,
          notes:
            'roiCrop.wgsl crops primary BoxBuffer[0] directly in VRAM into a 320×320 texture (410 KB) with zero CPU canvas slicing.',
        };
      }

      const patchGrid = Math.max(1, Math.floor(modelSize / 14));
      const patchTokens = patchGrid * patchGrid;

      if (toKind === 'depthModel') {
        if (isReadback || ioMode === 'naive-cpu') {
          return {
            edgeId,
            fromLabel,
            toLabel,
            portType,
            format: 'rgba8unorm (32 bpp) → CPU Float32',
            dimensions: `Source → ${modelSize}×${modelSize}`,
            vramKB: 2074,
            cadenceHz: formatSlowHz(slowDepthMs, 'Slow Lane (Standby)'),
            transferPath: 'VRAM → CPU Heap Readback → ORT Tensor → VRAM',
            isReadback: true,
            notes: `READBACK TAX: Synchronous GPU→CPU copy stalls display pacing (2 readbacks/tick). Input ${modelSize}×${modelSize} expands to ${patchTokens.toLocaleString()} ViT tokens.`,
          };
        }
        if (ioMode === 'zero-copy') {
          return {
            edgeId,
            fromLabel,
            toLabel,
            portType,
            format: 'rgba8unorm → GPUBuffer fp32 NCHW',
            dimensions: `960×540 → [1,3,${modelSize},${modelSize}]`,
            vramKB: 2074,
            cadenceHz: formatSlowHz(slowDepthMs, 'Slow Lane (Standby)'),
            transferPath: 'VRAM → packDepth.wgsl → WebGPU ORT Tensor (Zero-Copy)',
            isReadback: false,
            notes: `Zero-copy compute packing on main GPUDevice (${patchTokens.toLocaleString()} ViT patches); zero CPU readbacks, shares GPU queue with render.`,
          };
        }
        return {
          edgeId,
          fromLabel,
          toLabel,
          portType,
          format: 'rgba8unorm → Transferable ImageBitmap',
          dimensions: `Source → ${modelSize}×${modelSize}`,
          vramKB: 2074,
          cadenceHz: formatSlowHz(slowDepthMs, 'Slow Lane (Standby)'),
          transferPath: 'Source → Transferable ImageBitmap → Worker GPUDevice',
          isReadback: false,
          notes: `Worker-isolated WebGPU inference (${patchTokens.toLocaleString()} ViT patches) decouples slow dispatch latency from main-thread ${formatDisplayHz(displayFps)} pacing.`,
        };
      }

      if (toKind === 'maskModel') {
        return {
          edgeId,
          fromLabel,
          toLabel,
          portType,
          format: 'rgba8unorm → Transferable ImageBitmap',
          dimensions: `Source → ${maskSize}×${maskSize}`,
          vramKB: 2074,
          cadenceHz: formatSlowHz(maskMs, 'Slow Lane (Idle)'),
          transferPath: 'Source → Transferable ImageBitmap → Worker MODNet',
          isReadback: false,
          notes: `Async MODNet portrait matte worker ingests ${maskSize}×${maskSize} frames without blocking fast GPU shaders.`,
        };
      }

      if (toKind === 'poseModel') {
        return {
          edgeId,
          fromLabel,
          toLabel,
          portType,
          format: 'rgba8unorm → Transferable ImageBitmap',
          dimensions: 'Source → 192×192',
          vramKB: 2074,
          cadenceHz: formatSlowHz(poseMs, 'Slow Lane (Idle)'),
          transferPath: 'Source → Transferable ImageBitmap → Worker MoveNet',
          isReadback: false,
          notes: 'Async MoveNet Lightning worker resizes to 192×192 off the main thread and returns 17 COCO keypoints.',
        };
      }

      if (toKind === 'detectModel') {
        return {
          edgeId,
          fromLabel,
          toLabel,
          portType,
          format: 'rgba8unorm → Transferable ImageBitmap',
          dimensions: 'Source → 640×640',
          vramKB: 2074,
          cadenceHz: formatSlowHz(detectMs, 'Slow Lane (Idle)'),
          transferPath: 'Source → Transferable ImageBitmap → Worker YOLOv8n',
          isReadback: false,
          notes: 'Async YOLOv8n worker runs 640×640 letterbox detection (8,400 anchors → Greedy NMS) and publishes a 256 B BoxBuffer to VRAM.',
        };
      }

      return {
        edgeId,
        fromLabel,
        toLabel,
        portType,
        format: 'rgba8unorm (32 bpp)',
        dimensions: '960×540',
        vramKB: 2074,
        cadenceHz: fastHz,
        transferPath: 'VRAM → VRAM (Zero-Copy BindGroup)',
        isReadback: false,
        notes:
          'Persistent frameTex blitted once from GPUExternalTexture (blitExternal.wgsl); sampled directly on GPU with zero CPU copies.',
      };
    }

    case 'VectorField': {
      const isWarpTarget = toKind === 'depthModel' || toKind === 'maskModel';
      return {
        edgeId,
        fromLabel,
        toLabel,
        portType,
        format: 'rgba16float (64 bpp)',
        dimensions: '256×144',
        vramKB: 295,
        cadenceHz: fastHz,
        transferPath: 'VRAM → VRAM (Zero-Copy Compute)',
        isReadback: false,
        notes: isWarpTarget
          ? 'Feeds dual accumulators (inFlightAccumFlow + sinceAnchorFlow) in warpDepth.wgsl to catch up stale neural anchors without time-travel pop.'
          : 'Dense backward UV velocity (du, dv), pixel speed magnitude, and texture confidence from 3-level Lucas-Kanade pyramid.',
      };
    }

    case 'DepthField': {
      if (fromKind === 'videoSource' || fromPort === 'synthDepth') {
        return {
          edgeId,
          fromLabel,
          toLabel,
          portType,
          format: 'rgba16float (64 bpp)',
          dimensions: '960×540 (anchor 320×180)',
          vramKB: 4147,
          cadenceHz: `${formatDisplayHz(displayFps)} write · cadence-sampled`,
          transferPath: 'VRAM → VRAM (Zero-Copy Synth Depth)',
          isReadback: false,
          notes: 'Exact analytical depth written by synth.wgsl at 960×540 (4,147 KB) and downsampled into the 320×180 anchor on cadence ticks—zero neural lag.',
        };
      }

      const slowRate = formatSlowHz(slowDepthMs, 'Standby');
      return {
        edgeId,
        fromLabel,
        toLabel,
        portType,
        format: 'rgba16float (64 bpp)',
        dimensions: '320×180',
        vramKB: 461,
        cadenceHz: `${slowRate} · Projected @ ${formatDisplayHz(displayFps)}`,
        transferPath: isReadback
          ? 'CPU Heap → queue.writeBuffer → unpackDepth.wgsl → VRAM'
          : ioMode === 'zero-copy'
            ? 'VRAM Tensor → depthBounds.wgsl → unpackDepth.wgsl → warpDepth.wgsl'
            : 'Worker Float32Array → queue.writeBuffer → unpackDepth.wgsl → warpDepth.wgsl',
        isReadback,
        notes: isReadback
          ? 'READBACK TAX: Depth tensor was copied back to CPU before GPU re-upload. Switch to Worker Isolated or Zero-Copy.'
          : ioMode === 'zero-copy'
            ? 'GPU min/max normalized depth anchor warped in a single edge-preserving hop every display frame for 120 Hz alignment.'
            : 'Worker-smoothed normalized depth anchor uploaded once per slow tick, then warped on GPU every display frame for 120 Hz alignment.',
      };
    }

    case 'MaskField': {
      const slowRate = formatSlowHz(maskMs, 'Idle');
      return {
        edgeId,
        fromLabel,
        toLabel,
        portType,
        format: 'rgba16float (64 bpp)',
        dimensions: '320×180',
        vramKB: 461,
        cadenceHz: `${slowRate} · Projected @ ${formatDisplayHz(displayFps)}`,
        transferPath: 'Worker Float32Array → queue.writeBuffer → unpackMask.wgsl → VRAM',
        isReadback: false,
        notes: `MODNet (${maskSize}×${maskSize}) continuous alpha matte [0..1] unpacked to VRAM and optionally projected forward via optical flow.`,
      };
    }

    case 'PointBuffer': {
      return {
        edgeId,
        fromLabel,
        toLabel,
        portType,
        format: 'storage<vec4<f32>[17]> (16 B/pt)',
        dimensions: '17 keypoints (272 B)',
        vramKB: 272 / 1024,
        cadenceHz: formatSlowHz(poseMs, 'Idle (Not Loaded)'),
        transferPath: 'Worker Float32Array (272 B) → queue.writeBuffer → GPU Storage',
        isReadback: false,
        notes: '17 COCO keypoints packed as (u, v, score, speed); tiny 272 B transfer directly feeds GPU feedback orbs and dipole fields.',
      };
    }

    case 'BoxBuffer': {
      return {
        edgeId,
        fromLabel,
        toLabel,
        portType,
        format: 'storage<vec4<f32>[16]> (32 B/box)',
        dimensions: '8 boxes max (256 B)',
        vramKB: 0.25,
        cadenceHz: formatSlowHz(detectMs, 'Idle (Not Loaded)'),
        transferPath: 'Worker Float32Array (256 B) → queue.writeBuffer → GPU Storage',
        isReadback: false,
        notes:
          'Up to 8 NMS-filtered YOLOv8n detections ([x0,y0,x1,y1] + [score,classId,0,0]) consumed directly in VRAM by roiCrop.wgsl and render.wgsl.',
      };
    }

    case 'FeedbackField': {
      return {
        edgeId,
        fromLabel,
        toLabel,
        portType,
        format: 'rgba16float (64 bpp, HDR)',
        dimensions: '480×270 (ping-pong)',
        vramKB: 1037,
        cadenceHz: fastHz,
        transferPath: 'VRAM → VRAM (Zero-Copy Ping-Pong Swap)',
        isReadback: false,
        notes:
          'Half-resolution HDR temporal wake (1,037 KB per ping-pong surface) advected every frame by optical flow with 5-tap diffusion.',
      };
    }

    default: {
      return {
        edgeId,
        fromLabel,
        toLabel,
        portType,
        format: 'GPU Resource',
        dimensions: 'Dynamic',
        vramKB: 0,
        cadenceHz: fastHz,
        transferPath: isReadback ? 'VRAM ↔ CPU Heap' : 'VRAM → VRAM (Zero-Copy)',
        isReadback,
        notes: 'Typed GPU field connection.',
      };
    }
  }
}

export const getWireXRaySpec = buildWireXRay;
