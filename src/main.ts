import './style.css';
import { initWebGPU } from './gpu/device';
import { KinoformPipeline } from './gpu/pipeline';
import { DepthEngine } from './ml/depthEngine';
import { VideoSourceManager } from './media/videoSource';
import type { IoMode, PipelineConfig, TelemetrySnapshot, ViewMode } from './types';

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

    // 16.67ms (60fps) reference line
    const y60 = h - (16.67 / 40) * h;
    ctx.strokeStyle = 'rgba(110, 231, 183, 0.28)';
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
  const stage = must<HTMLCanvasElement>('#stage');
  const hud = must<HTMLElement>('#hud');
  const errorBanner = must<HTMLElement>('#error-banner');
  const statusDot = must<HTMLElement>('#status-dot');
  const modelStatus = must<HTMLElement>('#model-status');

  const btnSynth = must<HTMLButtonElement>('#btn-synth');
  const btnWebcam = must<HTMLButtonElement>('#btn-webcam');
  const btnFile = must<HTMLButtonElement>('#btn-file');
  const inputVideo = must<HTMLInputElement>('#input-video');

  const selectModelUrl = must<HTMLSelectElement>('#select-model-url');
  const btnLoadModel = must<HTMLButtonElement>('#btn-load-model');
  const btnLocalOnnx = must<HTMLButtonElement>('#btn-local-onnx');
  const inputOnnx = must<HTMLInputElement>('#input-onnx');

  const rangeCadence = must<HTMLInputElement>('#range-cadence');
  const valCadence = must<HTMLElement>('#val-cadence');
  const selectIoMode = must<HTMLSelectElement>('#select-io-mode');
  const checkWarp = must<HTMLInputElement>('#check-warp');

  const viewButtons = must<HTMLElement>('#view-buttons');
  const rangeIntensity = must<HTMLInputElement>('#range-intensity');
  const valIntensity = must<HTMLElement>('#val-intensity');
  const rangeAdvect = must<HTMLInputElement>('#range-advect');
  const valAdvect = must<HTMLElement>('#val-advect');
  const toggleHudBtn = must<HTMLButtonElement>('#toggle-hud');

  const mFps = must<HTMLElement>('#m-fps');
  const mFast = must<HTMLElement>('#m-fast');
  const mSlow = must<HTMLElement>('#m-slow');
  const mReadbacks = must<HTMLElement>('#m-readbacks');
  const mDrops = must<HTMLElement>('#m-drops');
  const mTimers = must<HTMLElement>('#m-timers');
  const sparkline = new Sparkline(must<HTMLCanvasElement>('#sparkline'));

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
  const source = new VideoSourceManager();
  const pipeline = new KinoformPipeline(gpu, depthEngine, source);

  const config: PipelineConfig = {
    viewMode: 'refract',
    ioMode: 'zero-copy',
    cadence: Number(rangeCadence.value),
    warpEnabled: checkWarp.checked,
    intensity: Number(rangeIntensity.value),
    advectGain: Number(rangeAdvect.value),
  };

  const setActiveSourceBtn = (active: HTMLButtonElement): void => {
    for (const b of [btnSynth, btnWebcam, btnFile]) {
      b.classList.toggle('active', b === active);
    }
  };

  const setViewMode = (mode: ViewMode): void => {
    config.viewMode = mode;
    for (const btn of viewButtons.querySelectorAll<HTMLButtonElement>('button[data-view]')) {
      btn.classList.toggle('active', btn.dataset.view === mode);
    }
  };

  btnSynth.addEventListener('click', () => {
    source.useSynth();
    setActiveSourceBtn(btnSynth);
  });

  btnWebcam.addEventListener('click', async () => {
    try {
      await source.useWebcam();
      setActiveSourceBtn(btnWebcam);
    } catch (err) {
      showError(`Webcam unavailable: ${err instanceof Error ? err.message : String(err)}`);
    }
  });

  btnFile.addEventListener('click', () => inputVideo.click());
  inputVideo.addEventListener('change', async () => {
    const file = inputVideo.files?.[0];
    if (!file) return;
    try {
      await source.useFile(file);
      setActiveSourceBtn(btnFile);
    } catch (err) {
      showError(`Could not load video: ${err instanceof Error ? err.message : String(err)}`);
    }
  });

  // Drag & drop support for both video files and local .onnx models
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', async (e) => {
    e.preventDefault();
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    if (file.name.toLowerCase().endsWith('.onnx')) {
      await loadLocalOnnx(file);
    } else if (file.type.startsWith('video/')) {
      await source.useFile(file);
      setActiveSourceBtn(btnFile);
    }
  });

  const loadLocalOnnx = async (file: File): Promise<void> => {
    btnLoadModel.disabled = true;
    btnLocalOnnx.disabled = true;
    try {
      modelStatus.textContent = `Reading ${file.name}...`;
      const bytes = new Uint8Array(await file.arrayBuffer());
      await depthEngine.loadFromBytes(bytes, (msg) => {
        modelStatus.textContent = msg;
      });
      pipeline.resetStats();
      statusDot.classList.add('live');
    } catch (err) {
      modelStatus.textContent = `Load error: ${err instanceof Error ? err.message : String(err)}`;
    } finally {
      btnLoadModel.disabled = false;
      btnLocalOnnx.disabled = false;
    }
  };

  btnLoadModel.addEventListener('click', async () => {
    btnLoadModel.disabled = true;
    btnLocalOnnx.disabled = true;
    try {
      await depthEngine.loadFromUrl(selectModelUrl.value, (msg) => {
        modelStatus.textContent = msg;
      });
      pipeline.resetStats();
      statusDot.classList.add('live');
    } catch (err) {
      modelStatus.textContent = `Load error: ${err instanceof Error ? err.message : String(err)}`;
    } finally {
      btnLoadModel.disabled = false;
      btnLocalOnnx.disabled = false;
    }
  });

  btnLocalOnnx.addEventListener('click', () => inputOnnx.click());
  inputOnnx.addEventListener('change', async () => {
    const file = inputOnnx.files?.[0];
    if (file) await loadLocalOnnx(file);
  });

  rangeCadence.addEventListener('input', () => {
    config.cadence = Number(rangeCadence.value);
    valCadence.textContent = config.cadence === 1 ? 'Every frame' : `Every ${config.cadence} frames`;
  });

  selectIoMode.addEventListener('change', () => {
    config.ioMode = selectIoMode.value as IoMode;
    pipeline.resetStats();
  });

  checkWarp.addEventListener('change', () => {
    config.warpEnabled = checkWarp.checked;
  });

  rangeIntensity.addEventListener('input', () => {
    config.intensity = Number(rangeIntensity.value);
    valIntensity.textContent = config.intensity.toFixed(2);
  });

  rangeAdvect.addEventListener('input', () => {
    config.advectGain = Number(rangeAdvect.value);
    valAdvect.textContent = config.advectGain.toFixed(2);
  });

  viewButtons.addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-view]');
    if (btn?.dataset.view) {
      setViewMode(btn.dataset.view as ViewMode);
    }
  });

  toggleHudBtn.addEventListener('click', () => hud.classList.toggle('collapsed'));

  const keyViewMap: Record<string, ViewMode> = {
    '1': 'refract',
    '2': 'contours',
    '3': 'kaleido',
    '4': 'depth',
    '5': 'flow',
    '6': 'source',
  };

  window.addEventListener('keydown', (e) => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
    if (e.key === 'h' || e.key === 'H') {
      hud.classList.toggle('collapsed');
    } else if (e.key === ' ') {
      e.preventDefault();
      source.togglePause();
    } else if (keyViewMap[e.key]) {
      setViewMode(keyViewMap[e.key]);
    }
  });

  let lastHudUpdate = 0;
  let maxReadbacksWindow = 0;

  const updateHud = (snap: TelemetrySnapshot, now: number): void => {
    maxReadbacksWindow = Math.max(maxReadbacksWindow, snap.readbacksPerFrame);
    sparkline.push(snap.frameMs, snap.slowTickJustRan);

    if (now - lastHudUpdate < 120) return;
    lastHudUpdate = now;

    mFps.textContent = snap.fps.toFixed(1);
    mFast.textContent =
      snap.fastLaneGpuMs !== null ? `${snap.fastLaneGpuMs.toFixed(2)} ms` : `${snap.frameMs.toFixed(1)} ms`;
    mSlow.textContent = snap.slowLaneMs !== null ? `${snap.slowLaneMs.toFixed(1)} ms` : '-- ms';
    mReadbacks.textContent = String(maxReadbacksWindow);
    mReadbacks.classList.toggle('warn', maxReadbacksWindow > 0);
    mDrops.textContent = String(snap.droppedFrames);
    mDrops.classList.toggle('warn', snap.droppedFrames > 0);
    mTimers.textContent = snap.gpuTimersSupported ? 'GPUQuerySet' : 'CPU wall';
    maxReadbacksWindow = 0;
  };

  const loop = (now: number): void => {
    const snap = pipeline.step(now, config, stage);
    updateHud(snap, now);
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}

void boot();
