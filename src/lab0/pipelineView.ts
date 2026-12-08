import {
  probeBrowserCapabilities,
  type BrowserVideoCapabilities,
  type CodecSupportRow,
} from './browserProbe';
import {
  MEMORY_DOMAIN_META,
  PIPELINE_EDGES,
  PIPELINE_STAGES,
  PIPELINE_TRACKS,
  computeBandwidthMetrics,
  type MemoryDomain,
  type PipelineStageSpec,
  type PipelineTrackId,
} from './pipelineCatalog';

export interface Lab0PipelineViewOptions {
  onLaunchPatcher: (labId?: string) => void;
  adapter?: GPUAdapter | null;
}

interface ResolutionPreset {
  readonly id: '720p' | '1080p' | '4k';
  readonly label: string;
  readonly width: number;
  readonly height: number;
}

const RESOLUTION_PRESETS: readonly ResolutionPreset[] = [
  { id: '720p', label: '720p', width: 1280, height: 720 },
  { id: '1080p', label: '1080p', width: 1920, height: 1080 },
  { id: '4k', label: '4K', width: 3840, height: 2160 },
];

const FPS_PRESETS: readonly number[] = [30, 60, 120];

const COLUMN_HEADERS: readonly { index: string; label: string; domainTag: string }[] = [
  { index: '01', label: 'INGEST', domainTag: 'Sources & Demux' },
  { index: '02', label: 'CODEC / WIRE', domainTag: 'Bitstream & Decode' },
  { index: '03', label: 'FRAME SURFACE', domainTag: 'Hardware YUV Surface' },
  { index: '04', label: 'GPU / CPU', domainTag: 'WebGPU VRAM vs CPU Trap' },
  { index: '05', label: 'PRESENT / OUT', domainTag: 'Display & Encode' },
];

const DOMAIN_ORDER: readonly MemoryDomain[] = ['BITSTREAM', 'HW_SURFACE', 'GPU_VRAM', 'CPU_HEAP'];

const SVG_NS = 'http://www.w3.org/2000/svg';

let instanceCounter = 0;

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function formatBandwidth(mbs: number): string {
  if (mbs >= 1000) {
    return `${(mbs / 1000).toFixed(2)} GB/s`;
  }
  return `${mbs.toFixed(1)} MB/s`;
}

function shortCodecLabel(name: string): string {
  if (name.startsWith('H.264')) return 'H.264';
  if (name.startsWith('VP9')) return 'VP9';
  if (name.startsWith('AV1')) return 'AV1';
  if (name.startsWith('HEVC')) return 'HEVC';
  return name;
}

function codecStateClass(val: boolean | null): string {
  if (val === true) return 'is-ok';
  if (val === false) return 'is-no';
  return 'is-na';
}

function codecStateText(val: boolean | null): string {
  if (val === true) return 'HW';
  if (val === false) return 'NO';
  return 'N/A';
}

export class Lab0PipelineView {
  private readonly container: HTMLElement;
  private readonly onLaunchPatcher: (labId?: string) => void;
  private readonly instanceId: number;

  private readonly shellEl: HTMLElement;
  private readonly tracksBarEl: HTMLElement;
  private readonly trackDescEl: HTMLElement;
  private readonly probeStripEl: HTMLElement;
  private readonly schematicEl: HTMLElement;
  private readonly gridEl: HTMLElement;
  private readonly edgesSvgEl: SVGSVGElement;
  private readonly labelsSvgEl: SVGSVGElement;
  private readonly domainButtons = new Map<MemoryDomain, HTMLButtonElement>();
  private readonly calcEl: HTMLElement;
  private readonly specEl: HTMLElement;

  private readonly stageButtons = new Map<string, HTMLButtonElement>();
  private readonly stageMap = new Map<string, PipelineStageSpec>();

  private activeTrack: PipelineTrackId = 'all';
  private activeDomain: MemoryDomain | null = null;
  private selectedStageId = 'video-frame';
  private selectedResId: ResolutionPreset['id'] = '1080p';
  private selectedFps = 60;

  private resizeObserver: ResizeObserver | null = null;
  private edgeRafId: number | null = null;
  private copyResetTimer: number | null = null;
  private destroyed = false;

  constructor(container: HTMLElement, options: Lab0PipelineViewOptions) {
    this.container = container;
    this.onLaunchPatcher = options.onLaunchPatcher;
    this.instanceId = ++instanceCounter;

    for (const stage of PIPELINE_STAGES) {
      this.stageMap.set(stage.id, stage);
    }

    this.container.innerHTML = '';

    this.shellEl = document.createElement('section');
    this.shellEl.className = 'lab0-shell';
    this.shellEl.setAttribute('aria-label', 'Lab 0 Browser Video Pipeline Reference');

    // 1. Header bar
    const headerEl = document.createElement('header');
    headerEl.className = 'lab0-header';

    const headerTopEl = document.createElement('div');
    headerTopEl.className = 'lab0-header-top';

    const titleGroupEl = document.createElement('div');
    titleGroupEl.className = 'lab0-title-group';

    const titleEl = document.createElement('h2');
    titleEl.className = 'lab0-title';
    titleEl.textContent = '00 · BROWSER VIDEO PIPELINE ARCHITECTURE';

    const subtitleEl = document.createElement('p');
    subtitleEl.className = 'lab0-subtitle';
    subtitleEl.textContent =
      'Memory domains, zero-copy GPU lifetimes, WebCodecs backpressure, and hardware codec paths from container to display.';

    titleGroupEl.append(titleEl, subtitleEl);

    const launchBtn = document.createElement('button');
    launchBtn.type = 'button';
    launchBtn.className = 'lab0-launch-btn';
    launchBtn.textContent = 'Open Live Patcher (Lab 1) →';
    launchBtn.addEventListener('click', () => {
      this.onLaunchPatcher('lab1');
    });

    headerTopEl.append(titleGroupEl, launchBtn);

    const tracksRowEl = document.createElement('div');
    tracksRowEl.className = 'lab0-tracks-row';

    this.tracksBarEl = document.createElement('div');
    this.tracksBarEl.className = 'lab0-tracks';
    this.tracksBarEl.setAttribute('role', 'tablist');
    this.tracksBarEl.setAttribute('aria-label', 'Pipeline tracks');

    this.trackDescEl = document.createElement('div');
    this.trackDescEl.className = 'lab0-track-desc';

    tracksRowEl.append(this.tracksBarEl, this.trackDescEl);
    headerEl.append(headerTopEl, tracksRowEl);

    // 2. Live Hardware & Codec Audit Strip
    this.probeStripEl = document.createElement('div');
    this.probeStripEl.className = 'lab0-probe-strip';
    this.probeStripEl.setAttribute('aria-live', 'polite');
    this.probeStripEl.innerHTML =
      '<div class="lab0-probe-loading">PROBING HARDWARE CODECS &amp; WEBGPU CAPABILITIES...</div>';

    // 3. Main 2-column body
    const bodyEl = document.createElement('div');
    bodyEl.className = 'lab0-body';

    // Left column: schematic + calculator
    const leftEl = document.createElement('div');
    leftEl.className = 'lab0-left';

    const schematicWrapEl = document.createElement('div');
    schematicWrapEl.className = 'lab0-schematic-wrap';

    // Domain legend strip (interactive memory-domain filter)
    const domainLegendEl = document.createElement('div');
    domainLegendEl.className = 'lab0-domain-legend';
    const legendLabel = document.createElement('span');
    legendLabel.className = 'lab0-domain-legend-label';
    legendLabel.textContent = 'MEMORY DOMAINS';
    domainLegendEl.appendChild(legendLabel);

    for (const domain of DOMAIN_ORDER) {
      const meta = MEMORY_DOMAIN_META[domain];
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'lab0-domain-chip';
      chip.dataset.domain = domain;
      chip.title = `${meta.summary} (click to filter)`;
      chip.style.setProperty('--domain-color', meta.color);
      chip.innerHTML = `<span class="lab0-domain-swatch"></span><span class="lab0-domain-name">${escapeHtml(meta.label)}</span>`;
      chip.addEventListener('click', () => {
        this.activeDomain = this.activeDomain === domain ? null : domain;
        this.applyTrackFilter();
        this.scheduleEdgeRender();
      });
      this.domainButtons.set(domain, chip);
      domainLegendEl.appendChild(chip);
    }

    // 5 Column headers
    const colHeadersEl = document.createElement('div');
    colHeadersEl.className = 'lab0-col-headers';
    for (const col of COLUMN_HEADERS) {
      const colEl = document.createElement('div');
      colEl.className = 'lab0-col-header';
      colEl.innerHTML = `<span class="lab0-col-idx">${col.index}</span><span class="lab0-col-label">${escapeHtml(col.label)}</span>`;
      colEl.title = col.domainTag;
      colHeadersEl.appendChild(colEl);
    }

    // Interactive schematic canvas (SVG edges + 5x4 grid + top SVG edge labels)
    this.schematicEl = document.createElement('div');
    this.schematicEl.className = 'lab0-schematic';

    this.edgesSvgEl = document.createElementNS(SVG_NS, 'svg');
    this.edgesSvgEl.classList.add('lab0-edges-svg');
    this.edgesSvgEl.setAttribute('aria-hidden', 'true');

    this.gridEl = document.createElement('div');
    this.gridEl.className = 'lab0-schematic-grid';

    this.labelsSvgEl = document.createElementNS(SVG_NS, 'svg');
    this.labelsSvgEl.classList.add('lab0-edge-labels-svg');
    this.labelsSvgEl.setAttribute('aria-hidden', 'true');

    this.schematicEl.append(this.edgesSvgEl, this.gridEl, this.labelsSvgEl);
    schematicWrapEl.append(domainLegendEl, colHeadersEl, this.schematicEl);

    // Bandwidth calculator
    this.calcEl = document.createElement('section');
    this.calcEl.className = 'lab0-calc';
    this.calcEl.setAttribute('aria-label', 'Bus Bandwidth and Frame Budget Calculator');

    leftEl.append(schematicWrapEl, this.calcEl);

    // Right column: Technical Spec Sheet
    this.specEl = document.createElement('aside');
    this.specEl.className = 'lab0-spec';
    this.specEl.setAttribute('aria-label', 'Selected Pipeline Stage Specification');

    bodyEl.append(leftEl, this.specEl);
    const colophonEl = document.createElement('footer');
    colophonEl.className = 'lab0-colophon';
    colophonEl.textContent =
      'KINOFORM · PHASE-ONLY DIFFRACTIVE OPTICAL ELEMENT (LESEM, HIRSCH & JORDAN, IBM 1969) — SHAPING LIGHT VIA PHASE, NOT AMPLITUDE.';

    this.shellEl.append(headerEl, this.probeStripEl, bodyEl, colophonEl);
    this.container.appendChild(this.shellEl);

    this.buildTrackPills();
    this.buildStageCards();
    this.renderCalculator();
    this.applyTrackFilter();
    this.selectStage(this.selectedStageId);

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => {
        this.scheduleEdgeRender();
      });
      this.resizeObserver.observe(this.schematicEl);
    }

    this.scheduleEdgeRender();

    void probeBrowserCapabilities(options.adapter ?? null)
      .then((caps) => {
        if (this.destroyed) return;
        this.renderProbeStrip(caps);
        this.scheduleEdgeRender();
      })
      .catch((err) => {
        if (this.destroyed) return;
        console.warn('[Kinoform Lab0] Browser capability probe failed:', err);
      });
  }

  public setVisible(visible: boolean): void {
    if (this.destroyed) return;
    this.shellEl.hidden = !visible;
    this.shellEl.classList.toggle('is-hidden', !visible);
    if (visible) {
      this.scheduleEdgeRender();
    }
  }

  public selectStage(stageId: string): void {
    if (this.destroyed) return;
    const stage = this.stageMap.get(stageId);
    if (!stage) return;

    this.selectedStageId = stage.id;

    for (const [id, btn] of this.stageButtons) {
      const isSelected = id === this.selectedStageId;
      btn.classList.toggle('is-selected', isSelected);
      btn.setAttribute('aria-pressed', String(isSelected));
    }

    this.renderSpecSheet(stage);
    this.scheduleEdgeRender();
  }

  public destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;

    if (this.resizeObserver) {
      this.resizeObserver.disconnect();
      this.resizeObserver = null;
    }
    if (this.edgeRafId !== null) {
      cancelAnimationFrame(this.edgeRafId);
      this.edgeRafId = null;
    }
    if (this.copyResetTimer !== null) {
      window.clearTimeout(this.copyResetTimer);
      this.copyResetTimer = null;
    }

    this.stageButtons.clear();
    this.domainButtons.clear();
    this.container.innerHTML = '';
  }

  private buildTrackPills(): void {
    this.tracksBarEl.innerHTML = '';
    for (const track of PIPELINE_TRACKS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'lab0-track-pill';
      btn.setAttribute('role', 'tab');
      btn.dataset.trackId = track.id;
      btn.textContent = track.label;
      btn.addEventListener('click', () => {
        this.setActiveTrack(track.id);
      });
      this.tracksBarEl.appendChild(btn);
    }
  }

  private setActiveTrack(trackId: PipelineTrackId): void {
    this.activeTrack = trackId;
    this.applyTrackFilter();

    const activeTrackDef = PIPELINE_TRACKS.find((t) => t.id === trackId);
    if (
      activeTrackDef &&
      trackId !== 'all' &&
      !activeTrackDef.stageIds.includes(this.selectedStageId) &&
      activeTrackDef.stageIds.length > 0
    ) {
      this.selectStage(activeTrackDef.stageIds[0]);
      return;
    }

    this.scheduleEdgeRender();
  }

  private applyTrackFilter(): void {
    const activeTrackDef =
      PIPELINE_TRACKS.find((t) => t.id === this.activeTrack) ?? PIPELINE_TRACKS[0];
    const activeSet = new Set(activeTrackDef.stageIds);

    const pills = this.tracksBarEl.querySelectorAll<HTMLButtonElement>('.lab0-track-pill');
    for (const pill of pills) {
      const isActive = pill.dataset.trackId === this.activeTrack;
      pill.classList.toggle('is-active', isActive);
      pill.setAttribute('aria-selected', String(isActive));
    }

    this.trackDescEl.textContent = activeTrackDef.summary;

    for (const [domain, chip] of this.domainButtons) {
      const isActive = this.activeDomain === domain;
      chip.classList.toggle('is-active', isActive);
      chip.setAttribute('aria-pressed', String(isActive));
    }

    for (const [id, btn] of this.stageButtons) {
      const stage = this.stageMap.get(id);
      const inTrack = this.activeTrack === 'all' || activeSet.has(id);
      const inDomain = this.activeDomain === null || stage?.domain === this.activeDomain;
      btn.classList.toggle('is-dimmed', !(inTrack && inDomain));
    }
  }

  private buildStageCards(): void {
    this.gridEl.innerHTML = '';
    this.stageButtons.clear();

    for (const stage of PIPELINE_STAGES) {
      const domainMeta = MEMORY_DOMAIN_META[stage.domain];
      const isTrap = stage.id === 'canvas2d-trap' || stage.domain === 'CPU_HEAP';

      const card = document.createElement('button');
      card.type = 'button';
      card.className = isTrap ? 'lab0-stage is-trap' : 'lab0-stage';
      card.dataset.stageId = stage.id;
      card.dataset.domain = stage.domain;
      card.style.gridColumn = String(stage.col + 1);
      card.style.gridRow = String(stage.row + 1);
      card.style.setProperty('--domain-color', domainMeta.color);

      card.innerHTML = `
        <div class="lab0-stage-head">
          <span class="lab0-stage-domain">${escapeHtml(domainMeta.short)}</span>
          <span class="lab0-stage-thread">${escapeHtml(stage.thread)}</span>
        </div>
        <div class="lab0-stage-title">${escapeHtml(stage.title)}</div>
        <div class="lab0-stage-sub">${escapeHtml(stage.subtitle)}</div>
        <div class="lab0-stage-api">${escapeHtml(stage.api)}</div>
      `;

      card.addEventListener('click', () => {
        this.selectStage(stage.id);
      });

      this.gridEl.appendChild(card);
      this.stageButtons.set(stage.id, card);
    }
  }

  private renderProbeStrip(caps: BrowserVideoCapabilities): void {
    const codecHtml = caps.codecs
      .map((row: CodecSupportRow) => {
        const label = shortCodecLabel(row.name);
        return `
          <span class="lab0-probe-codec" title="${escapeHtml(`${row.name} (${row.codecString})`)}">
            <span class="lab0-probe-k">${escapeHtml(label)}</span>
            <span class="lab0-probe-v ${codecStateClass(row.hwDecode)}">D:${codecStateText(row.hwDecode)}</span>
            <span class="lab0-probe-v ${codecStateClass(row.hwEncode)}">E:${codecStateText(row.hwEncode)}</span>
          </span>
        `;
      })
      .join('');

    const webCodecsStatus =
      caps.webCodecsDecode && caps.webCodecsEncode
        ? { text: 'DEC+ENC', cls: 'is-ok' }
        : caps.webCodecsDecode
          ? { text: 'DEC ONLY', cls: 'is-na' }
          : { text: 'NO', cls: 'is-no' };

    const storageText =
      caps.maxStorageBindingMB !== null ? `${caps.maxStorageBindingMB} MB` : 'N/A';

    const isSafari = /Safari/i.test(caps.userAgentShort) && !/Chrome|Edge|Firefox/i.test(caps.userAgentShort);
    const trackProcCls = caps.mediaStreamTrackProcessor ? 'is-ok' : isSafari ? 'is-na' : 'is-no';
    const trackProcText = caps.mediaStreamTrackProcessor ? 'YES' : isSafari ? 'WORKER' : 'NO';

    this.probeStripEl.innerHTML = `
      <div class="lab0-probe-group">
        <span class="lab0-probe-label">LIVE AUDIT</span>
        <span class="lab0-probe-item">
          <span class="lab0-probe-k">UA</span>
          <span class="lab0-probe-v">${escapeHtml(caps.userAgentShort)}</span>
        </span>
        <span class="lab0-probe-item">
          <span class="lab0-probe-k">WEBGPU</span>
          <span class="lab0-probe-v ${caps.webgpu ? 'is-ok' : 'is-no'}" title="${escapeHtml(caps.adapterLabel)}">${escapeHtml(caps.webgpu ? caps.adapterLabel : 'UNAVAILABLE')}</span>
        </span>
        <span class="lab0-probe-item">
          <span class="lab0-probe-k">TS-QUERY</span>
          <span class="lab0-probe-v ${caps.timestampQuery ? 'is-ok' : 'is-no'}">${caps.timestampQuery ? 'YES' : 'NO'}</span>
        </span>
        <span class="lab0-probe-item">
          <span class="lab0-probe-k">F16</span>
          <span class="lab0-probe-v ${caps.shaderF16 ? 'is-ok' : 'is-no'}">${caps.shaderF16 ? 'YES' : 'NO'}</span>
        </span>
        <span class="lab0-probe-item">
          <span class="lab0-probe-k">STORAGE</span>
          <span class="lab0-probe-v">${escapeHtml(storageText)}</span>
        </span>
      </div>
      <div class="lab0-probe-group">
        <span class="lab0-probe-label">APIS</span>
        <span class="lab0-probe-item">
          <span class="lab0-probe-k">WEBCODECS</span>
          <span class="lab0-probe-v ${webCodecsStatus.cls}">${webCodecsStatus.text}</span>
        </span>
        <span class="lab0-probe-item">
          <span class="lab0-probe-k">ENC XFORM</span>
          <span class="lab0-probe-v ${caps.webrtcEncodedTransform ? 'is-ok' : 'is-no'}">${caps.webrtcEncodedTransform ? 'YES' : 'NO'}</span>
        </span>
        <span class="lab0-probe-item" title="${isSafari && !caps.mediaStreamTrackProcessor ? 'Safari 18+ exposes MediaStreamTrackProcessor inside Dedicated Workers only' : 'MediaStreamTrackProcessor'}">
          <span class="lab0-probe-k">TRACK PROC</span>
          <span class="lab0-probe-v ${trackProcCls}">${trackProcText}</span>
        </span>
        <span class="lab0-probe-item">
          <span class="lab0-probe-k">COOP/COEP</span>
          <span class="lab0-probe-v ${caps.crossOriginIsolated ? 'is-ok' : 'is-na'}">${caps.crossOriginIsolated ? 'ISOLATED' : 'OFF'}</span>
        </span>
        <span class="lab0-probe-item">
          <span class="lab0-probe-k">OPFS</span>
          <span class="lab0-probe-v ${caps.opfs ? 'is-ok' : 'is-no'}">${caps.opfs ? 'YES' : 'NO'}</span>
        </span>
      </div>
      <div class="lab0-probe-group">
        <span class="lab0-probe-label">HW CODECS (1080p)</span>
        ${codecHtml}
      </div>
    `;
  }

  private renderCalculator(): void {
    const preset =
      RESOLUTION_PRESETS.find((r) => r.id === this.selectedResId) ?? RESOLUTION_PRESETS[1];
    const metrics = computeBandwidthMetrics(preset.width, preset.height, this.selectedFps);
    const maxRate = Math.max(metrics.fp32TensorMBs, 1);

    const rows: readonly {
      label: string;
      note: string;
      rateMBs: number;
      domain: MemoryDomain;
    }[] = [
      {
        label: 'GPUExternalTexture (Zero-Copy)',
        note: 'OS handle bind, 0 B CPU copy',
        rateMBs: metrics.zeroCopyMBs,
        domain: 'GPU_VRAM',
      },
      {
        label: 'NV12 YUV 4:2:0 Surface',
        note: '1.5 B/px HW decode plane',
        rateMBs: metrics.nv12MBs,
        domain: 'HW_SURFACE',
      },
      {
        label: 'Canvas2D getImageData (RGBA8)',
        note: '4 B/px GPU→CPU sync stall',
        rateMBs: metrics.rgbaReadbackMBs,
        domain: 'CPU_HEAP',
      },
      {
        label: 'Full-Res FP32 RGB Tensor',
        note: '12 B/px (downsample on GPU first)',
        rateMBs: metrics.fp32TensorMBs,
        domain: 'BITSTREAM',
      },
    ];

    const resButtonsHtml = RESOLUTION_PRESETS.map(
      (r) =>
        `<button type="button" class="lab0-calc-btn${r.id === this.selectedResId ? ' is-active' : ''}" data-res="${r.id}">${r.label}</button>`,
    ).join('');

    const fpsButtonsHtml = FPS_PRESETS.map(
      (fps) =>
        `<button type="button" class="lab0-calc-btn${fps === this.selectedFps ? ' is-active' : ''}" data-fps="${fps}">${fps} fps</button>`,
    ).join('');

    const barsHtml = rows
      .map((row) => {
        const pct = row.rateMBs <= 0 ? 1.5 : Math.max(3, Math.min(100, (row.rateMBs / maxRate) * 100));
        const color = MEMORY_DOMAIN_META[row.domain].color;
        return `
          <div class="lab0-calc-row" data-domain="${row.domain}">
            <div class="lab0-calc-row-meta">
              <span class="lab0-calc-row-label">${escapeHtml(row.label)}</span>
              <span class="lab0-calc-row-note">${escapeHtml(row.note)}</span>
              <span class="lab0-calc-row-val" style="color:${color}">${escapeHtml(formatBandwidth(row.rateMBs))}</span>
            </div>
            <div class="lab0-calc-track">
              <div class="lab0-calc-fill" style="width:${pct.toFixed(1)}%;background:${color}"></div>
            </div>
          </div>
        `;
      })
      .join('');

    this.calcEl.innerHTML = `
      <div class="lab0-calc-head">
        <div class="lab0-calc-title-wrap">
          <span class="lab0-calc-title">BUS BANDWIDTH &amp; FRAME BUDGET</span>
          <span class="lab0-calc-sub">${escapeHtml(metrics.resolution)} @ ${metrics.fps} Hz</span>
        </div>
        <div class="lab0-calc-controls">
          <div class="lab0-calc-group" role="group" aria-label="Resolution">${resButtonsHtml}</div>
          <div class="lab0-calc-group" role="group" aria-label="Frame rate">${fpsButtonsHtml}</div>
        </div>
      </div>
      <div class="lab0-calc-kpis">
        <div class="lab0-calc-kpi">
          <span class="lab0-calc-kpi-k">FRAME BUDGET</span>
          <span class="lab0-calc-kpi-v">${metrics.frameBudgetMs.toFixed(2)} ms</span>
        </div>
        <div class="lab0-calc-kpi">
          <span class="lab0-calc-kpi-k">RGBA8 / FRAME</span>
          <span class="lab0-calc-kpi-v">${metrics.rgbaMBPerFrame.toFixed(2)} MB</span>
        </div>
        <div class="lab0-calc-kpi">
          <span class="lab0-calc-kpi-k">GETIMAGEDATA BUS</span>
          <span class="lab0-calc-kpi-v is-warn">${escapeHtml(formatBandwidth(metrics.rgbaReadbackMBs))}</span>
        </div>
      </div>
      <div class="lab0-calc-bars">${barsHtml}</div>
    `;

    const resBtns = this.calcEl.querySelectorAll<HTMLButtonElement>('[data-res]');
    for (const btn of resBtns) {
      btn.addEventListener('click', () => {
        const res = btn.dataset.res as ResolutionPreset['id'] | undefined;
        if (res && res !== this.selectedResId) {
          this.selectedResId = res;
          this.renderCalculator();
        }
      });
    }

    const fpsBtns = this.calcEl.querySelectorAll<HTMLButtonElement>('[data-fps]');
    for (const btn of fpsBtns) {
      btn.addEventListener('click', () => {
        const fps = Number(btn.dataset.fps);
        if (Number.isFinite(fps) && fps !== this.selectedFps) {
          this.selectedFps = fps;
          this.renderCalculator();
        }
      });
    }
  }

  private renderSpecSheet(stage: PipelineStageSpec): void {
    const stageIdx = PIPELINE_STAGES.findIndex((s) => s.id === stage.id) + 1;
    const domainMeta = MEMORY_DOMAIN_META[stage.domain];
    const isTrap = stage.thread === 'Main Thread Trap' || stage.domain === 'CPU_HEAP';

    const gotchasHtml = stage.gotchas
      .map((item) => `<li>${escapeHtml(item)}</li>`)
      .join('');

    const docsHtml = stage.docs
      .map(
        (doc) =>
          `<a class="lab0-doc-link" href="${escapeHtml(doc.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(doc.label)} ↗</a>`,
      )
      .join('');

    this.specEl.innerHTML = `
      <div class="lab0-spec-head">
        <div class="lab0-spec-eyebrow">STAGE ${String(stageIdx).padStart(2, '0')} / ${String(PIPELINE_STAGES.length).padStart(2, '0')} · ${escapeHtml(stage.id.toUpperCase())}</div>
        <h3 class="lab0-spec-title">${escapeHtml(stage.title)}</h3>
        <div class="lab0-spec-subtitle">${escapeHtml(stage.subtitle)}</div>
        <div class="lab0-spec-badges">
          <span class="lab0-badge-domain" data-domain="${stage.domain}" style="--domain-color:${domainMeta.color}">${escapeHtml(domainMeta.label)}</span>
          <span class="lab0-badge-api">${escapeHtml(stage.api)}</span>
          <span class="lab0-badge-thread${isTrap ? ' is-trap' : ''}">${escapeHtml(stage.thread)}</span>
        </div>
      </div>

      <div class="lab0-spec-section">
        <div class="lab0-spec-label">ARCHITECTURE</div>
        <p class="lab0-spec-summary">${escapeHtml(stage.summary)}</p>
      </div>

      <div class="lab0-spec-section">
        <div class="lab0-spec-label">BROWSER SUPPORT</div>
        <table class="lab0-support-table">
          <thead>
            <tr>
              <th>Chrome</th>
              <th>Safari</th>
              <th>Firefox</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>${escapeHtml(stage.support.chrome)}</td>
              <td>${escapeHtml(stage.support.safari)}</td>
              <td>${escapeHtml(stage.support.firefox)}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <div class="lab0-spec-section">
        <div class="lab0-spec-label">FAILURE MODES &amp; GOTCHAS</div>
        <ul class="lab0-gotchas">${gotchasHtml}</ul>
      </div>

      <div class="lab0-spec-section lab0-spec-code-section">
        <div class="lab0-code-head">
          <span class="lab0-spec-label">IDIOMATIC REFERENCE</span>
          <button type="button" class="lab0-copy-btn">Copy</button>
        </div>
        <pre class="lab0-code"><code></code></pre>
      </div>

      ${
        docsHtml
          ? `<div class="lab0-spec-section">
        <div class="lab0-spec-label">PRIMARY SPECIFICATIONS &amp; DOCS</div>
        <div class="lab0-spec-docs">${docsHtml}</div>
      </div>`
          : ''
      }
    `;

    const codeEl = this.specEl.querySelector<HTMLElement>('.lab0-code code');
    if (codeEl) {
      codeEl.textContent = stage.snippet;
    }

    const copyBtn = this.specEl.querySelector<HTMLButtonElement>('.lab0-copy-btn');
    if (copyBtn) {
      copyBtn.addEventListener('click', () => {
        if (!navigator.clipboard) return;
        void navigator.clipboard
          .writeText(stage.snippet)
          .then(() => {
            if (this.destroyed) return;
            copyBtn.textContent = 'Copied';
            if (this.copyResetTimer !== null) {
              window.clearTimeout(this.copyResetTimer);
            }
            this.copyResetTimer = window.setTimeout(() => {
              if (!this.destroyed) copyBtn.textContent = 'Copy';
              this.copyResetTimer = null;
            }, 1400);
          })
          .catch(() => {
            if (this.destroyed) return;
            copyBtn.textContent = 'Blocked';
            if (this.copyResetTimer !== null) {
              window.clearTimeout(this.copyResetTimer);
            }
            this.copyResetTimer = window.setTimeout(() => {
              if (!this.destroyed) copyBtn.textContent = 'Copy';
              this.copyResetTimer = null;
            }, 1400);
          });
      });
    }
  }

  private scheduleEdgeRender(): void {
    if (this.destroyed || this.edgeRafId !== null) return;
    this.edgeRafId = requestAnimationFrame(() => {
      this.edgeRafId = null;
      if (!this.destroyed) {
        this.renderEdges();
      }
    });
  }

  private renderEdges(): void {
    const hostRect = this.schematicEl.getBoundingClientRect();
    if (hostRect.width <= 0 || hostRect.height <= 0) return;

    const w = Math.round(hostRect.width);
    const h = Math.round(hostRect.height);

    this.edgesSvgEl.setAttribute('viewBox', `0 0 ${w} ${h}`);
    this.edgesSvgEl.setAttribute('width', String(w));
    this.edgesSvgEl.setAttribute('height', String(h));
    this.edgesSvgEl.innerHTML = '';

    this.labelsSvgEl.setAttribute('viewBox', `0 0 ${w} ${h}`);
    this.labelsSvgEl.setAttribute('width', String(w));
    this.labelsSvgEl.setAttribute('height', String(h));
    this.labelsSvgEl.innerHTML = '';

    const defs = document.createElementNS(SVG_NS, 'defs');
    const markerDefs: readonly { suffix: string; color: string }[] = [
      { suffix: 'base', color: 'rgba(23, 22, 20, 0.42)' },
      { suffix: 'active', color: '#1f5673' },
      { suffix: 'warn', color: '#b6382b' },
      { suffix: 'dim', color: 'rgba(23, 22, 20, 0.14)' },
    ];

    for (const m of markerDefs) {
      const marker = document.createElementNS(SVG_NS, 'marker');
      marker.setAttribute('id', `lab0-arrow-${this.instanceId}-${m.suffix}`);
      marker.setAttribute('viewBox', '0 0 8 8');
      marker.setAttribute('refX', '7');
      marker.setAttribute('refY', '4');
      marker.setAttribute('markerWidth', '6');
      marker.setAttribute('markerHeight', '6');
      marker.setAttribute('orient', 'auto-start-reverse');

      const poly = document.createElementNS(SVG_NS, 'path');
      poly.setAttribute('d', 'M 0 1 L 7 4 L 0 7 z');
      poly.setAttribute('fill', m.color);
      marker.appendChild(poly);
      defs.appendChild(marker);
    }
    this.edgesSvgEl.appendChild(defs);

    // Pre-compute relative rects for all stage cards
    const rects = new Map<
      string,
      { left: number; right: number; top: number; bottom: number; cx: number; cy: number }
    >();
    for (const [id, el] of this.stageButtons) {
      const r = el.getBoundingClientRect();
      rects.set(id, {
        left: r.left - hostRect.left,
        right: r.right - hostRect.left,
        top: r.top - hostRect.top,
        bottom: r.bottom - hostRect.top,
        cx: r.left - hostRect.left + r.width / 2,
        cy: r.top - hostRect.top + r.height / 2,
      });
    }

    const pairCounts = new Set(PIPELINE_EDGES.map((e) => `${e.from}->${e.to}`));

    for (const edge of PIPELINE_EDGES) {
      const fromStage = this.stageMap.get(edge.from);
      const toStage = this.stageMap.get(edge.to);
      const fromRect = rects.get(edge.from);
      const toRect = rects.get(edge.to);
      if (!fromStage || !toStage || !fromRect || !toRect) continue;

      const isTrackMatch =
        this.activeTrack === 'all' || edge.tracks.includes(this.activeTrack);
      const isConnected =
        edge.from === this.selectedStageId || edge.to === this.selectedStageId;
      const hasReverse = pairCounts.has(`${edge.to}->${edge.from}`);

      let d = '';
      let lx = 0;
      let ly = 0;
      let textAnchor: 'start' | 'middle' | 'end' = 'middle';

      if (edge.from === 'video-frame' && edge.to === 'canvas2d-trap') {
        // Sweep cleanly down column 2 empty space into the left side of the CPU trap card;
        // place warning label to the LEFT of the vertical leg so it never overlaps the card!
        const x1 = fromRect.cx + 12;
        const y1 = fromRect.bottom;
        const x2 = toRect.left;
        const y2 = toRect.cy;
        d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${x1.toFixed(1)} ${y2.toFixed(1)}, ${x1.toFixed(1)} ${y2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;
        lx = x1 - 8;
        ly = y1 + (y2 - y1) * 0.62;
        textAnchor = 'end';
      } else if (edge.from === 'camera-track' && edge.to === 'video-frame') {
        // Route cleanly along row 2 and turn up into the bottom-left of video-frame
        // so it never crosses rtc-encoded-transform in col 1, row 1!
        const x1 = fromRect.right;
        const y1 = fromRect.cy;
        const x2 = toRect.cx - 12;
        const y2 = toRect.bottom;
        const bendR = 16;
        d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} L ${(x2 - bendR).toFixed(1)} ${y1.toFixed(1)} Q ${x2.toFixed(1)} ${y1.toFixed(1)}, ${x2.toFixed(1)} ${(y1 - bendR).toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)}`;
        lx = (x1 + x2) * 0.5;
        ly = y1 - 7;
        textAnchor = 'middle';
      } else if (fromStage.col === toStage.col) {
        // Vertical connection in same column
        const xOffset = hasReverse ? (toStage.row > fromStage.row ? -18 : 18) : 0;
        const x = fromRect.cx + xOffset;
        const goingDown = toStage.row > fromStage.row;
        const y1 = goingDown ? fromRect.bottom : fromRect.top;
        const y2 = goingDown ? toRect.top : toRect.bottom;
        d = `M ${x.toFixed(1)} ${y1.toFixed(1)} L ${x.toFixed(1)} ${y2.toFixed(1)}`;
        if (xOffset < 0) {
          lx = x - 6;
          textAnchor = 'end';
        } else if (xOffset > 0) {
          lx = x + 6;
          textAnchor = 'start';
        } else {
          lx = x + 6;
          textAnchor = 'start';
        }
        ly = (y1 + y2) / 2 + 3;
      } else {
        // Left-to-right smooth horizontal bezier
        const x1 = fromRect.right;
        const y1 = fromRect.cy;
        const x2 = toRect.left;
        const y2 = toRect.cy;
        const dx = Math.max(22, (x2 - x1) * 0.48);
        d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${(x1 + dx).toFixed(1)} ${y1.toFixed(1)}, ${(x2 - dx).toFixed(1)} ${y2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;
        lx = (x1 + x2) / 2;
        ly = (y1 + y2) / 2 - 5;
      }

      const path = document.createElementNS(SVG_NS, 'path');
      path.setAttribute('d', d);
      path.setAttribute('fill', 'none');
      path.classList.add('lab0-edge');
      if (!isTrackMatch) path.classList.add('is-dimmed');
      if (edge.warn) path.classList.add('is-warn');
      if (isConnected && isTrackMatch) path.classList.add('is-connected');

      let markerSuffix = 'base';
      if (!isTrackMatch) markerSuffix = 'dim';
      else if (edge.warn) markerSuffix = 'warn';
      else if (isConnected) markerSuffix = 'active';
      path.setAttribute('marker-end', `url(#lab0-arrow-${this.instanceId}-${markerSuffix})`);

      this.edgesSvgEl.appendChild(path);

      if (edge.label && isTrackMatch && (isConnected || edge.warn)) {
        const text = document.createElementNS(SVG_NS, 'text');
        text.setAttribute('x', lx.toFixed(1));
        text.setAttribute('y', ly.toFixed(1));
        text.setAttribute('text-anchor', textAnchor);
        text.classList.add('lab0-edge-label');
        if (edge.warn) text.classList.add('is-warn');
        if (isConnected) text.classList.add('is-connected');
        text.textContent = edge.label;
        this.labelsSvgEl.appendChild(text);
      }
    }
  }
}
