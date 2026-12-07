// Honest fixed-window frame pacing & latency benchmark recorder for Kinoform.

export interface BenchmarkReport {
  capturedAt: string;
  durationMs: number;
  frameCount: number;
  meta: Record<string, string | number | boolean>;
  frameMs: { mean: number; p50: number; p95: number; p99: number; max: number; stdDev: number };
  fastLaneGpuMs: { mean: number; p95: number } | null;
  slowLaneMs: { mean: number; p95: number; count: number } | null;
  droppedFrames: number;
  avgReadbacksPerFrame: number;
  summaryText: string;
}

export interface BenchmarkSample {
  dtMs: number;
  fastLaneGpuMs: number | null;
  slowLaneMs: number | null;
  slowTickJustRan: boolean;
  readbacks: number;
}

const DROPPED_FRAME_THRESHOLD_MS = 25;

function roundTo(value: number, decimals: number): number {
  const factor = 10 ** decimals;
  return Math.round(value * factor) / factor;
}

function computeMean(values: readonly number[]): number {
  if (values.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    sum += values[i];
  }
  return sum / values.length;
}

/**
 * Exact linear-interpolation percentile (R-7 / NumPy default) over an ascending sorted array.
 */
function computePercentile(sorted: readonly number[], p: number): number {
  const n = sorted.length;
  if (n === 0) return 0;
  if (n === 1) return sorted[0];

  const clampedP = Math.min(1, Math.max(0, p));
  const rank = clampedP * (n - 1);
  const lo = Math.floor(rank);
  const hi = Math.ceil(rank);
  if (lo === hi) return sorted[lo];
  const weight = rank - lo;
  return sorted[lo] + (sorted[hi] - sorted[lo]) * weight;
}

/**
 * Unbiased sample standard deviation (Bessel-corrected, n - 1 denominator) for frame jitter.
 */
function computeSampleStdDev(values: readonly number[], mean: number): number {
  const n = values.length;
  if (n <= 1) return 0;
  let sumSq = 0;
  for (let i = 0; i < n; i++) {
    const diff = values[i] - mean;
    sumSq += diff * diff;
  }
  return Math.sqrt(sumSq / (n - 1));
}

export function downloadBenchmarkJson(report: BenchmarkReport): void {
  const safeStamp = report.capturedAt.replace(/[:.]/g, '-');
  const filename = `kinoform-bench-${safeStamp}.json`;
  const payload = JSON.stringify(report, null, 2);
  const blob = new Blob([payload], { type: 'application/json' });
  const url = URL.createObjectURL(blob);

  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.style.display = 'none';
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);

  setTimeout(() => {
    URL.revokeObjectURL(url);
  }, 1000);
}

export class BenchmarkRecorder {
  private recording = false;
  private targetDurationMs = 5000;
  private elapsedMs = 0;
  private meta: Record<string, string | number | boolean> = {};

  private frameSamples: number[] = [];
  private fastLaneSamples: number[] = [];
  private slowLaneSamples: number[] = [];
  private droppedFrames = 0;
  private totalReadbacks = 0;

  static downloadBenchmarkJson(report: BenchmarkReport): void {
    downloadBenchmarkJson(report);
  }

  start(durationMs: number, meta: Record<string, string | number | boolean>): void {
    this.recording = true;
    this.targetDurationMs = Math.max(1, durationMs);
    this.elapsedMs = 0;
    this.meta = { ...meta };
    this.frameSamples = [];
    this.fastLaneSamples = [];
    this.slowLaneSamples = [];
    this.droppedFrames = 0;
    this.totalReadbacks = 0;
  }

  get isRecording(): boolean {
    return this.recording;
  }

  get progress(): number {
    if (!this.recording) return 0;
    return Math.min(1, Math.max(0, this.elapsedMs / this.targetDurationMs));
  }

  record(sample: BenchmarkSample): BenchmarkReport | null {
    if (!this.recording) return null;

    const dtMs = Number.isFinite(sample.dtMs) && sample.dtMs >= 0 ? sample.dtMs : 0;
    this.frameSamples.push(dtMs);
    this.elapsedMs += dtMs;

    if (dtMs > DROPPED_FRAME_THRESHOLD_MS) {
      this.droppedFrames += 1;
    }

    if (
      sample.fastLaneGpuMs !== null &&
      Number.isFinite(sample.fastLaneGpuMs) &&
      sample.fastLaneGpuMs >= 0
    ) {
      this.fastLaneSamples.push(sample.fastLaneGpuMs);
    }

    if (
      sample.slowTickJustRan &&
      sample.slowLaneMs !== null &&
      Number.isFinite(sample.slowLaneMs) &&
      sample.slowLaneMs >= 0
    ) {
      this.slowLaneSamples.push(sample.slowLaneMs);
    }

    if (Number.isFinite(sample.readbacks) && sample.readbacks > 0) {
      this.totalReadbacks += sample.readbacks;
    }

    if (this.elapsedMs < this.targetDurationMs) {
      return null;
    }

    this.recording = false;
    return this.buildReport();
  }

  private buildReport(): BenchmarkReport {
    const frameCount = this.frameSamples.length;
    const sortedFrames = [...this.frameSamples].sort((a, b) => a - b);
    const frameMean = computeMean(this.frameSamples);
    const frameP50 = computePercentile(sortedFrames, 0.5);
    const frameP95 = computePercentile(sortedFrames, 0.95);
    const frameP99 = computePercentile(sortedFrames, 0.99);
    const frameMax = frameCount > 0 ? sortedFrames[frameCount - 1] : 0;
    const frameStdDev = computeSampleStdDev(this.frameSamples, frameMean);

    let fastLaneGpuMs: BenchmarkReport['fastLaneGpuMs'] = null;
    if (this.fastLaneSamples.length > 0) {
      const sortedFast = [...this.fastLaneSamples].sort((a, b) => a - b);
      fastLaneGpuMs = {
        mean: roundTo(computeMean(this.fastLaneSamples), 3),
        p95: roundTo(computePercentile(sortedFast, 0.95), 3),
      };
    }

    let slowLaneMs: BenchmarkReport['slowLaneMs'] = null;
    if (this.slowLaneSamples.length > 0) {
      const sortedSlow = [...this.slowLaneSamples].sort((a, b) => a - b);
      slowLaneMs = {
        mean: roundTo(computeMean(this.slowLaneSamples), 2),
        p95: roundTo(computePercentile(sortedSlow, 0.95), 2),
        count: this.slowLaneSamples.length,
      };
    }

    const avgReadbacksPerFrame =
      frameCount > 0 ? roundTo(this.totalReadbacks / frameCount, 3) : 0;

    const slowSummary = slowLaneMs ? `${slowLaneMs.mean.toFixed(1)}ms` : 'n/a';
    const summaryText =
      `p50 ${frameP50.toFixed(1)}ms | ` +
      `p95 ${frameP95.toFixed(1)}ms | ` +
      `p99 ${frameP99.toFixed(1)}ms | ` +
      `σ ${frameStdDev.toFixed(1)}ms | ` +
      `drops ${this.droppedFrames} | ` +
      `slow ${slowSummary}`;

    return {
      capturedAt: new Date().toISOString(),
      durationMs: roundTo(this.elapsedMs, 1),
      frameCount,
      meta: { ...this.meta },
      frameMs: {
        mean: roundTo(frameMean, 2),
        p50: roundTo(frameP50, 2),
        p95: roundTo(frameP95, 2),
        p99: roundTo(frameP99, 2),
        max: roundTo(frameMax, 2),
        stdDev: roundTo(frameStdDev, 2),
      },
      fastLaneGpuMs,
      slowLaneMs,
      droppedFrames: this.droppedFrames,
      avgReadbacksPerFrame,
      summaryText,
    };
  }
}
