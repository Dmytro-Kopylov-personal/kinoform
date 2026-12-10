// WebCodecs Hardware VideoEncoder -> ISO BMFF (+faststart) MP4 Export Sink.
//
// Captures frames directly from the live WebGPU stage canvas via `new VideoFrame(canvas, ...)`,
// encodes with hardware acceleration (H.264 AVC or VP9) under explicit queue backpressure,
// calls `frame.close()` deterministically on every frame, and downloads a valid .mp4.

import type { Mp4RecorderStatus } from '../types';
import { muxToMp4, type MuxedSample } from './mp4Muxer';

export class WebCodecsMp4Recorder {
  private encoder: VideoEncoder | null = null;
  private samples: MuxedSample[] = [];
  private description: Uint8Array | null = null;
  private width = 960;
  private height = 540;
  private codec = 'avc1.640028';
  private targetFps = 60;
  private frameIndex = 0;
  private startPerfMs = 0;
  private lastCaptureMs = 0;
  private lastTimestampUs = -1;
  private totalBytes = 0;
  private starting = false;
  private resizeCanvas: OffscreenCanvas | null = null;
  private resizeCtx: OffscreenCanvasRenderingContext2D | null = null;
  private state: Mp4RecorderStatus['state'] =
    typeof VideoEncoder === 'undefined' ? 'unsupported' : 'idle';
  private errorMessage: string | undefined;

  getStatus(): Mp4RecorderStatus {
    return {
      state: this.state,
      framesEncoded: this.samples.length,
      durationSec:
        this.state === 'recording'
          ? Math.max(0, (performance.now() - this.startPerfMs) / 1000)
          : this.samples.length / Math.max(1, this.targetFps),
      estimatedBytes: this.totalBytes,
      codec: this.codec,
      errorMessage: this.errorMessage,
    };
  }

  async start(
    canvas: HTMLCanvasElement,
    options: { codec: string; bitrateMbps: number; fps: number },
  ): Promise<void> {
    if (typeof VideoEncoder === 'undefined' || typeof VideoFrame === 'undefined') {
      this.state = 'unsupported';
      this.errorMessage = 'WebCodecs VideoEncoder is unavailable in this browser.';
      return;
    }
    if (this.starting || this.state === 'recording' || this.state === 'finalizing') return;
    this.starting = true;

    try {
      // Hardware encoders require even dimensions
      this.width = Math.max(2, canvas.width & ~1);
      this.height = Math.max(2, canvas.height & ~1);
      this.targetFps = Math.max(15, Math.min(60, Math.round(options.fps)));
      this.samples = [];
      this.description = null;
      this.frameIndex = 0;
      this.lastTimestampUs = -1;
      this.totalBytes = 0;
      this.errorMessage = undefined;

      const candidates = [options.codec, 'avc1.640028', 'avc1.42001f', 'vp09.00.41.08'];
      let chosenConfig: VideoEncoderConfig | null = null;
      for (const c of candidates) {
        const cfg: VideoEncoderConfig = {
          codec: c,
          width: this.width,
          height: this.height,
          bitrate: Math.round(options.bitrateMbps * 1_000_000),
          framerate: this.targetFps,
          hardwareAcceleration: 'prefer-hardware',
          latencyMode: 'realtime',
          ...(c.startsWith('avc1') ? { avc: { format: 'avc' as const } } : {}),
        };
        try {
          const support = await VideoEncoder.isConfigSupported(cfg);
          if (support.supported) {
            chosenConfig = cfg;
            this.codec = c;
            break;
          }
        } catch {
          // Try next candidate
        }
      }

      if (!chosenConfig) {
        this.state = 'error';
        this.errorMessage = `No supported VideoEncoder config for ${this.width}x${this.height}.`;
        return;
      }

      this.encoder = new VideoEncoder({
        output: (chunk, metadata) => {
          if (!this.description && metadata?.decoderConfig?.description) {
            const desc = metadata.decoderConfig.description;
            if (desc instanceof ArrayBuffer) {
              this.description = new Uint8Array(desc.slice(0));
            } else if (ArrayBuffer.isView(desc)) {
              this.description = new Uint8Array(
                desc.buffer.slice(desc.byteOffset, desc.byteOffset + desc.byteLength),
              );
            }
          }
          const bytes = new Uint8Array(chunk.byteLength);
          chunk.copyTo(bytes);
          this.totalBytes += bytes.byteLength;
          this.samples.push({
            data: bytes,
            isKey: chunk.type === 'key',
            timestampUs: chunk.timestamp,
            durationUs: chunk.duration ?? Math.round(1_000_000 / this.targetFps),
          });
        },
        error: (err) => {
          this.state = 'error';
          this.errorMessage = err.message;
        },
      });

      this.encoder.configure(chosenConfig);
      this.startPerfMs = 0;
      this.lastCaptureMs = 0;
      this.state = 'recording';
    } finally {
      this.starting = false;
    }
  }

  private ensureResizeTarget(): OffscreenCanvas | null {
    if (
      !this.resizeCanvas ||
      this.resizeCanvas.width !== this.width ||
      this.resizeCanvas.height !== this.height
    ) {
      this.resizeCanvas = new OffscreenCanvas(this.width, this.height);
      this.resizeCtx = this.resizeCanvas.getContext('2d');
    }
    return this.resizeCtx ? this.resizeCanvas : null;
  }

  /**
   * Captures a presented WebGPU canvas frame at the configured FPS cadence under queue backpressure.
   */
  captureFrame(canvas: HTMLCanvasElement, nowMs: number): void {
    if (this.state !== 'recording' || !this.encoder || this.encoder.state !== 'configured') {
      return;
    }
    const minInterval = 1000 / this.targetFps;
    if (this.lastCaptureMs > 0 && nowMs - this.lastCaptureMs < minInterval * 0.88) {
      return;
    }
    if (this.encoder.encodeQueueSize > 8) {
      return; // Explicit backpressure to keep 120 Hz stage smooth
    }

    if (this.frameIndex === 0) {
      this.startPerfMs = nowMs;
    }
    const rawUs = Math.max(0, Math.round((nowMs - this.startPerfMs) * 1000));
    const timestampUs =
      this.lastTimestampUs < 0 ? rawUs : Math.max(this.lastTimestampUs + 1, rawUs);
    const durationUs = Math.round(1_000_000 / this.targetFps);

    let frameSource: CanvasImageSource = canvas;
    if (canvas.width !== this.width || canvas.height !== this.height) {
      const target = this.ensureResizeTarget();
      if (target && this.resizeCtx) {
        this.resizeCtx.drawImage(canvas, 0, 0, this.width, this.height);
        frameSource = target;
      }
    }

    let frame: VideoFrame | null = null;
    try {
      frame = new VideoFrame(frameSource, { timestamp: timestampUs, duration: durationUs });
      const keyFrame = this.frameIndex === 0 || this.frameIndex % (this.targetFps * 2) === 0;
      this.encoder.encode(frame, { keyFrame });
      this.frameIndex += 1;
      this.lastCaptureMs = nowMs;
      this.lastTimestampUs = timestampUs;
    } catch (err) {
      this.state = 'error';
      this.errorMessage = err instanceof Error ? err.message : String(err);
    } finally {
      frame?.close();
    }
  }

  async stopAndDownload(filename = 'kinoform-capture.mp4'): Promise<boolean> {
    if (this.state !== 'recording' || !this.encoder) return false;
    this.state = 'finalizing';
    const encoder = this.encoder;
    this.encoder = null;
    try {
      if (encoder.state === 'configured') {
        await encoder.flush();
      }
      if (this.samples.length === 0) {
        this.state = 'idle';
        return false;
      }

      const mp4Bytes = muxToMp4({
        width: this.width,
        height: this.height,
        codec: this.codec,
        description: this.description,
        samples: this.samples,
      });

      const blob = new Blob([mp4Bytes.buffer as ArrayBuffer], { type: 'video/mp4' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 5000);

      this.state = 'idle';
      return true;
    } catch (err) {
      this.state = 'error';
      this.errorMessage = err instanceof Error ? err.message : String(err);
      return false;
    } finally {
      try {
        if (encoder.state !== 'closed') encoder.close();
      } catch {
        // ignore close failure
      }
      this.samples = [];
    }
  }

  destroy(): void {
    try {
      if (this.encoder && this.encoder.state !== 'closed') {
        this.encoder.close();
      }
    } catch {
      // ignore
    }
    this.encoder = null;
    this.samples = [];
    this.state = 'idle';
  }
}
