// Frame-Accurate WebCodecs VideoDecoder Stepper for local MP4 files.
//
// Executes Chapter 01's exact IDR rewind & decode-forward algorithm live inside the Workbench:
//   - Given target frame index `k`, finds nearest prior IDR sync sample `k_idr <= k`
//   - Decodes chunks `k_idr..k` via hardware `VideoDecoder` + `flush()`
//   - Deterministically calls `frame.close()` on every discarded intermediate frame
//   - Holds the exact decoded `VideoFrame` for zero-copy `importExternalTexture()` rendering

import { demuxMp4Video, type DemuxedMp4Track } from './mp4Demuxer';

export interface WebCodecsStepInfo {
  available: boolean;
  active: boolean;
  frameIndex: number;
  totalFrames: number;
  isKey: boolean;
  ptsUs: number;
  codec: string;
  width: number;
  height: number;
  faststart: boolean;
  decodeQueueSize: number;
}

export class WebCodecsFrameStepper {
  private track: DemuxedMp4Track | null = null;
  private decoder: VideoDecoder | null = null;
  private currentFrame: VideoFrame | null = null;
  private currentIndex = 0;
  private active = false;
  private seekGen = 0;

  get isLoaded(): boolean {
    return this.track !== null;
  }

  get isActive(): boolean {
    return this.active && this.currentFrame !== null;
  }

  get frame(): VideoFrame | null {
    return this.active ? this.currentFrame : null;
  }

  getInfo(): WebCodecsStepInfo {
    if (!this.track) {
      return {
        available: typeof VideoDecoder !== 'undefined',
        active: false,
        frameIndex: 0,
        totalFrames: 0,
        isKey: false,
        ptsUs: 0,
        codec: '--',
        width: 0,
        height: 0,
        faststart: false,
        decodeQueueSize: 0,
      };
    }
    const sample = this.track.samples[this.currentIndex];
    return {
      available: true,
      active: this.active && this.currentFrame !== null,
      frameIndex: this.currentIndex,
      totalFrames: this.track.samples.length,
      isKey: sample?.isKey ?? false,
      ptsUs: sample?.ptsUs ?? 0,
      codec: this.track.codec,
      width: this.track.width,
      height: this.track.height,
      faststart: this.track.faststart,
      decodeQueueSize: this.decoder?.decodeQueueSize ?? 0,
    };
  }

  async loadMp4File(file: File): Promise<boolean> {
    this.clear();
    if (typeof VideoDecoder === 'undefined') return false;
    try {
      const buf = await file.arrayBuffer();
      const track = demuxMp4Video(buf);
      if (track.samples.length === 0) return false;
      const cfg: VideoDecoderConfig = {
        codec: track.codec,
        codedWidth: track.width,
        codedHeight: track.height,
        hardwareAcceleration: 'prefer-hardware',
        ...(track.description ? { description: track.description } : {}),
      };
      const support = await VideoDecoder.isConfigSupported(cfg);
      if (!support.supported) return false;
      this.track = track;
      this.currentIndex = 0;
      return true;
    } catch {
      this.track = null;
      return false;
    }
  }

  deactivate(): void {
    this.active = false;
    if (this.currentFrame) {
      this.currentFrame.close();
      this.currentFrame = null;
    }
  }

  async step(delta: number): Promise<WebCodecsStepInfo | null> {
    if (!this.track) return null;
    const total = this.track.samples.length;
    const nextIdx = ((this.currentIndex + delta) % total + total) % total;
    return this.seekToFrame(nextIdx);
  }

  async seekToFrame(targetIndex: number): Promise<WebCodecsStepInfo | null> {
    const track = this.track;
    if (!track || typeof VideoDecoder === 'undefined') return null;

    const clamped = Math.max(0, Math.min(track.samples.length - 1, Math.round(targetIndex)));
    const gen = ++this.seekGen;

    // Rewind to nearest prior IDR keyframe (Chapter 01 algorithm)
    let idrIdx = clamped;
    while (idrIdx > 0 && !track.samples[idrIdx].isKey) {
      idrIdx -= 1;
    }

    const targetPts = track.samples[clamped].ptsUs;
    let bestFrame: VideoFrame | null = null;
    let bestDelta = Infinity;

    const decoder = new VideoDecoder({
      output: (frame) => {
        if (gen !== this.seekGen) {
          frame.close();
          return;
        }
        const delta = Math.abs(frame.timestamp - targetPts);
        if (bestFrame === null || delta <= bestDelta) {
          bestFrame?.close();
          bestFrame = frame;
          bestDelta = delta;
        } else {
          frame.close();
        }
      },
      error: (err) => {
        console.warn('[Kinoform WebCodecsStepper] Decode error:', err);
      },
    });
    this.decoder = decoder;

    try {
      decoder.configure({
        codec: track.codec,
        codedWidth: track.width,
        codedHeight: track.height,
        hardwareAcceleration: 'prefer-hardware',
        ...(track.description ? { description: track.description } : {}),
      });

      // Decode forward through B-frame reorder window (up to +4 frames past target if available)
      const decodeEnd = Math.min(track.samples.length - 1, clamped + 4);
      for (let i = idrIdx; i <= decodeEnd; i++) {
        if (gen !== this.seekGen) break;
        const s = track.samples[i];
        const chunkData = track.data.subarray(s.offset, s.offset + s.size);
        decoder.decode(
          new EncodedVideoChunk({
            type: s.isKey ? 'key' : 'delta',
            timestamp: s.ptsUs,
            duration: s.durationUs,
            data: chunkData,
          }),
        );
      }

      await decoder.flush();
    } finally {
      try {
        if (decoder.state !== 'closed') decoder.close();
      } catch {
        // ignore
      }
      if (this.decoder === decoder) this.decoder = null;
    }

    if (gen !== this.seekGen) {
      (bestFrame as VideoFrame | null)?.close();
      return null;
    }

    if (bestFrame) {
      this.currentFrame?.close();
      this.currentFrame = bestFrame;
      this.currentIndex = clamped;
      this.active = true;
    }

    return this.getInfo();
  }

  clear(): void {
    this.seekGen += 1;
    this.deactivate();
    if (this.decoder) {
      try {
        if (this.decoder.state !== 'closed') this.decoder.close();
      } catch {
        // ignore
      }
      this.decoder = null;
    }
    this.track = null;
    this.currentIndex = 0;
  }
}
