import type { SourceKind } from '../types';

export class VideoSourceManager {
  kind: SourceKind = 'synth';
  paused = false;
  readonly video: HTMLVideoElement;
  private stream: MediaStream | null = null;
  private objectUrl: string | null = null;
  private switchGen = 0;

  constructor() {
    this.video = document.createElement('video');
    this.video.muted = true;
    this.video.loop = true;
    this.video.playsInline = true;
    this.video.crossOrigin = 'anonymous';
  }

  useSynth(): void {
    this.switchGen += 1;
    this.releaseMedia();
    this.kind = 'synth';
    this.paused = false;
  }

  async useWebcam(): Promise<void> {
    const gen = ++this.switchGen;
    this.releaseMedia();
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 60 },
      },
      audio: false,
    });
    if (gen !== this.switchGen) {
      for (const track of stream.getTracks()) track.stop();
      return;
    }
    this.stream = stream;
    this.video.srcObject = stream;
    try {
      await this.video.play();
    } catch (err) {
      if (gen === this.switchGen) {
        this.releaseMedia();
      }
      throw err;
    }
    if (gen !== this.switchGen) {
      this.releaseMedia();
      return;
    }
    this.kind = 'webcam';
    this.paused = false;
  }

  async useFile(file: File): Promise<void> {
    const gen = ++this.switchGen;
    this.releaseMedia();
    const url = URL.createObjectURL(file);
    this.objectUrl = url;
    this.video.srcObject = null;
    this.video.src = url;
    this.video.loop = true;
    try {
      await this.video.play();
    } catch (err) {
      if (gen === this.switchGen) {
        this.releaseMedia();
      }
      throw err;
    }
    if (gen !== this.switchGen) {
      this.releaseMedia();
      return;
    }
    this.kind = 'file';
    this.paused = false;
  }

  togglePause(): boolean {
    this.paused = !this.paused;
    if (this.kind === 'file') {
      if (this.paused) {
        this.video.pause();
      } else {
        void this.video.play();
      }
    }
    return this.paused;
  }

  hasReadyVideoFrame(): boolean {
    return (
      this.kind !== 'synth' &&
      this.video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
      this.video.videoWidth > 0 &&
      this.video.videoHeight > 0
    );
  }

  private releaseMedia(): void {
    if (this.stream) {
      for (const track of this.stream.getTracks()) track.stop();
      this.stream = null;
    }
    this.video.srcObject = null;
    if (this.objectUrl) {
      URL.revokeObjectURL(this.objectUrl);
      this.objectUrl = null;
    }
    this.video.removeAttribute('src');
  }

  destroy(): void {
    this.switchGen += 1;
    this.releaseMedia();
  }
}
