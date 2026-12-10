import type { SourceKind } from '../types';
import { WebCodecsFrameStepper, type WebCodecsStepInfo } from './webcodecsPlayer';

export class VideoSourceManager {
  kind: SourceKind = 'synth';
  paused = false;
  readonly video: HTMLVideoElement;
  readonly webcodecsStepper = new WebCodecsFrameStepper();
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
    // Also index MP4 boxes in background for frame-accurate WebCodecs stepping (<- / ->)
    void this.webcodecsStepper.loadMp4File(file);
  }

  async stepFrame(delta: number): Promise<WebCodecsStepInfo | null> {
    if (this.kind !== 'file' || !this.webcodecsStepper.isLoaded) return null;
    this.paused = true;
    this.video.pause();
    return this.webcodecsStepper.step(delta);
  }

  getWebCodecsInfo(): WebCodecsStepInfo {
    return this.webcodecsStepper.getInfo();
  }

  get activeWebCodecsFrame(): VideoFrame | null {
    return this.kind === 'file' ? this.webcodecsStepper.frame : null;
  }

  togglePause(): boolean {
    this.paused = !this.paused;
    if (this.kind === 'file') {
      if (this.paused) {
        this.video.pause();
      } else {
        this.webcodecsStepper.deactivate();
        void this.video.play();
      }
    }
    return this.paused;
  }

  hasReadyVideoFrame(): boolean {
    if (this.kind === 'file' && this.webcodecsStepper.isActive) {
      return true;
    }
    return (
      this.kind !== 'synth' &&
      this.video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
      this.video.videoWidth > 0 &&
      this.video.videoHeight > 0
    );
  }

  private releaseMedia(): void {
    this.webcodecsStepper.clear();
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
