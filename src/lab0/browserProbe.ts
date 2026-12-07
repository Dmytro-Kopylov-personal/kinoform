export interface CodecSupportRow {
  name: string;
  codecString: string;
  hwDecode: boolean | null;
  hwEncode: boolean | null;
}

export interface BrowserVideoCapabilities {
  userAgentShort: string;
  webgpu: boolean;
  adapterLabel: string;
  timestampQuery: boolean;
  shaderF16: boolean;
  maxStorageBindingMB: number | null;
  webCodecsDecode: boolean;
  webCodecsEncode: boolean;
  mediaStreamTrackProcessor: boolean;
  webrtcEncodedTransform: boolean;
  offscreenCanvas: boolean;
  sharedArrayBuffer: boolean;
  crossOriginIsolated: boolean;
  opfs: boolean;
  codecs: CodecSupportRow[];
}

interface CodecProbeSpec {
  readonly name: string;
  readonly codecString: string;
}

const CODEC_PROBES: readonly CodecProbeSpec[] = [
  { name: 'H.264 High', codecString: 'avc1.640028' },
  { name: 'VP9 Profile 0', codecString: 'vp09.00.41.08' },
  { name: 'AV1 Main', codecString: 'av01.0.08M.08' },
  { name: 'HEVC Main', codecString: 'hvc1.1.6.L120.90' },
];

function parseShortUserAgent(): string {
  if (typeof navigator === 'undefined' || !navigator.userAgent) {
    return 'Unknown Runtime';
  }
  const ua = navigator.userAgent;

  let browser = 'Unknown';
  const edg = ua.match(/Edg\/(\d+(?:\.\d+)?)/);
  const chrome = ua.match(/Chrome\/(\d+(?:\.\d+)?)/);
  const firefox = ua.match(/Firefox\/(\d+(?:\.\d+)?)/);
  const safariVer = ua.match(/Version\/(\d+(?:\.\d+)?)/);

  if (edg) {
    browser = `Edge ${edg[1]}`;
  } else if (chrome) {
    browser = `Chrome ${chrome[1]}`;
  } else if (firefox) {
    browser = `Firefox ${firefox[1]}`;
  } else if (safariVer && /Safari\//.test(ua)) {
    browser = `Safari ${safariVer[1]}`;
  }

  let os = '';
  if (/Mac OS X|Macintosh/.test(ua)) {
    os = 'macOS';
  } else if (/Windows/.test(ua)) {
    os = 'Windows';
  } else if (/Android/.test(ua)) {
    os = 'Android';
  } else if (/iPhone|iPad|iPod/.test(ua)) {
    os = 'iOS';
  } else if (/CrOS/.test(ua)) {
    os = 'ChromeOS';
  } else if (/Linux/.test(ua)) {
    os = 'Linux';
  }

  return os ? `${browser} / ${os}` : browser;
}

interface LegacyAdapterInfo {
  vendor?: string;
  architecture?: string;
  device?: string;
  description?: string;
  isFallbackAdapter?: boolean;
}

async function readAdapterLabel(adapter: GPUAdapter | null): Promise<string> {
  if (!adapter) return 'No WebGPU Adapter';

  let info: LegacyAdapterInfo | null = null;
  try {
    if ('info' in adapter && adapter.info) {
      info = adapter.info;
    }
  } catch {
    info = null;
  }

  if (!info) {
    try {
      const legacyAdapter = adapter as unknown as {
        requestAdapterInfo?: () => Promise<LegacyAdapterInfo>;
      };
      if (typeof legacyAdapter.requestAdapterInfo === 'function') {
        info = await legacyAdapter.requestAdapterInfo();
      }
    } catch {
      info = null;
    }
  }

  if (!info) {
    return 'WebGPU Adapter (redacted)';
  }

  const description = info.description?.trim() ?? '';
  const parts = [info.vendor, info.architecture, info.device]
    .map((part) => part?.trim() ?? '')
    .filter((part) => part.length > 0);

  const primary = description || parts.join(' ');
  const fallbackTag = info.isFallbackAdapter ? ' [fallback]' : '';

  return primary ? `${primary}${fallbackTag}` : `WebGPU Adapter (redacted)${fallbackTag}`;
}

async function probeCodecRow(
  spec: CodecProbeSpec,
  hasDecoder: boolean,
  hasEncoder: boolean,
): Promise<CodecSupportRow> {
  let hwDecode: boolean | null = null;
  let hwEncode: boolean | null = null;

  if (hasDecoder) {
    try {
      const res = await VideoDecoder.isConfigSupported({
        codec: spec.codecString,
        codedWidth: 1920,
        codedHeight: 1080,
        hardwareAcceleration: 'prefer-hardware',
      });
      hwDecode = Boolean(res.supported);
    } catch {
      hwDecode = false;
    }
  }

  if (hasEncoder) {
    try {
      const res = await VideoEncoder.isConfigSupported({
        codec: spec.codecString,
        width: 1920,
        height: 1080,
        bitrate: 4_000_000,
        framerate: 30,
        hardwareAcceleration: 'prefer-hardware',
      });
      hwEncode = Boolean(res.supported);
    } catch {
      hwEncode = false;
    }
  }

  return {
    name: spec.name,
    codecString: spec.codecString,
    hwDecode,
    hwEncode,
  };
}

export async function probeBrowserCapabilities(
  adapter?: GPUAdapter | null,
): Promise<BrowserVideoCapabilities> {
  const hasNav = typeof navigator !== 'undefined';
  const hasWin = typeof window !== 'undefined';
  const hasGpuApi = hasNav && 'gpu' in navigator && Boolean(navigator.gpu);

  let resolvedAdapter: GPUAdapter | null = adapter ?? null;
  if (!resolvedAdapter && hasGpuApi) {
    try {
      resolvedAdapter = await navigator.gpu.requestAdapter({
        powerPreference: 'high-performance',
      });
    } catch {
      resolvedAdapter = null;
    }
  }

  const webgpu = Boolean(resolvedAdapter);
  let timestampQuery = false;
  let shaderF16 = false;
  let maxStorageBindingMB: number | null = null;

  if (resolvedAdapter) {
    try {
      timestampQuery = resolvedAdapter.features.has('timestamp-query');
      shaderF16 = resolvedAdapter.features.has('shader-f16');
      const maxStorageBytes = resolvedAdapter.limits.maxStorageBufferBindingSize;
      if (typeof maxStorageBytes === 'number' && Number.isFinite(maxStorageBytes)) {
        maxStorageBindingMB = Math.round(maxStorageBytes / (1024 * 1024));
      }
    } catch {
      timestampQuery = false;
      shaderF16 = false;
      maxStorageBindingMB = null;
    }
  }

  const webCodecsDecode =
    typeof VideoDecoder !== 'undefined' && typeof VideoDecoder.isConfigSupported === 'function';
  const webCodecsEncode =
    typeof VideoEncoder !== 'undefined' && typeof VideoEncoder.isConfigSupported === 'function';
  const mediaStreamTrackProcessor = 'MediaStreamTrackProcessor' in globalThis;
  const webrtcEncodedTransform = hasWin
    ? 'RTCRtpScriptTransform' in window
    : 'RTCRtpScriptTransform' in globalThis;
  const offscreenCanvas = typeof OffscreenCanvas !== 'undefined';
  const sharedArrayBuffer = typeof SharedArrayBuffer !== 'undefined';
  const crossOriginIsolatedFlag =
    typeof crossOriginIsolated !== 'undefined' ? Boolean(crossOriginIsolated) : false;

  let opfs = false;
  try {
    opfs =
      hasNav &&
      Boolean(navigator.storage) &&
      typeof navigator.storage.getDirectory === 'function';
  } catch {
    opfs = false;
  }

  const [adapterLabel, codecs] = await Promise.all([
    readAdapterLabel(resolvedAdapter),
    Promise.all(CODEC_PROBES.map((spec) => probeCodecRow(spec, webCodecsDecode, webCodecsEncode))),
  ]);

  return {
    userAgentShort: parseShortUserAgent(),
    webgpu,
    adapterLabel,
    timestampQuery,
    shaderF16,
    maxStorageBindingMB,
    webCodecsDecode,
    webCodecsEncode,
    mediaStreamTrackProcessor,
    webrtcEncodedTransform,
    offscreenCanvas,
    sharedArrayBuffer,
    crossOriginIsolated: crossOriginIsolatedFlag,
    opfs,
    codecs,
  };
}
