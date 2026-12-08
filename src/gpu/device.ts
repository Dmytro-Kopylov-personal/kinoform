import * as ort from 'onnxruntime-web/webgpu';

export interface GpuContext {
  adapter: GPUAdapter;
  device: GPUDevice;
  canvasContext: GPUCanvasContext;
  presentationFormat: GPUTextureFormat;
  hasTimestampQuery: boolean;
  hasShaderF16: boolean;
}

export async function initWebGPU(canvas: HTMLCanvasElement): Promise<GpuContext> {
  if (!navigator.gpu) {
    throw new Error(
      'WebGPU is not available in this browser. Open Kinoform in Chrome/Edge 113+ or Safari 26+ with WebGPU enabled.',
    );
  }

  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: 'high-performance',
  });
  if (!adapter) {
    throw new Error('Could not acquire a WebGPU adapter on this system.');
  }

  const requiredFeatures: GPUFeatureName[] = [];
  const hasTimestampQuery = adapter.features.has('timestamp-query');
  const hasShaderF16 = adapter.features.has('shader-f16');

  if (hasTimestampQuery) requiredFeatures.push('timestamp-query');
  if (hasShaderF16) requiredFeatures.push('shader-f16');

  // Request generous buffer limits up to what the adapter supports so ORT WebGPU models fit cleanly.
  const requiredLimits: Record<string, number> = {
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    maxBufferSize: adapter.limits.maxBufferSize,
    maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
  };

  const device = await adapter.requestDevice({
    requiredFeatures,
    requiredLimits,
  });

  device.lost.then((info) => {
    console.error('[Kinoform] WebGPU device lost:', info.reason, info.message);
  });

  device.addEventListener('uncapturederror', (ev) => {
    console.error('[Kinoform] WebGPU uncaptured error:', ev.error.message);
  });

  // Share the exact same GPUDevice with ONNX Runtime WebGPU for zero-copy GPUBuffer IO-binding.
  ort.env.webgpu.device = device;
  ort.env.logLevel = 'warning';
  if (!self.crossOriginIsolated) {
    ort.env.wasm.numThreads = 1;
  }

  const canvasContext = canvas.getContext('webgpu');
  if (!canvasContext) {
    throw new Error('Failed to create a WebGPU canvas context.');
  }

  const presentationFormat = navigator.gpu.getPreferredCanvasFormat();
  canvasContext.configure({
    device,
    format: presentationFormat,
    alphaMode: 'opaque',
  });

  return {
    adapter,
    device,
    canvasContext,
    presentationFormat,
    hasTimestampQuery,
    hasShaderF16,
  };
}
