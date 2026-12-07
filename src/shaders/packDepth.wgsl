// Zero-copy CHW FP32 preprocessor: samples persistent frameTex, applies ImageNet mean/std,
// and writes directly into the GPUBuffer bound to ONNX Runtime WebGPU.

struct PreprocParams {
  modelWidth: u32,
  modelHeight: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: PreprocParams;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var srcFrame: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> tensorOut: array<f32>;

@compute @workgroup_size(8, 8)
fn packDepthInput(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = params.modelWidth;
  let h = params.modelHeight;
  if (gid.x >= w || gid.y >= h) {
    return;
  }
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(f32(w), f32(h));
  let rgb = textureSampleLevel(srcFrame, linearSampler, uv, 0.0).rgb;

  let mean = vec3<f32>(0.485, 0.456, 0.406);
  let invStd = vec3<f32>(1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225);
  let norm = (rgb - mean) * invStd;

  let planeSize = w * h;
  let idx = gid.y * w + gid.x;
  tensorOut[idx] = norm.r;
  tensorOut[planeSize + idx] = norm.g;
  tensorOut[2u * planeSize + idx] = norm.b;
}
