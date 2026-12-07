// Multi-frame optical flow composition pass.
// Tracks cumulative UV displacement from an anchor/snapshot frame T up to current frame T + k
// via backward-warped composition: total(uv) = f(uv) + prevAccum(uv - f(uv)).

struct AccumParams {
  width: u32,
  height: u32,
  reset: u32,
  gain: f32,
};

@group(0) @binding(0) var<uniform> params: AccumParams;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var prevAccum: texture_2d<f32>;
@group(0) @binding(3) var stepFlow: texture_2d<f32>;
@group(0) @binding(4) var nextAccum: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn accumulateFlow(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }

  if (params.reset != 0u) {
    textureStore(nextAccum, vec2<i32>(gid.xy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
    return;
  }

  let dims = vec2<f32>(f32(params.width), f32(params.height));
  let uv = (vec2<f32>(gid.xy) + 0.5) / dims;

  let f = textureSampleLevel(stepFlow, linearSampler, uv, 0.0).xy * params.gain;
  let backUv = clamp(uv - f, vec2<f32>(0.0), vec2<f32>(1.0));
  let prev = textureSampleLevel(prevAccum, linearSampler, backUv, 0.0).xy;
  let total = clamp(f + prev, vec2<f32>(-0.25), vec2<f32>(0.25));

  textureStore(nextAccum, vec2<i32>(gid.xy), vec4<f32>(total.x, total.y, length(total), 1.0));
}
