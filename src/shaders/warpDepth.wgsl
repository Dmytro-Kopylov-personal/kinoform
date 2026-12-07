// Fast-lane backward optical-flow warp of depthTex between slow-lane depth updates.

struct WarpParams {
  width: u32,
  height: u32,
  advectGain: f32,
  enabled: f32,
};

@group(0) @binding(0) var<uniform> params: WarpParams;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var prevDepthTex: texture_2d<f32>;
@group(0) @binding(3) var flowTex: texture_2d<f32>;
@group(0) @binding(4) var nextDepthTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn warpDepth(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }

  let dims = vec2<f32>(f32(params.width), f32(params.height));
  let uv = (vec2<f32>(gid.xy) + 0.5) / dims;

  let flowSample = textureSampleLevel(flowTex, linearSampler, uv, 0.0);
  let v = flowSample.xy * params.advectGain * params.enabled;

  // Backward warp: sample where this pixel came from in the previous frame
  let srcUv = clamp(uv - v, vec2<f32>(0.0), vec2<f32>(1.0));
  let warped = textureSampleLevel(prevDepthTex, linearSampler, srcUv, 0.0);

  // Subtle motion-gated smoothing softens disocclusion seams
  let inv = 1.0 / dims;
  let dL = textureSampleLevel(prevDepthTex, linearSampler, clamp(srcUv - vec2<f32>(inv.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
  let dR = textureSampleLevel(prevDepthTex, linearSampler, clamp(srcUv + vec2<f32>(inv.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
  let dU = textureSampleLevel(prevDepthTex, linearSampler, clamp(srcUv - vec2<f32>(0.0, inv.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
  let dD = textureSampleLevel(prevDepthTex, linearSampler, clamp(srcUv + vec2<f32>(0.0, inv.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
  let avg = 0.25 * (dL + dR + dU + dD);
  let edgeMix = clamp(flowSample.z * 0.06, 0.0, 0.28) * params.enabled;
  let dOut = mix(warped.r, avg, edgeMix);

  textureStore(nextDepthTex, vec2<i32>(gid.xy), vec4<f32>(dOut, warped.g, warped.b + 1.0, warped.a * 0.96));
}
