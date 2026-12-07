// Anchor-based depth temporal sync and single-hop optical-flow projection.
// - catchUpAnchor: warps freshly arrived depth (frame T) once by inFlightAccumFlow (T -> T+k)
//   to create a crisp caught-up anchor depth aligned with the current video frame.
// - projectDepth: warps the crisp anchor depth once by sinceAnchorFlow (zero recursive blur)
//   and crossfades smoothly with prevDisplayTex to eliminate any pop on anchor updates.

struct WarpParams {
  width: u32,
  height: u32,
  advectGain: f32,
  blendAlpha: f32,
};

@group(0) @binding(0) var<uniform> params: WarpParams;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var srcDepthTex: texture_2d<f32>;
@group(0) @binding(3) var accumFlowTex: texture_2d<f32>;
@group(0) @binding(4) var prevDisplayTex: texture_2d<f32>;
@group(0) @binding(5) var dstDepthTex: texture_storage_2d<rgba16float, write>;

// Edge-preserving depth sample: uses sub-pixel bilinear filtering on smooth surfaces
// (clamped to the local 2x2 texel min/max) and snaps toward the nearest texel across
// sharp depth discontinuities to prevent mid-air interpolated halos.
fn sampleDepthEdgePreserving(tex: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
  let srcDimsU = textureDimensions(tex, 0);
  let srcDims = vec2<f32>(srcDimsU);
  let maxCoord = max(vec2<i32>(srcDimsU) - vec2<i32>(1), vec2<i32>(0));

  let clampedUv = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
  let lin = textureSampleLevel(tex, linearSampler, clampedUv, 0.0);

  let texelPos = clampedUv * srcDims - vec2<f32>(0.5);
  let base = vec2<i32>(floor(texelPos));
  let c00 = clamp(base, vec2<i32>(0), maxCoord);
  let c10 = clamp(base + vec2<i32>(1, 0), vec2<i32>(0), maxCoord);
  let c01 = clamp(base + vec2<i32>(0, 1), vec2<i32>(0), maxCoord);
  let c11 = clamp(base + vec2<i32>(1, 1), vec2<i32>(0), maxCoord);

  let s00 = textureLoad(tex, c00, 0);
  let s10 = textureLoad(tex, c10, 0);
  let s01 = textureLoad(tex, c01, 0);
  let s11 = textureLoad(tex, c11, 0);

  let dMin = min(min(s00.r, s10.r), min(s01.r, s11.r));
  let dMax = max(max(s00.r, s10.r), max(s01.r, s11.r));
  let span = dMax - dMin;

  let nearestCoord = clamp(vec2<i32>(floor(clampedUv * srcDims)), vec2<i32>(0), maxCoord);
  let nearest = textureLoad(tex, nearestCoord, 0);

  let edgeWeight = smoothstep(0.06, 0.16, span);
  let clampedLin = clamp(lin.r, dMin, dMax);
  let d = mix(clampedLin, nearest.r, edgeWeight);

  return vec4<f32>(
    d,
    mix(lin.g, nearest.g, edgeWeight),
    lin.b,
    mix(lin.a, nearest.a, edgeWeight),
  );
}

@compute @workgroup_size(8, 8)
fn catchUpAnchor(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }

  let dims = vec2<f32>(f32(params.width), f32(params.height));
  let uv = (vec2<f32>(gid.xy) + 0.5) / dims;

  let accumFlow = textureSampleLevel(accumFlowTex, linearSampler, uv, 0.0).xy;
  let v = clamp(accumFlow * params.advectGain, vec2<f32>(-0.25), vec2<f32>(0.25));

  // Single-hop backward warp of raw/unpacked frame-T depth up to current frame T + k
  let srcUv = clamp(uv - v, vec2<f32>(0.0), vec2<f32>(1.0));
  let caughtUp = sampleDepthEdgePreserving(srcDepthTex, srcUv);

  // Keep binding(4) statically referenced so both entry points share an identical bind group layout
  let hasPrev = textureDimensions(prevDisplayTex, 0).x > 0u;
  let outVal = select(caughtUp, caughtUp, hasPrev);

  textureStore(dstDepthTex, vec2<i32>(gid.xy), outVal);
}

@compute @workgroup_size(8, 8)
fn projectDepth(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }

  let dims = vec2<f32>(f32(params.width), f32(params.height));
  let uv = (vec2<f32>(gid.xy) + 0.5) / dims;

  let accumFlow = textureSampleLevel(accumFlowTex, linearSampler, uv, 0.0).xy;
  let v = clamp(accumFlow * params.advectGain, vec2<f32>(-0.25), vec2<f32>(0.25));

  // Single-hop backward warp directly from crisp anchor depth (no recursive blur)
  let srcUv = clamp(uv - v, vec2<f32>(0.0), vec2<f32>(1.0));
  let warpedAnchor = sampleDepthEdgePreserving(srcDepthTex, srcUv);

  // Smooth temporal crossfade against previous displayed depth suppresses anchor-update pops
  let prevWarped = textureSampleLevel(prevDisplayTex, linearSampler, uv, 0.0);
  let alpha = clamp(params.blendAlpha, 0.0, 1.0);
  let outVal = select(mix(prevWarped, warpedAnchor, alpha), warpedAnchor, alpha >= 0.999);

  textureStore(dstDepthTex, vec2<i32>(gid.xy), outVal);
}
