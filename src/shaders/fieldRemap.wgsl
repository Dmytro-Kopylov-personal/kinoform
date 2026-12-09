// DepthField / scalar field remap compute pass (320x180 rgba16float -> 320x180 rgba16float).
// Applies [lo, hi] smoothstep windowing, gamma shaping, optional inversion, posterization,
// and recomputes spatial gradients (dx, dy) in channels .gb so downstream optical shaders remain crisp.

struct RemapUniforms {
  lo: f32,
  hi: f32,
  gamma: f32,
  posterize: f32,
  invert: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

@group(0) @binding(0) var uSamp: sampler;
@group(0) @binding(1) var uIn: texture_2d<f32>;
@group(0) @binding(2) var<uniform> u: RemapUniforms;
@group(0) @binding(3) var uOut: texture_storage_2d<rgba16float, write>;

fn remapVal(raw: f32) -> f32 {
  let span = max(0.01, u.hi - u.lo);
  var v = clamp((raw - u.lo) / span, 0.0, 1.0);
  v = pow(v, max(0.15, u.gamma));
  if (u.invert != 0u) {
    v = 1.0 - v;
  }
  if (u.posterize >= 2.0) {
    v = floor(v * u.posterize + 0.5) / u.posterize;
  }
  return v;
}

@compute @workgroup_size(8, 8)
fn csMain(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(uOut);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }

  let texel = 1.0 / vec2<f32>(dims);
  let uv = (vec2<f32>(gid.xy) + 0.5) * texel;

  let c = textureSampleLevel(uIn, uSamp, uv, 0.0);
  let val = remapVal(c.r);

  let vx1 = remapVal(textureSampleLevel(uIn, uSamp, clamp(uv + vec2<f32>(texel.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r);
  let vx0 = remapVal(textureSampleLevel(uIn, uSamp, clamp(uv - vec2<f32>(texel.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r);
  let vy1 = remapVal(textureSampleLevel(uIn, uSamp, clamp(uv + vec2<f32>(0.0, texel.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r);
  let vy0 = remapVal(textureSampleLevel(uIn, uSamp, clamp(uv - vec2<f32>(0.0, texel.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r);

  let dx = (vx1 - vx0) * 0.5;
  let dy = (vy1 - vy0) * 0.5;
  textureStore(uOut, vec2<i32>(gid.xy), vec4<f32>(val, dx, dy, c.a));
}
