// Present shader for composable render-graph output & live 6-tile Contact Sheet breakdown.
// mode = 0: Fullscreen ACES-filmic tone-mapped presentation of Tile 0 (final graph output)
// mode = 1: 3x2 Contact Sheet showing up to 6 intermediate GPU buffers with clean hairline dividers.

struct PresentUniforms {
  mode: u32,
  tileCount: u32,
  exposure: f32,
  _pad: f32,
  // Per-tile visualization hint: 0=RGB, 1=FlowVec, 2=DepthMono, 3=MaskMono
  tileKinds0: vec4<u32>,
  tileKinds1: vec4<u32>,
};

@group(0) @binding(0) var uSamp: sampler;
@group(0) @binding(1) var uTile0: texture_2d<f32>;
@group(0) @binding(2) var uTile1: texture_2d<f32>;
@group(0) @binding(3) var uTile2: texture_2d<f32>;
@group(0) @binding(4) var uTile3: texture_2d<f32>;
@group(0) @binding(5) var uTile4: texture_2d<f32>;
@group(0) @binding(6) var uTile5: texture_2d<f32>;
@group(0) @binding(7) var<uniform> u: PresentUniforms;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vsMain(@builtin(vertex_index) vid: u32) -> VsOut {
  var p = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -3.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>( 3.0,  1.0)
  );
  var out: VsOut;
  out.pos = vec4<f32>(p[vid], 0.0, 1.0);
  out.uv = vec2<f32>(p[vid].x * 0.5 + 0.5, 0.5 - p[vid].y * 0.5);
  return out;
}

fn toneMap(c: vec3<f32>) -> vec3<f32> {
  let x = max(c, vec3<f32>(0.0)) * u.exposure;
  return (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
}

fn visualize(raw: vec4<f32>, kind: u32) -> vec3<f32> {
  if (kind == 1u) {
    // Flow vector field visualization (amber/cobalt directional hue)
    let mag = clamp(length(raw.xy) * 28.0, 0.0, 1.0);
    let ang = atan2(raw.y, raw.x);
    let hue = 0.5 + 0.5 * cos(ang + vec3<f32>(0.0, 2.1, 4.2));
    return mix(vec3<f32>(0.07, 0.07, 0.065), hue, mag);
  }
  if (kind == 2u) {
    // Depth warm archival ramp
    let d = clamp(raw.r, 0.0, 1.0);
    return mix(vec3<f32>(0.08, 0.14, 0.19), vec3<f32>(0.94, 0.87, 0.72), d);
  }
  if (kind == 3u) {
    // Mask alpha matte
    let m = clamp(raw.r, 0.0, 1.0);
    return vec3<f32>(m * 0.96, m * 0.94, m * 0.90);
  }
  return toneMap(raw.rgb);
}

fn tileKind(idx: u32) -> u32 {
  if (idx == 0u) { return u.tileKinds0.x; }
  if (idx == 1u) { return u.tileKinds0.y; }
  if (idx == 2u) { return u.tileKinds0.z; }
  if (idx == 3u) { return u.tileKinds0.w; }
  if (idx == 4u) { return u.tileKinds1.x; }
  return u.tileKinds1.y;
}

@fragment
fn fsMain(in: VsOut) -> @location(0) vec4<f32> {
  if (u.mode == 2u) {
    // Raw un-tonemapped passthrough (used for ROI neural cascade OffscreenCanvas snapshots)
    let raw = textureSampleLevel(uTile0, uSamp, in.uv, 0.0).rgb;
    return vec4<f32>(clamp(raw, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
  }
  if (u.mode == 0u) {
    let col = textureSampleLevel(uTile0, uSamp, in.uv, 0.0).rgb;
    return vec4<f32>(toneMap(col), 1.0);
  }

  // 3 columns x 2 rows contact sheet
  let cols = 3.0;
  let rows = 2.0;
  let gx = floor(in.uv.x * cols);
  let gy = floor(in.uv.y * rows);
  let localUv = vec2<f32>(fract(in.uv.x * cols), fract(in.uv.y * rows));
  let idx = u32(gy * cols + gx);

  // Crisp hairline borders between contact-sheet plates
  let border = localUv.x < 0.008 || localUv.x > 0.992 || localUv.y < 0.012 || localUv.y > 0.988;
  if (border) {
    return vec4<f32>(0.22, 0.21, 0.19, 1.0);
  }

  if (idx >= u.tileCount) {
    return vec4<f32>(0.08, 0.08, 0.075, 1.0);
  }

  var sampleVal = vec4<f32>(0.0);
  if (idx == 0u) { sampleVal = textureSampleLevel(uTile0, uSamp, localUv, 0.0); }
  else if (idx == 1u) { sampleVal = textureSampleLevel(uTile1, uSamp, localUv, 0.0); }
  else if (idx == 2u) { sampleVal = textureSampleLevel(uTile2, uSamp, localUv, 0.0); }
  else if (idx == 3u) { sampleVal = textureSampleLevel(uTile3, uSamp, localUv, 0.0); }
  else if (idx == 4u) { sampleVal = textureSampleLevel(uTile4, uSamp, localUv, 0.0); }
  else { sampleVal = textureSampleLevel(uTile5, uSamp, localUv, 0.0); }

  return vec4<f32>(visualize(sampleVal, tileKind(idx)), 1.0);
}
