// Kinoform fullscreen render pass: expressive depth + optical-flow shaders & debug views.

struct RenderUniforms {
  time: f32,
  viewMode: u32,     // 0=refract, 1=contours, 2=kaleido, 3=depth, 4=flow, 5=source
  intensity: f32,
  aspect: f32,
};

@group(0) @binding(0) var<uniform> u: RenderUniforms;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var frameTex: texture_2d<f32>;
@group(0) @binding(3) var depthTex: texture_2d<f32>;
@group(0) @binding(4) var flowTex: texture_2d<f32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vsMain(@builtin(vertex_index) vid: u32) -> VsOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0),
  );
  let p = positions[vid];
  var out: VsOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

fn hsv2rgb(c: vec3<f32>) -> vec3<f32> {
  let k = vec4<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
  let p = abs(fract(c.xxx + k.xyz) * 6.0 - k.www);
  return c.z * mix(k.xxx, clamp(p - k.xxx, vec3<f32>(0.0), vec3<f32>(1.0)), c.y);
}

fn magmaPalette(t: f32) -> vec3<f32> {
  let x = clamp(t, 0.0, 1.0);
  let c0 = vec3<f32>(0.03, 0.02, 0.09);
  let c1 = vec3<f32>(0.34, 0.07, 0.43);
  let c2 = vec3<f32>(0.83, 0.25, 0.30);
  let c3 = vec3<f32>(0.99, 0.67, 0.25);
  let c4 = vec3<f32>(0.99, 0.96, 0.78);
  if (x < 0.25) { return mix(c0, c1, x * 4.0); }
  if (x < 0.50) { return mix(c1, c2, (x - 0.25) * 4.0); }
  if (x < 0.75) { return mix(c2, c3, (x - 0.50) * 4.0); }
  return mix(c3, c4, (x - 0.75) * 4.0);
}

fn depthGradient(uv: vec2<f32>) -> vec2<f32> {
  let eps = vec2<f32>(1.0 / 320.0, 1.0 / 180.0);
  let dL = textureSample(depthTex, linearSampler, clamp(uv - vec2<f32>(eps.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0))).r;
  let dR = textureSample(depthTex, linearSampler, clamp(uv + vec2<f32>(eps.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0))).r;
  let dU = textureSample(depthTex, linearSampler, clamp(uv - vec2<f32>(0.0, eps.y), vec2<f32>(0.0), vec2<f32>(1.0))).r;
  let dD = textureSample(depthTex, linearSampler, clamp(uv + vec2<f32>(0.0, eps.y), vec2<f32>(0.0), vec2<f32>(1.0))).r;
  return vec2<f32>(dR - dL, dD - dU);
}

@fragment
fn fsMain(in: VsOut) -> @location(0) vec4<f32> {
  let uv = in.uv;
  let depthSample = textureSample(depthTex, linearSampler, uv);
  let depth = depthSample.r;
  let flowSample = textureSample(flowTex, linearSampler, uv);
  let flow = flowSample.xy;
  let flowMag = flowSample.z;
  let grad = depthGradient(uv);

  // Mode 5: Raw Source
  if (u.viewMode == 5u) {
    let rgb = textureSample(frameTex, linearSampler, uv).rgb;
    return vec4<f32>(rgb, 1.0);
  }

  // Mode 3: Depth field debug view
  if (u.viewMode == 3u) {
    let col = magmaPalette(depth);
    return vec4<f32>(col, 1.0);
  }

  // Mode 4: Optical flow wheel debug view
  if (u.viewMode == 4u) {
    let angle = atan2(flow.y, flow.x);
    let hue = fract(angle / 6.2831853 + 1.0);
    let val = clamp(flowMag * 0.25, 0.0, 1.0);
    let col = hsv2rgb(vec3<f32>(hue, 0.88, val));
    return vec4<f32>(col, 1.0);
  }

  // Mode 0: Kinoform Optical Refraction (glassy chromatic dispersion + Fresnel depth contours)
  if (u.viewMode == 0u) {
    let normal = normalize(vec3<f32>(-grad.x * 5.0, -grad.y * 5.0, 0.35));
    let refractVec = normal.xy * (0.045 * u.intensity) + flow * (1.8 * u.intensity);

    let uvR = clamp(uv + refractVec * 1.18, vec2<f32>(0.0), vec2<f32>(1.0));
    let uvG = clamp(uv + refractVec * 1.00, vec2<f32>(0.0), vec2<f32>(1.0));
    let uvB = clamp(uv + refractVec * 0.82, vec2<f32>(0.0), vec2<f32>(1.0));

    let r = textureSample(frameTex, linearSampler, uvR).r;
    let g = textureSample(frameTex, linearSampler, uvG).g;
    let b = textureSample(frameTex, linearSampler, uvB).b;
    var col = vec3<f32>(r, g, b);

    // Subtle iridescent rim highlight along steep depth edges & fast motion
    let edge = clamp(length(grad) * 6.5, 0.0, 1.0);
    let specPhase = depth * 6.2831 + u.time * 0.6;
    let irid = 0.5 + 0.5 * cos(specPhase + vec3<f32>(0.0, 2.1, 4.2));
    col = col + irid * edge * (0.45 * u.intensity);
    col = col + vec3<f32>(0.25, 0.78, 0.95) * clamp(flowMag * 0.06, 0.0, 0.45) * u.intensity;

    // Gentle atmospheric depth tint for far background
    col = mix(col * vec3<f32>(0.78, 0.84, 0.96), col, smoothstep(0.05, 0.65, depth));
    return vec4<f32>(col, 1.0);
  }

  // Mode 1: Topographic Depth Contours (editorial cartography + flow shimmer)
  if (u.viewMode == 1u) {
    let base = textureSample(frameTex, linearSampler, uv).rgb;
    let luma = dot(base, vec3<f32>(0.299, 0.587, 0.114));
    let darkBase = mix(vec3<f32>(0.03, 0.04, 0.06), base * 0.35, 0.6);

    let freq = 18.0 + 10.0 * u.intensity;
    let dPhase = depth * freq + dot(flow, vec2<f32>(18.0, 18.0));
    let line = abs(fract(dPhase - 0.5) - 0.5) / max(fwidth(dPhase), 0.015);
    let contour = 1.0 - smoothstep(0.55, 1.45, line);

    let tint = mix(vec3<f32>(0.20, 0.78, 0.88), vec3<f32>(1.0, 0.52, 0.28), depth);
    let glow = clamp(flowMag * 0.14, 0.0, 1.0);
    let col = darkBase + tint * contour * (0.85 + 0.4 * luma) + vec3<f32>(0.95, 0.95, 1.0) * contour * glow * 0.4;
    return vec4<f32>(col, 1.0);
  }

  // Mode 2: Kinoform Kaleidoscope (depth + flow modulated polar symmetry)
  let centered = (uv - 0.5) * vec2<f32>(u.aspect, 1.0);
  let radius = length(centered);
  var angle = atan2(centered.y, centered.x) + u.time * 0.12 + (depth - 0.5) * 1.4 * u.intensity;

  let slices = 6.0;
  let sector = 6.2831853 / slices;
  angle = abs(fract(angle / sector) - 0.5) * sector;

  let warpedR = radius * (1.0 - 0.18 * depth * u.intensity) + flowMag * 0.008 * u.intensity;
  let sampleUv = clamp(
    vec2<f32>(cos(angle), sin(angle)) * warpedR / vec2<f32>(u.aspect, 1.0) + 0.5 + flow * u.intensity,
    vec2<f32>(0.0),
    vec2<f32>(1.0),
  );

  let kCol = textureSample(frameTex, linearSampler, sampleUv).rgb;
  let kDepth = textureSample(depthTex, linearSampler, sampleUv).r;
  let accent = magmaPalette(kDepth) * 0.28 * u.intensity;
  return vec4<f32>(kCol + accent, 1.0);
}
