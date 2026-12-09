// Stackable WebGPU compute shader layer (Texture2D -> Texture2D).
// Supports 8 composable optical / image-processing passes:
//   0 = refract    : Depth-gradient & flow refractive lens with RGB dispersion
//   1 = chromatic  : Radial + flow-driven prism chromatic aberration
//   2 = dof        : Depth-of-field variable-radius Vogel-disk bokeh blur
//   3 = sobel      : Luminance + depth-discontinuity architectural ink edges
//   4 = kawase     : Dual-offset Kawase bloom/diffusion blur
//   5 = dither     : Ordered 4x4 Bayer optical print / halftone dither
//   6 = normalMap  : Surface normals + specular rim lighting derived from DepthField
//   7 = filmGrade  : Archival warm/cobalt split-tone + micro-grain + vignette

struct EffectUniforms {
  mode: u32,
  hasDepth: u32,
  hasFlow: u32,
  hasMask: u32,
  strength: f32,
  paramA: f32,
  paramB: f32,
  time: f32,
};

@group(0) @binding(0) var uSamp: sampler;
@group(0) @binding(1) var uIn: texture_2d<f32>;
@group(0) @binding(2) var uDepth: texture_2d<f32>;
@group(0) @binding(3) var uFlow: texture_2d<f32>;
@group(0) @binding(4) var uMask: texture_2d<f32>;
@group(0) @binding(5) var<uniform> u: EffectUniforms;
@group(0) @binding(6) var uOut: texture_storage_2d<rgba16float, write>;

fn clampUv(uv: vec2<f32>) -> vec2<f32> {
  return clamp(uv, vec2<f32>(0.001), vec2<f32>(0.999));
}

fn luma(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn hash21(p: vec2<f32>) -> f32 {
  let p3 = fract(vec3<f32>(p.xyx) * 0.1031);
  let d = dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * d);
}

fn bayer4(coord: vec2<u32>) -> f32 {
  let x = coord.x & 3u;
  let y = coord.y & 3u;
  let idx = y * 4u + x;
  let m = array<f32, 16>(
    0.0,  8.0,  2.0, 10.0,
   12.0,  4.0, 14.0,  6.0,
    3.0, 11.0,  1.0,  9.0,
   15.0,  7.0, 13.0,  5.0
  );
  return (m[idx] + 0.5) / 16.0;
}

@compute @workgroup_size(8, 8)
fn csMain(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(uOut);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }

  let texel = 1.0 / vec2<f32>(dims);
  let uv = (vec2<f32>(gid.xy) + 0.5) * texel;

  let base = textureSampleLevel(uIn, uSamp, uv, 0.0).rgb;
  let depthSample = textureSampleLevel(uDepth, uSamp, uv, 0.0);
  let flowSample = textureSampleLevel(uFlow, uSamp, uv, 0.0);
  let maskVal = select(1.0, clamp(textureSampleLevel(uMask, uSamp, uv, 0.0).r, 0.0, 1.0), u.hasMask != 0u);

  var outCol = base;

  if (u.mode == 0u) {
    // Refract: optical phase lens from depth gradient + flow
    var grad = vec2<f32>(0.0);
    if (u.hasDepth != 0u) {
      grad = depthSample.gb;
    } else {
      let lx = luma(textureSampleLevel(uIn, uSamp, clampUv(uv + vec2<f32>(texel.x * 2.0, 0.0)), 0.0).rgb) -
               luma(textureSampleLevel(uIn, uSamp, clampUv(uv - vec2<f32>(texel.x * 2.0, 0.0)), 0.0).rgb);
      let ly = luma(textureSampleLevel(uIn, uSamp, clampUv(uv + vec2<f32>(0.0, texel.y * 2.0)), 0.0).rgb) -
               luma(textureSampleLevel(uIn, uSamp, clampUv(uv - vec2<f32>(0.0, texel.y * 2.0)), 0.0).rgb);
      grad = vec2<f32>(lx, ly) * 2.2;
    }
    let flowVec = select(vec2<f32>(0.0), flowSample.xy, u.hasFlow != 0u);
    let disp = grad * (0.045 * u.strength) + flowVec * (0.45 * u.paramB);
    let ca = 1.0 + u.paramA * 0.45;
    let r = textureSampleLevel(uIn, uSamp, clampUv(uv + disp * ca), 0.0).r;
    let g = textureSampleLevel(uIn, uSamp, clampUv(uv + disp), 0.0).g;
    let b = textureSampleLevel(uIn, uSamp, clampUv(uv + disp / ca), 0.0).b;
    let caustic = smoothstep(0.06, 0.35, length(grad)) * 0.14 * u.strength;
    outCol = vec3<f32>(r, g, b) + vec3<f32>(0.92, 0.85, 0.72) * caustic;
  } else if (u.mode == 1u) {
    // Chromatic Dispersion: radial + flow prism split
    let centered = uv - vec2<f32>(0.5);
    let flowBias = select(vec2<f32>(0.0), flowSample.xy * 1.4, u.hasFlow != 0u);
    let shift = (centered * (0.024 * u.strength) + flowBias * (0.04 * u.paramA));
    let r = textureSampleLevel(uIn, uSamp, clampUv(uv + shift), 0.0).r;
    let g = textureSampleLevel(uIn, uSamp, uv, 0.0).g;
    let b = textureSampleLevel(uIn, uSamp, clampUv(uv - shift), 0.0).b;
    outCol = vec3<f32>(r, g, b);
  } else if (u.mode == 2u) {
    // Depth of Field: 12-tap Vogel spiral bokeh driven by DepthField focus plane (paramA)
    let focusPlane = u.paramA;
    let depthVal = select(length(uv - vec2<f32>(0.5)) * 1.4, depthSample.r, u.hasDepth != 0u);
    let coc = clamp(abs(depthVal - focusPlane) * (1.8 + u.paramB * 2.5), 0.0, 1.0) * u.strength;
    let maxRadius = texel * (16.0 * coc);
    var accum = base;
    var wSum = 1.0;
    let golden = 2.39996323;
    for (var i = 1; i <= 12; i = i + 1) {
      let fi = f32(i);
      let r = sqrt(fi / 12.0);
      let ang = fi * golden;
      let offset = vec2<f32>(cos(ang), sin(ang)) * r * maxRadius;
      let tap = textureSampleLevel(uIn, uSamp, clampUv(uv + offset), 0.0).rgb;
      let w = 1.0 + max(0.0, luma(tap) - 0.65) * 1.8;
      accum += tap * w;
      wSum += w;
    }
    outCol = accum / wSum;
  } else if (u.mode == 3u) {
    // Sobel: luminance + depth edge ink extraction
    let dx = vec2<f32>(texel.x * (1.0 + u.paramA * 2.0), 0.0);
    let dy = vec2<f32>(0.0, texel.y * (1.0 + u.paramA * 2.0));
    let tl = luma(textureSampleLevel(uIn, uSamp, clampUv(uv - dx - dy), 0.0).rgb);
    let tc = luma(textureSampleLevel(uIn, uSamp, clampUv(uv - dy), 0.0).rgb);
    let tr = luma(textureSampleLevel(uIn, uSamp, clampUv(uv + dx - dy), 0.0).rgb);
    let ml = luma(textureSampleLevel(uIn, uSamp, clampUv(uv - dx), 0.0).rgb);
    let mr = luma(textureSampleLevel(uIn, uSamp, clampUv(uv + dx), 0.0).rgb);
    let bl = luma(textureSampleLevel(uIn, uSamp, clampUv(uv - dx + dy), 0.0).rgb);
    let bc = luma(textureSampleLevel(uIn, uSamp, clampUv(uv + dy), 0.0).rgb);
    let br = luma(textureSampleLevel(uIn, uSamp, clampUv(uv + dx + dy), 0.0).rgb);
    let gx = -tl - 2.0 * ml - bl + tr + 2.0 * mr + br;
    let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
    var edge = sqrt(gx * gx + gy * gy);
    if (u.hasDepth != 0u) {
      edge = max(edge, length(depthSample.gb) * 2.4);
    }
    let ink = smoothstep(0.12 + u.paramB * 0.4, 0.55 + u.paramB * 0.4, edge * (0.8 + u.strength));
    let paperTone = vec3<f32>(0.95, 0.93, 0.89);
    let inkTone = vec3<f32>(0.09, 0.14, 0.19);
    outCol = mix(mix(base, paperTone, u.paramB * 0.85), inkTone, ink);
  } else if (u.mode == 4u) {
    // Kawase diffusion / halation blur
    let rad = texel * (1.5 + u.strength * 10.0);
    let c0 = textureSampleLevel(uIn, uSamp, clampUv(uv + vec2<f32>( rad.x,  rad.y)), 0.0).rgb;
    let c1 = textureSampleLevel(uIn, uSamp, clampUv(uv + vec2<f32>(-rad.x,  rad.y)), 0.0).rgb;
    let c2 = textureSampleLevel(uIn, uSamp, clampUv(uv + vec2<f32>( rad.x, -rad.y)), 0.0).rgb;
    let c3 = textureSampleLevel(uIn, uSamp, clampUv(uv + vec2<f32>(-rad.x, -rad.y)), 0.0).rgb;
    let c4 = textureSampleLevel(uIn, uSamp, clampUv(uv + vec2<f32>( rad.x * 2.0, 0.0)), 0.0).rgb;
    let c5 = textureSampleLevel(uIn, uSamp, clampUv(uv - vec2<f32>( rad.x * 2.0, 0.0)), 0.0).rgb;
    let c6 = textureSampleLevel(uIn, uSamp, clampUv(uv + vec2<f32>(0.0,  rad.y * 2.0)), 0.0).rgb;
    let c7 = textureSampleLevel(uIn, uSamp, clampUv(uv - vec2<f32>(0.0,  rad.y * 2.0)), 0.0).rgb;
    let blurred = (base * 2.0 + c0 + c1 + c2 + c3 + (c4 + c5 + c6 + c7) * 0.5) / 8.0;
    let bloom = max(blurred - vec3<f32>(u.paramA), vec3<f32>(0.0)) * (1.2 * u.paramB);
    outCol = mix(base, blurred, clamp(u.strength * 0.75, 0.0, 1.0)) + bloom;
  } else if (u.mode == 5u) {
    // Ordered Bayer 4x4 optical print / risograph dither
    let levels = max(2.0, 2.0 + floor((1.0 - clamp(u.strength * 0.5, 0.0, 0.95)) * 6.0));
    let threshold = (bayer4(gid.xy) - 0.5) / levels;
    let quant = clamp(floor((base + threshold) * levels + 0.5) / levels, vec3<f32>(0.0), vec3<f32>(1.0));
    let mono = step(bayer4(gid.xy), luma(base) + (u.paramA - 0.5) * 0.4);
    let riso = mix(vec3<f32>(0.11, 0.27, 0.38), vec3<f32>(0.96, 0.94, 0.89), mono);
    outCol = mix(quant, riso, u.paramB);
  } else if (u.mode == 6u) {
    // Depth Normal Map & Specular Relief Lighting
    var gx = 0.0;
    var gy = 0.0;
    if (u.hasDepth != 0u) {
      gx = depthSample.g * (4.0 + u.strength * 8.0);
      gy = depthSample.b * (4.0 + u.strength * 8.0);
    } else {
      gx = (luma(textureSampleLevel(uIn, uSamp, clampUv(uv + vec2<f32>(texel.x * 2.0, 0.0)), 0.0).rgb) -
            luma(textureSampleLevel(uIn, uSamp, clampUv(uv - vec2<f32>(texel.x * 2.0, 0.0)), 0.0).rgb)) * (6.0 * u.strength);
      gy = (luma(textureSampleLevel(uIn, uSamp, clampUv(uv + vec2<f32>(0.0, texel.y * 2.0)), 0.0).rgb) -
            luma(textureSampleLevel(uIn, uSamp, clampUv(uv - vec2<f32>(0.0, texel.y * 2.0)), 0.0).rgb)) * (6.0 * u.strength);
    }
    let n = normalize(vec3<f32>(-gx, -gy, 1.0));
    let lightAngle = u.time * 0.6 + u.paramA * 6.28318;
    let lDir = normalize(vec3<f32>(cos(lightAngle) * 0.7, sin(lightAngle) * 0.7, 0.65));
    let diff = max(dot(n, lDir), 0.0);
    let hVec = normalize(lDir + vec3<f32>(0.0, 0.0, 1.0));
    let spec = pow(max(dot(n, hVec), 0.0), 28.0) * 0.75;
    let normalVis = n * 0.5 + 0.5;
    let lit = base * (0.32 + 0.88 * diff) + vec3<f32>(0.98, 0.90, 0.76) * spec;
    outCol = mix(lit, normalVis, u.paramB);
  } else {
    // Film Grade: archival split-tone, S-curve contrast, subtle micro-grain & vignette
    let contrast = 0.85 + u.strength * 0.45;
    var c = (base - 0.5) * contrast + 0.5;
    let l = luma(c);
    let shadowTint = vec3<f32>(0.12, 0.25, 0.34);
    let highTint = vec3<f32>(0.98, 0.91, 0.78);
    c = mix(c, c * mix(shadowTint * 2.2, highTint * 1.15, smoothstep(0.15, 0.85, l)), u.paramA * 0.55);
    let grain = (hash21(vec2<f32>(gid.xy) + fract(u.time * 37.0) * 100.0) - 0.5) * (0.08 * u.paramB);
    let vig = 1.0 - dot(uv - 0.5, uv - 0.5) * (0.55 + u.strength * 0.45);
    outCol = clamp((c + grain) * vig, vec3<f32>(0.0), vec3<f32>(1.5));
  }

  let finalCol = mix(base, outCol, maskVal);
  textureStore(uOut, vec2<i32>(gid.xy), vec4<f32>(finalCol, 1.0));
}
