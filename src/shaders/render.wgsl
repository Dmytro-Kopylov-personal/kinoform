// Kinoform fullscreen render pass: gallery-grade depth + optical-flow shaders & diagnostic views.

struct RenderUniforms {
  time: f32,
  viewMode: u32,     // 0=refract, 1=contours, 2=kaleido, 3=depth, 4=flow, 5=source, 6=split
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

fn luma709(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn hsv2rgb(c: vec3<f32>) -> vec3<f32> {
  let k = vec4<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
  let p = abs(fract(c.xxx + k.xyz) * 6.0 - k.www);
  return c.z * mix(k.xxx, clamp(p - k.xxx, vec3<f32>(0.0), vec3<f32>(1.0)), c.y);
}

fn magmaPalette(t: f32) -> vec3<f32> {
  let x = clamp(t, 0.0, 1.0);
  let c0 = vec3<f32>(0.015, 0.012, 0.055);
  let c1 = vec3<f32>(0.280, 0.055, 0.420);
  let c2 = vec3<f32>(0.735, 0.215, 0.330);
  let c3 = vec3<f32>(0.975, 0.585, 0.245);
  let c4 = vec3<f32>(0.988, 0.960, 0.775);

  if (x < 0.25) { return mix(c0, c1, smoothstep(0.0, 0.25, x)); }
  if (x < 0.50) { return mix(c1, c2, smoothstep(0.25, 0.50, x)); }
  if (x < 0.75) { return mix(c2, c3, smoothstep(0.50, 0.75, x)); }
  return mix(c3, c4, smoothstep(0.75, 1.0, x));
}

// 3x3 Sobel filter over depthTex for smooth, low-noise surface normals and edges.
// Must only be invoked in uniform control flow.
fn sobelDepthGradient(uv: vec2<f32>) -> vec2<f32> {
  let dims = vec2<f32>(textureDimensions(depthTex));
  let eps = 1.0 / max(dims, vec2<f32>(1.0));
  let lo = vec2<f32>(0.0);
  let hi = vec2<f32>(1.0);

  let tl = textureSample(depthTex, linearSampler, clamp(uv + vec2<f32>(-eps.x, -eps.y), lo, hi)).r;
  let tc = textureSample(depthTex, linearSampler, clamp(uv + vec2<f32>(   0.0, -eps.y), lo, hi)).r;
  let tr = textureSample(depthTex, linearSampler, clamp(uv + vec2<f32>( eps.x, -eps.y), lo, hi)).r;

  let ml = textureSample(depthTex, linearSampler, clamp(uv + vec2<f32>(-eps.x,    0.0), lo, hi)).r;
  let mr = textureSample(depthTex, linearSampler, clamp(uv + vec2<f32>( eps.x,    0.0), lo, hi)).r;

  let bl = textureSample(depthTex, linearSampler, clamp(uv + vec2<f32>(-eps.x,  eps.y), lo, hi)).r;
  let bc = textureSample(depthTex, linearSampler, clamp(uv + vec2<f32>(   0.0,  eps.y), lo, hi)).r;
  let br = textureSample(depthTex, linearSampler, clamp(uv + vec2<f32>( eps.x,  eps.y), lo, hi)).r;

  let gx = (-tl + tr - 2.0 * ml + 2.0 * mr - bl + br) * 0.25;
  let gy = (-tl - 2.0 * tc - tr + bl + 2.0 * bc + br) * 0.25;
  return vec2<f32>(gx, gy);
}

// Anti-aliased isoline kernel with flat-region suppression and Nyquist anti-moire rolloff.
// Caller computes fw = fwidth(phase) in uniform control flow.
fn contourLine(phase: f32, fw: f32, halfWidth: f32) -> f32 {
  let dist = abs(fract(phase - 0.5) - 0.5);
  let px = dist / max(fw, 0.0025);
  let aa = 1.0 - smoothstep(halfWidth, halfWidth + 1.05, px);
  let flatMask = smoothstep(0.0008, 0.006, fw);
  let nyquistMask = 1.0 - smoothstep(0.55, 1.15, fw);
  return aa * flatMask * nyquistMask;
}

@fragment
fn fsMain(in: VsOut) -> @location(0) vec4<f32> {
  let uv = in.uv;
  let depth = textureSample(depthTex, linearSampler, uv).r;
  let flowSample = textureSample(flowTex, linearSampler, uv);
  let flow = flowSample.xy;
  let flowMag = flowSample.z;

  // All branches below switch strictly on uniform u.viewMode, preserving WGSL uniform control flow.
  switch (u.viewMode) {
    // Mode 0: Optical Glass Refraction (3x3 Sobel normals, restrained lens warp, edge-only prism)
    case 0u: {
      let grad = sobelDepthGradient(uv);
      let gradMag = length(grad);
      let normal = normalize(vec3<f32>(-grad.x * 4.5, -grad.y * 4.5, 0.42));

      // Restrained lens refraction + cleanly clamped optical-flow shimmer
      let lensOffset = normal.xy * (0.026 * u.intensity);
      let rawFlowOffset = flow * (0.32 * u.intensity);
      let flowLen = length(rawFlowOffset);
      let maxFlowOffset = 0.012 * u.intensity;
      let flowOffset = select(
        rawFlowOffset,
        rawFlowOffset * (maxFlowOffset / max(flowLen, 1e-5)),
        flowLen > maxFlowOffset,
      );
      let baseOffset = lensOffset + flowOffset;

      // Delicate prismatic dispersion restricted to steep depth boundaries
      let edgeMask = smoothstep(0.012, 0.075, gradMag);
      let dispDir = normal.xy * (0.0085 * u.intensity * edgeMask);

      let uvR = clamp(uv + baseOffset + dispDir, vec2<f32>(0.0), vec2<f32>(1.0));
      let uvG = clamp(uv + baseOffset,           vec2<f32>(0.0), vec2<f32>(1.0));
      let uvB = clamp(uv + baseOffset - dispDir, vec2<f32>(0.0), vec2<f32>(1.0));

      let r = textureSample(frameTex, linearSampler, uvR).r;
      let g = textureSample(frameTex, linearSampler, uvG).g;
      let b = textureSample(frameTex, linearSampler, uvB).b;
      var col = vec3<f32>(r, g, b);

      // Soft Fresnel rim lighting along optical depth contours
      let ndotv = clamp(normal.z, 0.0, 1.0);
      let fresnel = pow(max(1.0 - ndotv, 0.0001), 2.4) * edgeMask;
      let specPhase = depth * 4.2 + u.time * 0.25;
      let prismTint = mix(
        vec3<f32>(0.88, 0.94, 1.0),
        0.55 + 0.45 * cos(specPhase + vec3<f32>(0.0, 1.9, 3.8)),
        0.45,
      );
      col = col + prismTint * fresnel * (0.42 * u.intensity);

      // Subtle velocity sheen
      let shimmer = smoothstep(0.4, 5.0, flowMag) * (0.06 * u.intensity);
      col = col + vec3<f32>(0.55, 0.82, 0.98) * shimmer * (0.35 + 0.65 * edgeMask);

      // Calm atmospheric depth separation & gentle tonal contrast
      let depthFade = smoothstep(0.08, 0.72, depth);
      col = mix(col * vec3<f32>(0.86, 0.90, 0.97), col, depthFade);
      col = clamp(mix(col, col * col * (3.0 - 2.0 * col), 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
      return vec4<f32>(col, 1.0);
    }

    // Mode 1: Editorial Topographic Isolines (major + minor contours over desaturated dark plate)
    case 1u: {
      let base = textureSample(frameTex, linearSampler, uv).rgb;
      let luma = luma709(base);
      let desat = mix(vec3<f32>(luma), base, 0.22);
      let plate = mix(vec3<f32>(0.032, 0.038, 0.052), desat * 0.34, 0.78);

      let majorFreq = 5.0 + 3.0 * u.intensity;
      let minorFreq = majorFreq * 4.0;
      let majorPhase = depth * majorFreq;
      let minorPhase = depth * minorFreq;

      let fwMajor = fwidth(majorPhase);
      let fwMinor = fwidth(minorPhase);

      let majorLine = contourLine(majorPhase, fwMajor, 0.82);
      let minorLine = contourLine(minorPhase, fwMinor, 0.48) * (1.0 - majorLine * 0.7);

      // Subtle cool-to-warm elevation palette: cyan/teal far -> parchment mid -> amber/coral near
      let coolCol = vec3<f32>(0.16, 0.72, 0.78);
      let midCol  = vec3<f32>(0.88, 0.74, 0.46);
      let nearCol = vec3<f32>(0.96, 0.46, 0.30);
      let elevTint = select(
        mix(coolCol, midCol, smoothstep(0.0, 0.55, depth)),
        mix(midCol, nearCol, smoothstep(0.55, 1.0, depth)),
        depth > 0.55,
      );

      let flowGlow = smoothstep(0.3, 4.5, flowMag) * (0.45 + 0.35 * u.intensity);
      let lineInk = majorLine * 0.92 + minorLine * 0.34;
      let videoLift = 0.78 + 0.32 * luma;

      let col = plate
        + elevTint * lineInk * videoLift
        + mix(elevTint, vec3<f32>(0.98, 0.96, 0.92), 0.55) * (majorLine * 0.65 + minorLine * 0.25) * flowGlow * 0.55
        + elevTint * flowGlow * 0.06;
      return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    // Mode 2: Kinoform Kaleidoscope (calm 6-fold polar mirror symmetry, radial depth parallax)
    case 2u: {
      let invAspect = vec2<f32>(1.0 / max(u.aspect, 0.001), 1.0);
      let centered = (uv - 0.5) * vec2<f32>(u.aspect, 1.0);
      let radius = length(centered);

      // Calm slow drift with zero depth-angle whipping to eliminate angular jitter
      let baseAngle = atan2(centered.y, centered.x) + u.time * 0.055;
      let slices = 6.0;
      let sector = 6.28318530718 / slices;
      let foldedAngle = abs(fract(baseAngle / sector) - 0.5) * sector;
      let dir = vec2<f32>(cos(foldedAngle), sin(foldedAngle));

      let baseMirrorUv = clamp(dir * radius * invAspect + 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
      let symDepth = textureSample(depthTex, linearSampler, baseMirrorUv).r;
      let symFlowMag = textureSample(flowTex, linearSampler, baseMirrorUv).z;

      // Depth modulates radial zoom/parallax smoothly
      let radialZoom = 1.0 - (symDepth - 0.5) * 0.24 * u.intensity;
      let flowBreath = clamp(symFlowMag * 0.004, 0.0, 0.025) * u.intensity;
      let warpedR = max(0.0, radius * radialZoom - flowBreath);

      // Soft radial chromatic iridescence
      let disp = (0.004 + 0.010 * symDepth) * u.intensity * smoothstep(0.04, 0.45, radius);
      let uvR = clamp(dir * (warpedR + disp) * invAspect + 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
      let uvG = clamp(dir *  warpedR         * invAspect + 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
      let uvB = clamp(dir * max(0.0, warpedR - disp) * invAspect + 0.5, vec2<f32>(0.0), vec2<f32>(1.0));

      let r = textureSample(frameTex, linearSampler, uvR).r;
      let g = textureSample(frameTex, linearSampler, uvG).g;
      let b = textureSample(frameTex, linearSampler, uvB).b;
      var col = vec3<f32>(r, g, b);

      let iridPhase = symDepth * 4.5 - radius * 2.2 + u.time * 0.18;
      let irid = 0.5 + 0.5 * cos(iridPhase + vec3<f32>(0.0, 2.094, 4.189));
      let sheenWeight = (0.10 + 0.14 * symDepth) * u.intensity;
      col = mix(col, col * (0.85 + 0.35 * irid) + irid * 0.10, sheenWeight);

      let vig = 1.0 - smoothstep(0.52, 1.05, radius) * 0.24;
      return vec4<f32>(clamp(col * vig, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    // Mode 3: Depth Field (smooth Magma palette + subtle grid & elevation ticks)
    case 3u: {
      var col = magmaPalette(depth);

      let elevPhase = depth * 10.0;
      let fwElev = fwidth(elevPhase);
      let elevTick = contourLine(elevPhase, fwElev, 0.42);

      let gridCoord = vec2<f32>(uv.x * u.aspect, uv.y) * 8.0;
      let fwGrid = fwidth(gridCoord);
      let gridDist = abs(fract(gridCoord - 0.5) - 0.5) / max(fwGrid, vec2<f32>(0.001));
      let gridLine = 1.0 - smoothstep(0.45, 1.25, min(gridDist.x, gridDist.y));

      let tickTarget = select(vec3<f32>(0.98, 0.96, 0.90), vec3<f32>(0.08, 0.04, 0.14), depth > 0.72);
      col = mix(col, tickTarget, elevTick * 0.24);
      col = mix(col, vec3<f32>(0.88, 0.90, 0.96), gridLine * 0.09);
      return vec4<f32>(col, 1.0);
    }

    // Mode 4: Optical Flow Wheel (clean HSV direction wheel over subtle 0.15*luma background plate)
    case 4u: {
      let srcRgb = textureSample(frameTex, linearSampler, uv).rgb;
      let luma = luma709(srcRgb);
      let bgPlate = vec3<f32>(luma * 0.15);

      let angle = atan2(flow.y, flow.x);
      let hue = fract(angle / 6.28318530718 + 1.0);
      let normMag = clamp(flowMag / 5.5, 0.0, 1.0);
      let val = smoothstep(0.02, 1.0, normMag);
      let sat = mix(0.65, 0.92, val);
      let wheelCol = hsv2rgb(vec3<f32>(hue, sat, val));

      let col = bgPlate + wheelCol * (1.0 - 0.10 * luma);
      return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    // Mode 5: Raw Source Passthrough
    case 5u: {
      let rgb = textureSample(frameTex, linearSampler, uv).rgb;
      return vec4<f32>(rgb, 1.0);
    }

    // Mode 6: Alignment Diagnostic Split View
    // Left half: raw source. Right half: source + cyan depth contours + magenta depth-edge overlay.
    case 6u: {
      // All textureSample() and fwidth() calls execute in uniform control flow BEFORE uv.x selection.
      let srcRgb = textureSample(frameTex, linearSampler, uv).rgb;
      let grad = sobelDepthGradient(uv);
      let gradMag = length(grad);

      let contourPhase = depth * 14.0;
      let fwContour = fwidth(contourPhase);
      let cyanContours = contourLine(contourPhase, fwContour, 0.65);

      let fwUvX = max(fwidth(uv.x), 1e-5);
      let pxFromCenter = abs(uv.x - 0.5) / fwUvX;
      let dividerMask = 1.0 - smoothstep(0.35, 1.15, pxFromCenter);

      let magentaEdge = smoothstep(0.018, 0.085, gradMag);
      let rightBase = mix(srcRgb, vec3<f32>(luma709(srcRgb)) * 0.72, 0.25);
      let cyanCol = vec3<f32>(0.12, 0.92, 0.98);
      let magentaCol = vec3<f32>(1.0, 0.22, 0.76);
      let rightCol = clamp(
        rightBase + cyanCol * cyanContours * 0.72 + magentaCol * magentaEdge * 0.85,
        vec3<f32>(0.0),
        vec3<f32>(1.0),
      );

      var col = select(srcRgb, rightCol, uv.x >= 0.5);
      col = mix(col, vec3<f32>(0.94, 0.97, 1.0), dividerMask * 0.92);
      return vec4<f32>(col, 1.0);
    }

    default: {
      let rgb = textureSample(frameTex, linearSampler, uv).rgb;
      return vec4<f32>(rgb, 1.0);
    }
  }
}
