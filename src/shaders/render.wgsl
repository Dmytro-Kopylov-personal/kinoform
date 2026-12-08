// Kinoform fullscreen render pass: gallery-grade multi-field shaders & diagnostic views.

struct RenderUniforms {
  time: f32,
  viewMode: u32,     // 0=refract, 1=contours, 2=kaleido, 3=depth, 4=flow, 5=source, 6=split, 7=trails, 8=posefield, 9=mask, 10=detect
  intensity: f32,
  aspect: f32,
  hasMask: f32,
  hasPose: f32,
  hasBoxes: f32,
  hasRoi: f32,
};

@group(0) @binding(0) var<uniform> u: RenderUniforms;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var frameTex: texture_2d<f32>;
@group(0) @binding(3) var depthTex: texture_2d<f32>;
@group(0) @binding(4) var flowTex: texture_2d<f32>;
@group(0) @binding(5) var maskTex: texture_2d<f32>;
@group(0) @binding(6) var feedbackTex: texture_2d<f32>;
@group(0) @binding(7) var<storage, read> posePoints: array<vec4<f32>, 17>;
@group(0) @binding(8) var<storage, read> boxes: array<vec4<f32>, 16>; // box i: rect = boxes[i*2] (x0,y0,x1,y1), meta = boxes[i*2+1] (score,classId,0,0)
@group(0) @binding(9) var roiTex: texture_2d<f32>;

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

// 3x3 Sobel filter over maskTex for crisp portrait-matte boundary rims.
// Must only be invoked in uniform control flow.
fn sobelMaskGradient(uv: vec2<f32>) -> vec2<f32> {
  let dims = vec2<f32>(textureDimensions(maskTex));
  let eps = 1.0 / max(dims, vec2<f32>(1.0));
  let lo = vec2<f32>(0.0);
  let hi = vec2<f32>(1.0);

  let tl = textureSample(maskTex, linearSampler, clamp(uv + vec2<f32>(-eps.x, -eps.y), lo, hi)).r;
  let tc = textureSample(maskTex, linearSampler, clamp(uv + vec2<f32>(   0.0, -eps.y), lo, hi)).r;
  let tr = textureSample(maskTex, linearSampler, clamp(uv + vec2<f32>( eps.x, -eps.y), lo, hi)).r;

  let ml = textureSample(maskTex, linearSampler, clamp(uv + vec2<f32>(-eps.x,    0.0), lo, hi)).r;
  let mr = textureSample(maskTex, linearSampler, clamp(uv + vec2<f32>( eps.x,    0.0), lo, hi)).r;

  let bl = textureSample(maskTex, linearSampler, clamp(uv + vec2<f32>(-eps.x,  eps.y), lo, hi)).r;
  let bc = textureSample(maskTex, linearSampler, clamp(uv + vec2<f32>(   0.0,  eps.y), lo, hi)).r;
  let br = textureSample(maskTex, linearSampler, clamp(uv + vec2<f32>( eps.x,  eps.y), lo, hi)).r;

  let gx = (-tl + tr - 2.0 * ml + 2.0 * mr - bl + br) * 0.25;
  let gy = (-tl - 2.0 * tc - tr + bl + 2.0 * bc + br) * 0.25;
  return vec2<f32>(gx, gy);
}

fn distToSegment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
  let ab = b - a;
  let denom = max(dot(ab, ab), 1e-6);
  let t = clamp(dot(p - a, ab) / denom, 0.0, 1.0);
  return length(p - (a + ab * t));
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
      var combinedGrad = grad;
      var matteEdge = 0.0;
      if (u.hasMask > 0.5) {
        let maskGrad = sobelMaskGradient(uv);
        matteEdge = smoothstep(0.03, 0.22, length(maskGrad));
        combinedGrad = grad + maskGrad * 0.42;
      }
      let gradMag = length(combinedGrad);
      let normal = normalize(vec3<f32>(-combinedGrad.x * 4.5, -combinedGrad.y * 4.5, 0.42));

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

      // Delicate prismatic dispersion restricted to steep depth & foreground matte boundaries
      let edgeMask = max(smoothstep(0.012, 0.075, gradMag), matteEdge * 0.90);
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
      let baseAngle = select(0.0, atan2(centered.y, centered.x), dot(centered, centered) > 1e-12) + u.time * 0.055;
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

      let angle = select(0.0, atan2(flow.y, flow.x), dot(flow, flow) > 1e-12);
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

    // Mode 7: Flow-Advected Silhouette & Pose Trails
    case 7u: {
      let srcRgb = textureSample(frameTex, linearSampler, uv).rgb;
      let fb = textureSample(feedbackTex, linearSampler, uv);
      let maskAlpha = textureSample(maskTex, linearSampler, uv).r;

      var boundaryMag = 0.0;
      if (u.hasMask > 0.5) {
        boundaryMag = smoothstep(0.035, 0.22, length(sobelMaskGradient(uv)));
      } else {
        boundaryMag = smoothstep(0.016, 0.075, length(sobelDepthGradient(uv)));
      }

      let depthFg = smoothstep(0.38, 0.72, depth);
      let fg = select(depthFg, clamp(maskAlpha, 0.0, 1.0), u.hasMask > 0.5);

      // Atmospheric dark background plate
      let luma = luma709(srcRgb);
      let desat = mix(vec3<f32>(luma), srcRgb, 0.28);
      let darkBg = mix(vec3<f32>(0.016, 0.020, 0.036), desat * 0.25, 0.72);

      // Soft filmic HDR tonemap of luminous advected feedback trails (col / (1 + col))
      let trailHdr = fb.rgb * (0.95 + 0.55 * u.intensity);
      let trailCol = trailHdr / (vec3<f32>(1.0) + trailHdr);

      // Composite dark background + glowing wake + crisp live foreground silhouette
      let fgLive = mix(srcRgb, srcRgb * 1.06 + trailCol * 0.24, 0.36);
      var col = darkBg + trailCol * 1.12;
      col = mix(col, fgLive + trailCol * 0.36, fg * 0.88);

      // Iridescent rim highlight along the live foreground boundary
      let rimPhase = depth * 3.8 + u.time * 0.42;
      let rimTint = mix(
        vec3<f32>(0.78, 0.92, 1.0),
        0.55 + 0.45 * cos(rimPhase + vec3<f32>(0.0, 2.0, 4.0)),
        0.55,
      );
      let motionRim = 0.45 + 0.55 * smoothstep(0.2, 2.6, flowMag);
      col = col + rimTint * boundaryMag * motionRim * (0.48 + 0.34 * u.intensity);

      // Soft highlight rolloff to prevent channel clipping
      col = col / (vec3<f32>(1.0) + max(col - vec3<f32>(0.86), vec3<f32>(0.0)) * 0.65);
      return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    // Mode 8: Pose Attractor & Skeleton Field
    case 8u: {
      // All textureSample() and fwidth() calls execute in uniform control flow up front.
      let srcRgb = textureSample(frameTex, linearSampler, uv).rgb;
      let depthGrad = sobelDepthGradient(uv);
      let fwUv = max(fwidth(uv), vec2<f32>(1e-4));
      let pxSize = max(fwUv.x * u.aspect, fwUv.y);

      let fallbackPhase = depth * (7.0 + 3.0 * u.intensity) - u.time * 0.25;
      let fwFallback = fwidth(fallbackPhase);
      let fallbackContour = contourLine(fallbackPhase, fwFallback, 0.65);

      let luma = luma709(srcRgb);
      let desat = mix(vec3<f32>(luma), srcRgb, 0.28);
      var col = mix(vec3<f32>(0.022, 0.028, 0.046), desat * 0.30, 0.78);

      let flowEnergy = smoothstep(0.25, 4.0, flowMag);
      let auraTint = mix(vec3<f32>(0.14, 0.76, 0.88), vec3<f32>(0.88, 0.48, 0.72), depth);
      let edgeAura = smoothstep(0.014, 0.075, length(depthGrad));
      let depthFlowAura = auraTint * fallbackContour * (0.36 + 0.30 * u.intensity)
        + auraTint * edgeAura * (0.30 + 0.35 * flowEnergy)
        + vec3<f32>(0.25, 0.85, 0.98) * flowEnergy * 0.16;

      if (u.hasPose > 0.5) {
        let p = uv * vec2<f32>(u.aspect, 1.0);
        var potential = 0.0;
        var dipole = 0.0;
        var fieldEnergy = 0.0;
        var nodeGlow = vec3<f32>(0.0);

        for (var i: u32 = 0u; i < 17u; i = i + 1u) {
          let kp = posePoints[i];
          let conf = smoothstep(0.22, 0.65, kp.z);
          if (conf > 0.001) {
            let kpPos = kp.xy * vec2<f32>(u.aspect, 1.0);
            let diff = p - kpPos;
            let dist = length(diff);
            let speed = clamp(kp.w, 0.0, 4.0);
            let isLimbTip = (i == 9u || i == 10u || i == 0u || i == 15u || i == 16u);
            let weight = select(0.65, 1.28, isLimbTip) * conf * (0.75 + 0.45 * speed);

            let falloff = weight / (dist + 0.085);
            potential = potential + falloff;

            let isRightSide = ((i % 2u) == 0u) && (i != 0u);
            let signPol = select(1.0, -1.0, isRightSide);
            let theta = atan2(diff.y, diff.x + 1e-5);
            dipole = dipole + signPol * falloff * (0.85 + 0.32 * sin(theta * 2.0 + u.time * 0.45));
            fieldEnergy = fieldEnergy + exp(-dist * dist * 26.0) * weight;

            // Crisp pulsing keypoint node + outer ring + soft halo
            let pulse = 1.0 + 0.22 * sin(u.time * 4.5 + f32(i)) + 0.42 * speed;
            let nodeR = select(0.0062, 0.0092, isLimbTip) * (0.90 + 0.24 * clamp(speed, 0.0, 2.0));
            let coreAa = 1.0 - smoothstep(nodeR - pxSize * 0.85, nodeR + pxSize * 1.15, dist);
            let ringWidth = max(nodeR * 0.60, pxSize * 1.8);
            let ringDelta = (dist - nodeR * 1.95) / ringWidth;
            let ringAa = exp(-ringDelta * ringDelta);
            let halo = exp(-dist * dist / max(nodeR * nodeR * 14.0, 1e-5));

            let kpTint = mix(
              vec3<f32>(0.18, 0.88, 0.98),
              vec3<f32>(1.0, 0.44, 0.72),
              select(0.20, 0.85, isRightSide),
            );
            let activeCol = mix(kpTint, vec3<f32>(1.0, 0.97, 0.90), clamp(0.32 + speed * 0.34, 0.0, 0.95));
            nodeGlow = nodeGlow
              + activeCol * (coreAa * 1.25 + ringAa * 0.40 + halo * 0.36) * conf * pulse;
          }
        }

        // Radial wave & magnetic dipole equipotential contours modulated by depth + optical flow
        let flowWarp = dot(flow, vec2<f32>(12.0, 12.0)) * u.intensity;
        let wavePhase = potential * (2.5 + 1.35 * u.intensity) + depth * 3.2 - u.time * 1.30 + flowWarp;
        let dipolePhase = dipole * (1.75 + 0.95 * u.intensity) + depth * 2.0;

        let radialWaves = pow(max(0.5 + 0.5 * cos(wavePhase * 6.2831853), 0.0001), 6.0);
        let dipoleLines = pow(max(0.5 + 0.5 * cos(dipolePhase * 6.2831853), 0.0001), 10.0);

        let waveMask = smoothstep(0.16, 1.30, potential);
        let waveCol = mix(
          vec3<f32>(0.10, 0.76, 0.90),
          vec3<f32>(0.96, 0.50, 0.34),
          smoothstep(-1.5, 1.5, dipole),
        );
        let dipoleCol = vec3<f32>(0.74, 0.86, 1.0);

        // Keep subtle depth+flow aura visible whenever no pose is currently detected
        let idleFallback = 1.0 - clamp(potential * 0.45, 0.0, 1.0);
        col = col
          + depthFlowAura * (0.28 + 0.72 * idleFallback)
          + waveCol * radialWaves * waveMask * (0.48 * u.intensity)
          + dipoleCol * dipoleLines * waveMask * (0.28 * u.intensity)
          + waveCol * clamp(fieldEnergy, 0.0, 1.5) * (0.16 * u.intensity)
          + vec3<f32>(0.22, 0.76, 0.95) * flowEnergy * waveMask * 0.14;

        // Crisp anti-aliased glowing bone capsules: 12 COCO body edges + 2 head edges
        var edges = array<vec2<u32>, 14>(
          vec2<u32>(5u, 6u),
          vec2<u32>(5u, 7u),
          vec2<u32>(7u, 9u),
          vec2<u32>(6u, 8u),
          vec2<u32>(8u, 10u),
          vec2<u32>(5u, 11u),
          vec2<u32>(6u, 12u),
          vec2<u32>(11u, 12u),
          vec2<u32>(11u, 13u),
          vec2<u32>(13u, 15u),
          vec2<u32>(12u, 14u),
          vec2<u32>(14u, 16u),
          vec2<u32>(0u, 5u),
          vec2<u32>(0u, 6u),
        );

        var boneGlow = vec3<f32>(0.0);
        for (var e: u32 = 0u; e < 14u; e = e + 1u) {
          let idx = edges[e];
          let a = posePoints[idx.x];
          let b = posePoints[idx.y];
          let edgeConf = min(smoothstep(0.22, 0.60, a.z), smoothstep(0.22, 0.60, b.z));
          if (edgeConf > 0.001) {
            let pa = a.xy * vec2<f32>(u.aspect, 1.0);
            let pb = b.xy * vec2<f32>(u.aspect, 1.0);
            let d = distToSegment(p, pa, pb);
            let edgeSpeed = clamp((a.w + b.w) * 0.5, 0.0, 4.0);
            let coreHalfW = max(0.0024, pxSize * 1.25);
            let core = 1.0 - smoothstep(coreHalfW - pxSize * 0.75, coreHalfW + pxSize * 1.10, d);
            let aura = exp(-d * d / max(0.00016, coreHalfW * coreHalfW * 24.0));
            let edgeTint = mix(
              vec3<f32>(0.24, 0.90, 0.98),
              vec3<f32>(0.98, 0.70, 0.36),
              clamp(edgeSpeed * 0.35 + f32(e) * 0.03, 0.0, 1.0),
            );
            boneGlow = boneGlow
              + (mix(edgeTint, vec3<f32>(1.0), 0.55) * core * 0.95 + edgeTint * aura * 0.42)
                * edgeConf * (0.85 + 0.35 * edgeSpeed);
          }
        }

        col = col + boneGlow + nodeGlow;
      } else {
        col = col + depthFlowAura;
      }

      col = col / (vec3<f32>(1.0) + max(col - vec3<f32>(0.85), vec3<f32>(0.0)) * 0.70);
      return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    // Mode 9: Matte / Alpha Field Debug (foreground over dark checkerboard + crisp 1px alpha=0.5 contour)
    case 9u: {
      let srcRgb = textureSample(frameTex, linearSampler, uv).rgb;
      let maskAlpha = textureSample(maskTex, linearSampler, uv).r;
      let depthFg = smoothstep(0.38, 0.72, depth);
      let alpha = select(depthFg, clamp(maskAlpha, 0.0, 1.0), u.hasMask > 0.5);

      // Compute fwidth(alpha) strictly in uniform control flow for crisp 1px iso-contour
      let fwAlpha = fwidth(alpha);
      let pxDist = abs(alpha - 0.5) / max(fwAlpha, 0.002);
      let contour = (1.0 - smoothstep(0.45, 1.35, pxDist)) * smoothstep(0.001, 0.012, fwAlpha);

      let checkCoord = floor(vec2<f32>(uv.x * u.aspect, uv.y) * 24.0);
      let checker = fract((checkCoord.x + checkCoord.y) * 0.5) * 2.0;
      let bgCol = mix(vec3<f32>(0.055, 0.060, 0.075), vec3<f32>(0.095, 0.102, 0.125), checker);

      var col = mix(bgCol, srcRgb, alpha);
      let magenta = vec3<f32>(1.0, 0.18, 0.74);
      col = mix(col, magenta, contour * 0.95);
      return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    // Mode 10: Cascade Detect + Live GPU ROI PiP & Selective Box Refraction
    case 10u: {
      // All textureSample() and fwidth() calls execute in strict WGSL uniform control flow up front.
      let fwUv = max(fwidth(uv), vec2<f32>(1e-5));
      let srcRgb = textureSample(frameTex, linearSampler, uv).rgb;
      let grad = sobelDepthGradient(uv);
      let gradMag = length(grad);

      let normal = normalize(vec3<f32>(-grad.x * 4.5, -grad.y * 4.5, 0.42));
      let lensOffset = normal.xy * (0.022 * u.intensity);
      let rawFlowOffset = flow * (0.24 * u.intensity);
      let flowLen = length(rawFlowOffset);
      let maxFlowOffset = 0.010 * u.intensity;
      let flowOffset = select(
        rawFlowOffset,
        rawFlowOffset * (maxFlowOffset / max(flowLen, 1e-5)),
        flowLen > maxFlowOffset,
      );
      let baseOffset = lensOffset + flowOffset;

      let edgeMask = smoothstep(0.012, 0.075, gradMag);
      let dispDir = normal.xy * (0.0075 * u.intensity * edgeMask);
      let uvR = clamp(uv + baseOffset + dispDir, vec2<f32>(0.0), vec2<f32>(1.0));
      let uvG = clamp(uv + baseOffset,           vec2<f32>(0.0), vec2<f32>(1.0));
      let uvB = clamp(uv + baseOffset - dispDir, vec2<f32>(0.0), vec2<f32>(1.0));

      let refrRgb = vec3<f32>(
        textureSample(frameTex, linearSampler, uvR).r,
        textureSample(frameTex, linearSampler, uvG).g,
        textureSample(frameTex, linearSampler, uvB).b,
      );

      // Compute aspect-correct bottom-left square PiP (~22% screen height, 18px inset) and sample roiTex unconditionally
      let pipH = 0.22;
      let pipW = pipH / max(u.aspect, 0.001);
      let padUv = clamp(fwUv * 18.0, vec2<f32>(0.008), vec2<f32>(0.06));
      let pipMin = vec2<f32>(padUv.x, 1.0 - padUv.y - pipH);
      let pipMax = vec2<f32>(padUv.x + pipW, 1.0 - padUv.y);
      let pipUv = clamp((uv - pipMin) / max(pipMax - pipMin, vec2<f32>(1e-5)), vec2<f32>(0.0), vec2<f32>(1.0));
      let roiRgb = textureSample(roiTex, linearSampler, pipUv).rgb;

      var col = srcRgb;
      let primaryCyan = vec3<f32>(0.220, 0.741, 0.973);   // #38bdf8
      let secondaryAmber = vec3<f32>(0.984, 0.749, 0.141); // #fbbf24

      // Selective optical glass refraction + delicate cyan tint strictly inside primary box boxes[0]
      if (u.hasBoxes > 0.5) {
        let b0Rect = boxes[0];
        let b0Score = boxes[1].x;
        let b0W = b0Rect.z - b0Rect.x;
        let b0H = b0Rect.w - b0Rect.y;
        if (b0Score > 0.05 && b0W > 0.005 && b0H > 0.005) {
          let dxIn = min(uv.x - b0Rect.x, b0Rect.z - uv.x) / fwUv.x;
          let dyIn = min(uv.y - b0Rect.y, b0Rect.w - uv.y) / fwUv.y;
          let insidePx = min(dxIn, dyIn);
          let inBoxMask = smoothstep(-0.5, 0.75, insidePx);

          let ndotv = clamp(normal.z, 0.0, 1.0);
          let fresnel = pow(max(1.0 - ndotv, 0.0001), 2.4) * edgeMask;
          let refrMix = clamp(0.48 + 0.48 * u.intensity, 0.0, 0.96);
          let boxCol = mix(srcRgb, refrRgb, refrMix)
            + primaryCyan * (0.045 + fresnel * 0.30 * u.intensity);
          col = mix(col, boxCol, inBoxMask);
        }

        // Render up to 8 detected boxes with crisp 1.5px corner L-brackets & top-edge confidence bars
        for (var i: u32 = 0u; i < 8u; i = i + 1u) {
          let rect = boxes[i * 2u];
          let boxInfo = boxes[i * 2u + 1u];
          let score = clamp(boxInfo.x, 0.0, 1.0);
          let boxW = rect.z - rect.x;
          let boxH = rect.w - rect.y;

          if (score > 0.05 && boxW > 0.005 && boxH > 0.005) {
            let dLeft = (uv.x - rect.x) / fwUv.x;
            let dRight = (rect.z - uv.x) / fwUv.x;
            let dTop = (uv.y - rect.y) / fwUv.y;
            let dBottom = (rect.w - uv.y) / fwUv.y;

            let minX = min(dLeft, dRight);
            let minY = min(dTop, dBottom);
            let boxWpx = boxW / fwUv.x;
            let boxHpx = boxH / fwUv.y;

            let armLen = clamp(min(boxWpx, boxHpx) * 0.18, 8.0, 24.0);
            let strokeHalf = 0.75; // 1.5px crisp bracket stroke

            // Subtle 1px perimeter hairline
            let onVertHair = (1.0 - smoothstep(0.25, 0.95, abs(minX))) * step(-0.5, minY);
            let onHorizHair = (1.0 - smoothstep(0.25, 0.95, abs(minY))) * step(-0.5, minX);
            let hairline = max(onVertHair, onHorizHair);

            // Crisp 1.5px corner L-brackets
            let inCornerX = step(-strokeHalf, minX) * (1.0 - smoothstep(armLen - 0.5, armLen + 0.5, minX));
            let inCornerY = step(-strokeHalf, minY) * (1.0 - smoothstep(armLen - 0.5, armLen + 0.5, minY));
            let horizBracket = (1.0 - smoothstep(strokeHalf - 0.35, strokeHalf + 0.65, abs(minY))) * inCornerX;
            let vertBracket = (1.0 - smoothstep(strokeHalf - 0.35, strokeHalf + 0.65, abs(minX))) * inCornerY;
            let bracket = max(horizBracket, vertBracket);

            // Crisp confidence progress bar along top edge of each box
            let barYOffset = select(-4.0, 4.0, rect.y < fwUv.y * 10.0);
            let dBarY = abs(dTop - barYOffset);
            let inBarTrack = (1.0 - smoothstep(0.55, 1.35, dBarY))
              * step(0.0, dLeft) * step(0.0, dRight);
            let fillFrac = clamp(dLeft / max(boxWpx, 1.0), 0.0, 1.0);
            let inBarFill = inBarTrack * (1.0 - smoothstep(score - 0.008, score + 0.008, fillFrac));

            let accent = select(secondaryAmber, primaryCyan, i == 0u);
            col = mix(col, vec3<f32>(0.03, 0.04, 0.06), inBarTrack * 0.62);
            col = mix(col, accent, hairline * select(0.18, 0.28, i == 0u));
            col = mix(col, accent, inBarFill * 0.92);
            col = mix(col, accent, bracket * select(0.86, 0.96, i == 0u));
          }
        }
      }

      // Bottom-left framed GPU ROI PiP inset with crisp 1px cyan technical border
      if (u.hasRoi > 0.5) {
        let pLeft = (uv.x - pipMin.x) / fwUv.x;
        let pRight = (pipMax.x - uv.x) / fwUv.x;
        let pTop = (uv.y - pipMin.y) / fwUv.y;
        let pBottom = (pipMax.y - uv.y) / fwUv.y;
        let pipInsidePx = min(min(pLeft, pRight), min(pTop, pBottom));

        // Subtle outer drop shadow for clean separation over bright video
        let shadowMask = smoothstep(-5.0, -1.0, pipInsidePx) * (1.0 - smoothstep(-1.0, 0.0, pipInsidePx));
        col = mix(col, col * 0.42, shadowMask);

        // Live roiTex pixels from roiCrop.wgsl
        let inPipMask = smoothstep(-0.5, 0.5, pipInsidePx);
        col = mix(col, roiRgb, inPipMask);

        // Crisp 1px cyan technical frame border
        let pipBorder = 1.0 - smoothstep(0.35, 1.15, abs(pipInsidePx));
        col = mix(col, primaryCyan, pipBorder * 0.92);

        // Subtle 6px corner reticle ticks on the PiP frame
        let pMinX = min(pLeft, pRight);
        let pMinY = min(pTop, pBottom);
        let tickX = step(-0.75, pMinX) * (1.0 - smoothstep(5.5, 6.5, pMinX));
        let tickY = step(-0.75, pMinY) * (1.0 - smoothstep(5.5, 6.5, pMinY));
        let pipTick = max(
          (1.0 - smoothstep(0.5, 1.35, abs(pMinY))) * tickX,
          (1.0 - smoothstep(0.5, 1.35, abs(pMinX))) * tickY,
        );
        col = mix(col, vec3<f32>(0.84, 0.96, 1.0), pipTick * 0.85);
      }

      return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    default: {
      let rgb = textureSample(frameTex, linearSampler, uv).rgb;
      return vec4<f32>(rgb, 1.0);
    }
  }
}
