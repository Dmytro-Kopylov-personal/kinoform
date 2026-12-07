// Coarse-to-fine pyramidal Lucas-Kanade optical flow refinement pass.
// Dispatched L2 (hasCoarse = 0.0) -> L1 (hasCoarse = 1.0) -> L0 (hasCoarse = 1.0, temporalBlend > 0.0).
// Outputs backward-warp UV displacement (du, dv), pixel speed magnitude, and texture confidence.

struct FlowParams {
  width: u32,
  height: u32,
  hasCoarse: f32,
  temporalBlend: f32,
};

@group(0) @binding(0) var<uniform> params: FlowParams;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var currLuma: texture_2d<f32>;
@group(0) @binding(3) var prevLuma: texture_2d<f32>;
@group(0) @binding(4) var coarseFlow: texture_2d<f32>;
@group(0) @binding(5) var prevFinalFlow: texture_2d<f32>;
@group(0) @binding(6) var outFlow: texture_storage_2d<rgba16float, write>;

fn sampleLuma(tex: texture_2d<f32>, uv: vec2<f32>) -> f32 {
  return textureSampleLevel(tex, linearSampler, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
}

@compute @workgroup_size(8, 8)
fn refineFlow(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }

  let dims = vec2<f32>(f32(params.width), f32(params.height));
  let invDims = 1.0 / dims;
  let baseUv = (vec2<f32>(gid.xy) + 0.5) * invDims;

  // Initial UV displacement upsampled from coarser pyramid level (or 0 on coarsest level)
  let vInit = select(
    vec2<f32>(0.0),
    textureSampleLevel(coarseFlow, linearSampler, baseUv, 0.0).xy,
    params.hasCoarse > 0.5,
  );

  var sxx = 0.0;
  var syy = 0.0;
  var sxy = 0.0;
  var sxt = 0.0;
  var syt = 0.0;

  // 5x5 Gaussian-weighted window for warped residual Lucas-Kanade
  for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
    for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
      let off = vec2<f32>(f32(dx), f32(dy)) * invDims;
      let uv = baseUv + off;
      let r2 = f32(dx * dx + dy * dy);
      let w = exp(-r2 * 0.22);

      // Spatial gradients on current frame luminance (per-pixel units at this level)
      let cL = sampleLuma(currLuma, uv - vec2<f32>(invDims.x, 0.0));
      let cR = sampleLuma(currLuma, uv + vec2<f32>(invDims.x, 0.0));
      let cU = sampleLuma(currLuma, uv - vec2<f32>(0.0, invDims.y));
      let cD = sampleLuma(currLuma, uv + vec2<f32>(0.0, invDims.y));

      let ix = 0.5 * (cR - cL);
      let iy = 0.5 * (cD - cU);

      // Warped temporal derivative using coarse-level estimate vInit
      let currVal = sampleLuma(currLuma, uv);
      let prevVal = sampleLuma(prevLuma, clamp(uv - vInit, vec2<f32>(0.0), vec2<f32>(1.0)));
      let it = currVal - prevVal;

      sxx = sxx + w * ix * ix;
      syy = syy + w * iy * iy;
      sxy = sxy + w * ix * iy;
      sxt = sxt + w * ix * it;
      syt = syt + w * iy * it;
    }
  }

  // Eigenvalue & trace check rejects flat noisy regions so backgrounds do not drift
  let trace = sxx + syy;
  let diff = sxx - syy;
  let disc = sqrt(max(diff * diff + 4.0 * sxy * sxy, 0.0));
  let minEig = 0.5 * (trace - disc);

  // Tikhonov regularization stabilizes aperture-ambiguous edges and low-contrast areas
  let reg = 0.004;
  let a = sxx + reg;
  let d = syy + reg;
  let det = a * d - sxy * sxy;

  var dvPx = vec2<f32>(0.0, 0.0);
  var confidence = 0.0;

  let hasTexture = trace > 0.0012 && (minEig > 0.00005 || trace > 0.0035);
  if (hasTexture && det > 1e-6) {
    let invDet = 1.0 / det;
    let texGate = smoothstep(0.0012, 0.005, trace);

    // Solve (A + reg * I) * dv = -b for residual pixel displacement at this pyramid level
    dvPx = vec2<f32>(
      (-d * sxt + sxy * syt) * invDet,
      (sxy * sxt - a * syt) * invDet,
    ) * texGate;

    let stepLen = length(dvPx);
    let maxStepPx = 2.5;
    if (stepLen > maxStepPx) {
      dvPx = dvPx * (maxStepPx / stepLen);
    }

    confidence = clamp((clamp(trace * 14.0, 0.0, 0.65) + clamp(minEig * 45.0, 0.0, 0.35)) * texGate, 0.0, 1.0);
  }

  // Accumulate coarse UV estimate with residual UV step and clamp total UV magnitude
  let dvUv = dvPx * invDims;
  var vUv = vInit + dvUv;
  let totalMag = length(vUv);
  let maxUv = 0.08;
  if (totalMag > maxUv) {
    vUv = vUv * (maxUv / totalMag);
  }

  var vOut = vUv;
  if (params.temporalBlend > 0.001) {
    let prevFlow = textureSampleLevel(prevFinalFlow, linearSampler, baseUv, 0.0).xy;
    vOut = mix(vUv, prevFlow, clamp(params.temporalBlend, 0.0, 0.92));

    // Gentle deadzone removes sub-pixel sensor jitter on static backgrounds
    let outMag = length(vOut);
    let deadzone = 0.0004;
    if (outMag < deadzone) {
      vOut = vec2<f32>(0.0, 0.0);
    } else {
      let softScale = smoothstep(deadzone, deadzone * 2.5, outMag);
      vOut = vOut * softScale;
    }
  }

  let magPx = length(vOut * dims);
  textureStore(outFlow, vec2<i32>(gid.xy), vec4<f32>(vOut.x, vOut.y, magPx, confidence));
}
