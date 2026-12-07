// Fast-lane WGSL dense Lucas-Kanade optical flow (60-120 fps).
// Solves local 2x2 structure tensor over a 5x5 window in downsampled luminance space
// and outputs backward motion vectors (du, dv) in UV units into rgba16float flowTex.

struct FlowParams {
  width: u32,
  height: u32,
  temporalBlend: f32,
  maxDisplacementPx: f32,
};

@group(0) @binding(0) var<uniform> params: FlowParams;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var currLuma: texture_2d<f32>;
@group(0) @binding(3) var prevLuma: texture_2d<f32>;
@group(0) @binding(4) var prevFlow: texture_2d<f32>;
@group(0) @binding(5) var outFlow: texture_storage_2d<rgba16float, write>;

fn sampleLuma(tex: texture_2d<f32>, uv: vec2<f32>) -> f32 {
  return textureSampleLevel(tex, linearSampler, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
}

@compute @workgroup_size(8, 8)
fn computeFlow(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }

  let dims = vec2<f32>(f32(params.width), f32(params.height));
  let invDims = 1.0 / dims;
  let baseUv = (vec2<f32>(gid.xy) + 0.5) * invDims;

  var sxx = 0.0;
  var syy = 0.0;
  var sxy = 0.0;
  var sxt = 0.0;
  var syt = 0.0;

  // 5x5 Gaussian-weighted neighborhood
  for (var dy = -2; dy <= 2; dy = dy + 1) {
    for (var dx = -2; dx <= 2; dx = dx + 1) {
      let off = vec2<f32>(f32(dx), f32(dy)) * invDims;
      let uv = baseUv + off;
      let r2 = f32(dx * dx + dy * dy);
      let w = exp(-r2 * 0.22);

      let cL = sampleLuma(currLuma, uv - vec2<f32>(invDims.x, 0.0));
      let cR = sampleLuma(currLuma, uv + vec2<f32>(invDims.x, 0.0));
      let cU = sampleLuma(currLuma, uv - vec2<f32>(0.0, invDims.y));
      let cD = sampleLuma(currLuma, uv + vec2<f32>(0.0, invDims.y));

      let pL = sampleLuma(prevLuma, uv - vec2<f32>(invDims.x, 0.0));
      let pR = sampleLuma(prevLuma, uv + vec2<f32>(invDims.x, 0.0));
      let pU = sampleLuma(prevLuma, uv - vec2<f32>(0.0, invDims.y));
      let pD = sampleLuma(prevLuma, uv + vec2<f32>(0.0, invDims.y));

      // Symmetric spatial gradient across curr and prev improves stability
      let ix = 0.25 * ((cR - cL) + (pR - pL));
      let iy = 0.25 * ((cD - cU) + (pD - pU));
      let it = sampleLuma(currLuma, uv) - sampleLuma(prevLuma, uv);

      sxx = sxx + w * ix * ix;
      syy = syy + w * iy * iy;
      sxy = sxy + w * ix * iy;
      sxt = sxt + w * ix * it;
      syt = syt + w * iy * it;
    }
  }

  // Tikhonov regularization suppresses noise in flat regions
  let reg = 0.0025;
  let a = sxx + reg;
  let d = syy + reg;
  let det = a * d - sxy * sxy;

  var vPx = vec2<f32>(0.0, 0.0);
  var confidence = 0.0;

  if (det > 1e-6) {
    // Solve A * v = -b (forward displacement in pixels)
    let invDet = 1.0 / det;
    vPx = vec2<f32>(
      (-d * sxt + sxy * syt) * invDet,
      (sxy * sxt - a * syt) * invDet,
    );
    let speed = length(vPx);
    if (speed > params.maxDisplacementPx) {
      vPx = vPx * (params.maxDisplacementPx / speed);
    }
    confidence = clamp((sxx + syy) * 18.0, 0.0, 1.0);
  }

  // Convert pixel displacement to UV displacement
  let vUv = vPx * invDims;
  let old = textureSampleLevel(prevFlow, linearSampler, baseUv, 0.0);
  let blended = mix(vUv, old.xy, clamp(params.temporalBlend, 0.0, 0.92));
  let mag = length(blended * dims);

  textureStore(outFlow, vec2<i32>(gid.xy), vec4<f32>(blended.x, blended.y, mag, confidence));
}
