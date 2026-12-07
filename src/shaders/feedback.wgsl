// Kinoform flow-advected feedback trail compute shader.
// Driven by optical flow (VectorField), portrait matte (MaskField), depth (DepthField),
// and 17 COCO pose keypoints (PointBuffer). Writes HDR-safe rgba16float trails.

struct FeedbackParams {
  width: u32,
  height: u32,
  time: f32,
  decay: f32,        // e.g. 0.93 (trail persistence)
  advectGain: f32,   // e.g. 1.15 (flow advection strength)
  hasMask: f32,      // 1.0 if MODNet mask is active, 0.0 otherwise (falls back to depth foreground)
  hasPose: f32,      // 1.0 if MoveNet pose is active, 0.0 otherwise
  intensity: f32,    // user gain slider
};

@group(0) @binding(0) var<uniform> params: FeedbackParams;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var prevFeedback: texture_2d<f32>;
@group(0) @binding(3) var frameTex: texture_2d<f32>;
@group(0) @binding(4) var flowTex: texture_2d<f32>;
@group(0) @binding(5) var depthTex: texture_2d<f32>;
@group(0) @binding(6) var maskTex: texture_2d<f32>;
@group(0) @binding(7) var<storage, read> posePoints: array<vec4<f32>, 17>;
@group(0) @binding(8) var outFeedback: texture_storage_2d<rgba16float, write>;

fn luma709(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn sampleForeground(uv: vec2<f32>) -> f32 {
  let cUv = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
  let depthVal = textureSampleLevel(depthTex, linearSampler, cUv, 0.0).r;
  let maskVal = textureSampleLevel(maskTex, linearSampler, cUv, 0.0).r;
  let depthFg = smoothstep(0.38, 0.72, depthVal);
  return select(depthFg, clamp(maskVal, 0.0, 1.0), params.hasMask > 0.5);
}

@compute @workgroup_size(8, 8)
fn stepFeedback(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }

  let dims = vec2<f32>(f32(params.width), f32(params.height));
  let uv = (vec2<f32>(gid.xy) + 0.5) / dims;
  let texel = 1.0 / max(dims, vec2<f32>(1.0));
  let aspect = dims.x / max(dims.y, 1.0);

  let flowSample = textureSampleLevel(flowTex, linearSampler, uv, 0.0);
  let flow = flowSample.xy;
  let flowMag = flowSample.z;
  let frameRgb = textureSampleLevel(frameTex, linearSampler, uv, 0.0).rgb;
  let depth = textureSampleLevel(depthTex, linearSampler, uv, 0.0).r;
  let maskVal = textureSampleLevel(maskTex, linearSampler, uv, 0.0).r;

  // Backward optical-flow advection + gentle upward/curl buoyancy drift
  let curlCoord = uv * vec2<f32>(aspect * 4.2, 4.2) + vec2<f32>(params.time * 0.28, -params.time * 0.22);
  let curlDrift = vec2<f32>(
    sin(curlCoord.y + cos(curlCoord.x * 1.25)),
    cos(curlCoord.x - sin(curlCoord.y * 1.15)) - 0.55,
  ) * 0.00085;

  let clampedFlow = clamp(flow * params.advectGain, vec2<f32>(-0.08), vec2<f32>(0.08));
  let backUv = clamp(uv - clampedFlow - curlDrift, vec2<f32>(0.0), vec2<f32>(1.0));

  // Velvety 5-tap advected persistence so trails bloom organically like fluid pigment
  let d = texel * 1.15;
  let prevC = textureSampleLevel(prevFeedback, linearSampler, backUv, 0.0);
  let prevL = textureSampleLevel(prevFeedback, linearSampler, clamp(backUv - vec2<f32>(d.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
  let prevR = textureSampleLevel(prevFeedback, linearSampler, clamp(backUv + vec2<f32>(d.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
  let prevU = textureSampleLevel(prevFeedback, linearSampler, clamp(backUv - vec2<f32>(0.0, d.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
  let prevD = textureSampleLevel(prevFeedback, linearSampler, clamp(backUv + vec2<f32>(0.0, d.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
  let advected = prevC * 0.80 + (prevL + prevR + prevU + prevD) * 0.05;

  let edgeDist = min(min(backUv.x, 1.0 - backUv.x), min(backUv.y, 1.0 - backUv.y));
  let borderFade = smoothstep(0.0, 0.015, edgeDist);
  let decayFactor = clamp(params.decay, 0.0, 0.992) * mix(0.88, 1.0, borderFade);

  // Subtle cool-iridescent spectral aging on the persistent wake
  let decayedRgb = advected.rgb * decayFactor * vec3<f32>(0.986, 0.995, 1.008);
  let decayedEnergy = advected.a * decayFactor;

  // Foreground presence: MODNet alpha when active, else depth foreground fallback
  let depthFg = smoothstep(0.38, 0.72, depth);
  let fg = select(depthFg, clamp(maskVal, 0.0, 1.0), params.hasMask > 0.5);

  // Local foreground edge gradient for crisp luminous contour emission
  let fgR = sampleForeground(uv + vec2<f32>(texel.x * 2.0, 0.0));
  let fgD = sampleForeground(uv + vec2<f32>(0.0, texel.y * 2.0));
  let fgEdge = clamp(length(vec2<f32>(fgR - fg, fgD - fg)) * 4.5, 0.0, 1.0);

  let gain = max(params.intensity, 0.05);
  let motionMask = smoothstep(0.25, 2.2, flowMag);
  let emitMask = fg * motionMask * (0.55 + 0.95 * fgEdge);

  // Iridescent palette modulated by video color + depth + flow direction + time
  let flowAngle = atan2(flow.y, flow.x + 1e-5);
  let iridPhase = depth * 4.4 + params.time * 0.48 + flowAngle * 0.42;
  let irid = 0.54 + 0.46 * cos(iridPhase + vec3<f32>(0.0, 2.094, 4.189));
  let videoLuma = luma709(frameRgb);
  let vividVideo = clamp(frameRgb * 1.22 + 0.06, vec3<f32>(0.0), vec3<f32>(1.25));
  let pigment = mix(vividVideo, irid * (0.68 + 0.52 * videoLuma), 0.62);

  var injectedRgb = pigment * emitMask * (0.44 * gain);
  var injectedEnergy = emitMask * (0.50 * gain);

  // Pose-driven luminous ribbon emitters (17 COCO keypoints: u, v, score, speed)
  if (params.hasPose > 0.5) {
    let p = uv * vec2<f32>(aspect, 1.0);
    for (var i: u32 = 0u; i < 17u; i = i + 1u) {
      let kp = posePoints[i];
      if (kp.z > 0.25) {
        let kpPos = kp.xy * vec2<f32>(aspect, 1.0);
        let diff = p - kpPos;
        let d2 = dot(diff, diff);

        let isWrist = (i == 9u || i == 10u);
        let isElbow = (i == 7u || i == 8u);
        let isNose  = (i == 0u);

        var radius = 0.016;
        var roleWeight = 0.34;
        if (isWrist) {
          radius = 0.027;
          roleWeight = 1.38;
        } else if (isElbow) {
          radius = 0.022;
          roleWeight = 0.95;
        } else if (isNose) {
          radius = 0.024;
          roleWeight = 1.02;
        }

        let invR2 = 1.0 / max(radius * radius, 1e-5);
        let orb = exp(-d2 * invR2);
        let conf = smoothstep(0.25, 0.72, kp.z);
        let speedAmp = 0.35 + clamp(kp.w, 0.0, 4.0) * 0.9;
        let strength = orb * conf * roleWeight * speedAmp * (0.54 * gain);

        let kpPhase = f32(i) * 0.62 + params.time * 0.55 + kp.w * 0.38;
        let kpTint = 0.56 + 0.44 * cos(kpPhase + vec3<f32>(0.0, 2.05, 4.10));
        let orbCol = mix(kpTint, vec3<f32>(1.0, 0.97, 0.93), orb * 0.42);

        injectedRgb = injectedRgb + orbCol * strength;
        injectedEnergy = injectedEnergy + strength * 0.85;
      }
    }
  }

  let outRgb = clamp(decayedRgb + injectedRgb, vec3<f32>(0.0), vec3<f32>(2.5));
  let outEnergy = clamp(decayedEnergy + injectedEnergy, 0.0, 2.5);
  textureStore(outFeedback, vec2<i32>(gid.xy), vec4<f32>(outRgb, outEnergy));
}
