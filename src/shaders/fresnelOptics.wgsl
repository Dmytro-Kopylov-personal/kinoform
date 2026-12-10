// Two-Pass Separable Complex Wave-Optics Fresnel Kinoform Diffraction Shader.
//
// Physical model (Lesem, Hirsch & Jordan, IBM JRD 1969):
//   A kinoform encodes a wavefront purely in phase phi(x,y) = 2*pi * phaseDepth * z(x,y):
//     U_0(x, y) = A(x, y) * exp(i * phi(x, y))
//   In the Fresnel paraxial approximation, free-space propagation over distance z separates
//   into 1D horizontal and 1D vertical convolutions with the quadratic phase chirp kernel:
//     h_z(dx) = exp(i * pi * dx^2 / (lambda * z))
//
// Pass 1 (csFresnelH) : Encodes phase plate from DepthField (or luma) & convolves horizontally
//                       into two rgba16float complex buffers (uReOut, uImOut) for RGB wavelengths.
// Pass 2 (csFresnelV) : Convolves vertically with chromatic dispersion (lambda_R, lambda_G, lambda_B)
//                       and reconstructs diffracted optical intensity |U_z(x,y)|^2.

struct FresnelUniforms {
  propagation: f32,
  phaseDepth: f32,
  dispersion: f32,
  hasDepth: u32,
};

const PI: f32 = 3.14159265;
const RADIUS: i32 = 12;

// --- Pass 1: Horizontal Fresnel Wavefront Propagation ---
@group(0) @binding(0) var uSampH: sampler;
@group(0) @binding(1) var uFrameH: texture_2d<f32>;
@group(0) @binding(2) var uDepthH: texture_2d<f32>;
@group(0) @binding(3) var<uniform> uH: FresnelUniforms;
@group(0) @binding(4) var uReOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var uImOut: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn csFresnelH(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(uReOut);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let texel = 1.0 / vec2<f32>(dims);
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims);

  // Chromatic inverse-wavelength multipliers (R=650nm, G=532nm, B=460nm scaled by dispersion)
  let disp = uH.dispersion;
  let kLambda = vec3<f32>(
    1.0 - 0.24 * disp,
    1.0,
    1.0 + 0.28 * disp
  );
  let chirpScale = 0.22 / max(0.08, uH.propagation + 0.12);

  var accRe = vec3<f32>(0.0);
  var accIm = vec3<f32>(0.0);
  var wSum = 0.0;

  for (var dx = -RADIUS; dx <= RADIUS; dx = dx + 1) {
    let fdx = f32(dx);
    let sampleUv = clamp(uv + vec2<f32>(fdx * texel.x * (1.0 + uH.propagation * 1.6), 0.0), vec2<f32>(0.001), vec2<f32>(0.999));
    let rgb = textureSampleLevel(uFrameH, uSampH, sampleUv, 0.0).rgb;
    let amp = sqrt(max(rgb, vec3<f32>(0.0001)));

    var z = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (uH.hasDepth != 0u) {
      z = textureSampleLevel(uDepthH, uSampH, sampleUv, 0.0).r;
    }

    let phasePlate = z * uH.phaseDepth * 2.0 * PI;
    let env = exp(-(fdx * fdx) / (2.0 * f32(RADIUS * RADIUS) * 0.28));
    let chirp = chirpScale * fdx * fdx;

    let totalPhase = vec3<f32>(phasePlate) + kLambda * chirp;
    accRe += amp * cos(totalPhase) * env;
    accIm += amp * sin(totalPhase) * env;
    wSum += env;
  }

  let invW = 1.0 / max(wSum, 0.001);
  textureStore(uReOut, vec2<i32>(gid.xy), vec4<f32>(accRe * invW, 1.0));
  textureStore(uImOut, vec2<i32>(gid.xy), vec4<f32>(accIm * invW, 1.0));
}

// --- Pass 2: Vertical Fresnel Propagation & Intensity Reconstruction ---
@group(0) @binding(0) var uSampV: sampler;
@group(0) @binding(1) var uReIn: texture_2d<f32>;
@group(0) @binding(2) var uImIn: texture_2d<f32>;
@group(0) @binding(3) var uFrameV: texture_2d<f32>;
@group(0) @binding(4) var<uniform> uV: FresnelUniforms;
@group(0) @binding(5) var uOutV: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn csFresnelV(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(uOutV);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  // Use uReIn texel scale so vertical diffraction spread matches horizontal csFresnelH isotropically
  let texel = 1.0 / vec2<f32>(textureDimensions(uReIn));
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims);

  let disp = uV.dispersion;
  let kLambda = vec3<f32>(
    1.0 - 0.24 * disp,
    1.0,
    1.0 + 0.28 * disp
  );
  let chirpScale = 0.22 / max(0.08, uV.propagation + 0.12);

  var accRe = vec3<f32>(0.0);
  var accIm = vec3<f32>(0.0);
  var wSum = 0.0;

  for (var dy = -RADIUS; dy <= RADIUS; dy = dy + 1) {
    let fdy = f32(dy);
    let sampleUv = clamp(uv + vec2<f32>(0.0, fdy * texel.y * (1.0 + uV.propagation * 1.6)), vec2<f32>(0.001), vec2<f32>(0.999));
    let inRe = textureSampleLevel(uReIn, uSampV, sampleUv, 0.0).rgb;
    let inIm = textureSampleLevel(uImIn, uSampV, sampleUv, 0.0).rgb;

    let env = exp(-(fdy * fdy) / (2.0 * f32(RADIUS * RADIUS) * 0.28));
    let phase = kLambda * (chirpScale * fdy * fdy);
    let c = cos(phase);
    let s = sin(phase);

    // Complex multiply (inRe + i*inIm) * (c + i*s)
    accRe += (inRe * c - inIm * s) * env;
    accIm += (inRe * s + inIm * c) * env;
    wSum += env;
  }

  let invW = 1.0 / max(wSum, 0.001);
  let outRe = accRe * invW;
  let outIm = accIm * invW;

  // Diffracted irradiance |U_z|^2 + subtle zero-order blend for legibility
  let intensity = (outRe * outRe + outIm * outIm) * 2.15;
  let orig = textureSampleLevel(uFrameV, uSampV, uv, 0.0).rgb;
  let blend = clamp(uV.propagation * 1.25, 0.0, 1.0);
  let col = mix(orig, intensity, blend);

  textureStore(uOutV, vec2<i32>(gid.xy), vec4<f32>(col, 1.0));
}
