// Procedural animated optical test scene (runs on GPU when no webcam/video is active).
// Produces a rich moving RGB frame + synthetic depth channel in alpha so optical flow
// and depth-reactive shaders work immediately on frame 1.

struct SynthUniforms {
  time: f32,
  aspect: f32,
  width: f32,
  height: f32,
};

@group(0) @binding(0) var<uniform> u: SynthUniforms;
@group(0) @binding(1) var outFrame: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var outSynthDepth: texture_storage_2d<rgba16float, write>;

fn sdSphere(p: vec3<f32>, r: f32) -> f32 {
  return length(p) - r;
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
  let h = max(k - abs(a - b), 0.0) / k;
  return min(a, b) - h * h * k * 0.25;
}

fn mapScene(p: vec3<f32>, t: f32) -> f32 {
  let c1 = vec3<f32>(sin(t * 0.85) * 0.65, cos(t * 0.63) * 0.38, sin(t * 0.45) * 0.4);
  let c2 = vec3<f32>(cos(t * 0.72 + 1.7) * 0.62, sin(t * 0.91 + 0.5) * 0.42, cos(t * 0.55) * 0.35);
  let c3 = vec3<f32>(sin(t * 0.54 + 3.4) * 0.45, cos(t * 0.81 + 2.1) * 0.46, sin(t * 0.78 + 1.0) * 0.45);
  let c4 = vec3<f32>(cos(t * 1.1) * 0.28, sin(t * 0.47) * 0.25, -0.35 + sin(t * 0.6) * 0.25);

  var d = sdSphere(p - c1, 0.36);
  d = smin(d, sdSphere(p - c2, 0.32), 0.38);
  d = smin(d, sdSphere(p - c3, 0.29), 0.38);
  d = smin(d, sdSphere(p - c4, 0.24), 0.32);
  return d;
}

fn calcNormal(p: vec3<f32>, t: f32) -> vec3<f32> {
  let e = 0.004;
  return normalize(vec3<f32>(
    mapScene(p + vec3<f32>(e, 0.0, 0.0), t) - mapScene(p - vec3<f32>(e, 0.0, 0.0), t),
    mapScene(p + vec3<f32>(0.0, e, 0.0), t) - mapScene(p - vec3<f32>(0.0, e, 0.0), t),
    mapScene(p + vec3<f32>(0.0, 0.0, e), t) - mapScene(p - vec3<f32>(0.0, 0.0, e), t),
  ));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = u32(u.width);
  let h = u32(u.height);
  if (gid.x >= w || gid.y >= h) {
    return;
  }

  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(u.width, u.height);
  let ndc = vec2<f32>((uv.x - 0.5) * 2.0 * u.aspect, (0.5 - uv.y) * 2.0);

  let ro = vec3<f32>(0.0, 0.0, 2.35);
  let rd = normalize(vec3<f32>(ndc, -1.65));

  var dist = 0.0;
  var hit = false;
  for (var i = 0; i < 36; i = i + 1) {
    let p = ro + rd * dist;
    let d = mapScene(p, u.time);
    if (d < 0.003) {
      hit = true;
      break;
    }
    dist = dist + d;
    if (dist > 4.5) {
      break;
    }
  }

  // Subtle moving background grid so optical flow has crisp texture everywhere
  let bgWave = sin(uv.x * 24.0 + u.time * 0.9) * cos(uv.y * 18.0 - u.time * 0.7);
  var color = vec3<f32>(0.04, 0.05, 0.08) + vec3<f32>(0.025, 0.035, 0.055) * (bgWave * 0.5 + 0.5);
  var normDepth = 0.06 + 0.04 * (1.0 - uv.y);

  if (hit) {
    let p = ro + rd * dist;
    let n = calcNormal(p, u.time);
    let lightA = normalize(vec3<f32>(0.7, 0.8, 0.6));
    let lightB = normalize(vec3<f32>(-0.8, -0.3, 0.5));
    let diffA = max(dot(n, lightA), 0.0);
    let diffB = max(dot(n, lightB), 0.0);
    let fresnel = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);

    // Striated surface texture gives optical flow high-contrast structure on moving spheres
    let stripe = 0.5 + 0.5 * sin(p.x * 22.0 + p.y * 16.0 + u.time * 1.4);
    let baseAlbedo = mix(vec3<f32>(0.18, 0.42, 0.78), vec3<f32>(0.92, 0.42, 0.30), stripe);
    color = baseAlbedo * (0.18 + 0.82 * diffA) + vec3<f32>(0.18, 0.68, 0.72) * diffB * 0.45 + vec3<f32>(0.95, 0.92, 1.0) * fresnel * 0.55;

    // Inverse-like depth (closer = higher value in [0, 1], matching Depth Anything convention)
    normDepth = clamp(1.0 - (dist - 1.1) / 2.2, 0.12, 1.0);
  }

  textureStore(outFrame, vec2<i32>(gid.xy), vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
  textureStore(outSynthDepth, vec2<i32>(gid.xy), vec4<f32>(normDepth, normDepth, 0.0, 1.0));
}
