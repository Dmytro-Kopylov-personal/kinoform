// 65,536-Particle WebGPU Compute + Instanced Render Simulation.
//
// Memory layout: 32 bytes / particle (2.09 MB VRAM for 65,536 particles):
//   posLife : vec4<f32>(x, y, life, seed)
//   velCol  : vec4<f32>(vx, vy, hueShift, size)
//
// Pass 1 (csFade)    : Decays previous particle trail texture (ping-pong rgba16float)
// Pass 2 (csStep)    : Advects particles by OpticalFlow, DepthField gradients, MoveNet wrist dipoles & curl noise
// Pass 3 (vs/fsMain) : Additive instanced soft-disk splats directly into the trail texture

struct Particle {
  posLife: vec4<f32>,
  velCol: vec4<f32>,
};

struct ParticleUniforms {
  dt: f32,
  time: f32,
  turbulence: f32,
  flowForce: f32,
  decay: f32,
  pointSize: f32,
  hasFlow: u32,
  hasDepth: u32,
  hasMask: u32,
  hasPose: u32,
  width: f32,
  height: f32,
};

// --- Pass 1: Trail Decay Compute ---
@group(0) @binding(0) var uFadeSamp: sampler;
@group(0) @binding(1) var uFadePrev: texture_2d<f32>;
@group(0) @binding(2) var uFadeFrame: texture_2d<f32>;
@group(0) @binding(3) var<uniform> uFade: ParticleUniforms;
@group(0) @binding(4) var uFadeOut: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn csFade(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(uFadeOut);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims);
  let prev = textureSampleLevel(uFadePrev, uFadeSamp, uv, 0.0).rgb;
  let bg = textureSampleLevel(uFadeFrame, uFadeSamp, uv, 0.0).rgb * 0.16;
  let faded = max(prev * uFade.decay, bg);
  textureStore(uFadeOut, vec2<i32>(gid.xy), vec4<f32>(faded, 1.0));
}

// --- Pass 2: Particle Physics Compute ---
@group(0) @binding(0) var uSamp: sampler;
@group(0) @binding(1) var uFrame: texture_2d<f32>;
@group(0) @binding(2) var uFlow: texture_2d<f32>;
@group(0) @binding(3) var uDepth: texture_2d<f32>;
@group(0) @binding(4) var uMask: texture_2d<f32>;
@group(0) @binding(5) var<storage, read> uPose: array<vec4<f32>, 17>;
@group(0) @binding(6) var<storage, read_write> uParticles: array<Particle>;
@group(0) @binding(7) var<uniform> u: ParticleUniforms;

fn hash1(n: f32) -> f32 {
  return fract(sin(n * 127.1 + 311.7) * 43758.5453123);
}

fn curlField(p: vec2<f32>, t: f32) -> vec2<f32> {
  let a = sin(p.y * 9.0 + t * 1.1) * cos(p.x * 7.0 - t * 0.8);
  let b = cos(p.x * 8.5 + t * 0.9) * sin(p.y * 6.5 + t * 1.2);
  return vec2<f32>(a, b);
}

@compute @workgroup_size(256)
fn csStep(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let count = arrayLength(&uParticles);
  if (idx >= count) { return; }

  var pt = uParticles[idx];
  var pos = pt.posLife.xy;
  var life = pt.posLife.z;
  let seed = pt.posLife.w;
  var vel = pt.velCol.xy;

  let fi = f32(idx);

  // Initialize or respawn dead/out-of-bounds particles
  if (life <= 0.0 || pos.x < 0.0 || pos.x > 1.0 || pos.y < 0.0 || pos.y > 1.0) {
    let rx = hash1(fi * 1.13 + u.time * 13.7 + seed);
    let ry = hash1(fi * 2.41 + u.time * 19.3 + seed * 3.1);
    pos = vec2<f32>(rx, ry);
    // Bias respawn toward foreground mask or depth edges if available
    if (u.hasMask != 0u) {
      let m = textureSampleLevel(uMask, uSamp, pos, 0.0).r;
      if (m < 0.25) {
        pos = mix(pos, vec2<f32>(0.5, 0.5), 0.35);
      }
    }
    vel = (vec2<f32>(hash1(fi + u.time), hash1(fi * 3.7 - u.time)) - 0.5) * 0.04;
    life = 0.45 + 0.55 * hash1(fi * 0.77 + u.time * 5.3);
  }

  let uv = clamp(pos, vec2<f32>(0.002), vec2<f32>(0.998));

  // Optical flow advection
  if (u.hasFlow != 0u) {
    let fl = textureSampleLevel(uFlow, uSamp, uv, 0.0);
    vel += fl.xy * (u.flowForce * 3.2);
  }

  // Depth gradient tangential swirl (particles orbit object silhouettes)
  if (u.hasDepth != 0u) {
    let d = textureSampleLevel(uDepth, uSamp, uv, 0.0);
    let tangent = vec2<f32>(-d.b, d.g);
    vel += tangent * (0.28 * u.turbulence);
  }

  // MoveNet wrist & nose dipole vortices (indices 0=nose, 9=left wrist, 10=right wrist)
  if (u.hasPose != 0u) {
    var joints = array<u32, 3>(0u, 9u, 10u);
    for (var j = 0u; j < 3u; j = j + 1u) {
      let kp = uPose[joints[j]];
      if (kp.z > 0.25) {
        let delta = pos - kp.xy;
        let dist2 = dot(delta, delta) + 0.004;
        let vortex = vec2<f32>(-delta.y, delta.x) / dist2;
        vel += vortex * (0.00055 * (1.0 + kp.w * 4.0) * u.flowForce);
      }
    }
  }

  // Curl turbulence + viscous damping
  vel += curlField(pos, u.time) * (0.018 * u.turbulence);
  vel *= 0.92;
  let speed = length(vel);
  if (speed > 0.35) {
    vel = vel * (0.35 / speed);
  }

  pos += vel * clamp(u.dt, 0.002, 0.05) * 4.5;
  life -= clamp(u.dt, 0.002, 0.05) * (0.35 + speed * 2.0);

  let sampleCol = textureSampleLevel(uFrame, uSamp, clamp(pos, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
  let lum = dot(sampleCol, vec3<f32>(0.2126, 0.7152, 0.0722));
  let sizeBoost = clamp(0.7 + speed * 8.0 + lum * 0.6, 0.5, 2.2);

  uParticles[idx] = Particle(
    vec4<f32>(pos, life, seed),
    vec4<f32>(vel, clamp(lum, 0.1, 1.0), sizeBoost)
  );
}

// --- Pass 3: Instanced Soft-Disk Additive Splat Render ---
struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) local: vec2<f32>,
  @location(1) col: vec3<f32>,
  @location(2) alpha: f32,
};

@group(0) @binding(0) var uRenderSamp: sampler;
@group(0) @binding(1) var uRenderFrame: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> uRenderParticles: array<Particle>;
@group(0) @binding(3) var<uniform> uRender: ParticleUniforms;

@vertex
fn vsParticle(
  @builtin(vertex_index) vid: u32,
  @builtin(instance_index) iid: u32,
) -> VsOut {
  var quad = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0)
  );
  let pt = uRenderParticles[iid];
  let uv = clamp(pt.posLife.xy, vec2<f32>(0.0), vec2<f32>(1.0));
  let life = clamp(pt.posLife.z, 0.0, 1.0);
  let speed = length(pt.velCol.xy);

  let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let pxRadius = uRender.pointSize * pt.velCol.w * (1.2 + min(speed * 14.0, 2.0));
  let offsetNdc = quad[vid] * vec2<f32>(pxRadius * 2.0 / uRender.width, pxRadius * 2.0 / uRender.height);

  let baseRgb = textureSampleLevel(uRenderFrame, uRenderSamp, uv, 0.0).rgb;
  let warmBoost = vec3<f32>(1.05, 0.88, 0.62) * min(speed * 10.0, 0.7);
  let fadeEnv = smoothstep(0.0, 0.18, life) * (1.0 - smoothstep(0.72, 1.0, life));

  var out: VsOut;
  out.pos = vec4<f32>(ndc + offsetNdc, 0.0, 1.0);
  out.local = quad[vid];
  out.col = baseRgb * 0.95 + warmBoost + vec3<f32>(0.12, 0.24, 0.34) * 0.18;
  out.alpha = fadeEnv * 0.42;
  return out;
}

@fragment
fn fsParticle(in: VsOut) -> @location(0) vec4<f32> {
  let r2 = dot(in.local, in.local);
  if (r2 > 1.0) { discard; }
  let falloff = exp(-r2 * 3.2) * in.alpha;
  return vec4<f32>(in.col * falloff, falloff);
}
