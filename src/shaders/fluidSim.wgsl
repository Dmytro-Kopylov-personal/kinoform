// Multi-pass 2D Eulerian Navier-Stokes Fluid & Gray-Scott Reaction-Diffusion Solver.
//
// Fluid mode (Chorin projection):
//   1. csAdvectVel      : Semi-Lagrangian velocity advection + OpticalFlow force injection + Mask obstacles
//   2. csDivergence     : Discrete velocity divergence div(u)
//   3. csJacobiPressure : Iterative Poisson pressure solve (8 Jacobi iterations)
//   4. csProjectVel     : Subtract grad(p) for incompressible divergence-free flow
//   5. csAdvectDye      : Semi-Lagrangian RGB dye advection seeded from live video frame
//
// Reaction-Diffusion mode (Gray-Scott PDE):
//   csReactionDiffusion : dU/dt = Du*lap(U) - U*V^2 + F*(1-U), dV/dt = Dv*lap(V) + U*V^2 - (F+k)*V
//                         seeded by OpticalFlow motion & live frame luma.

struct FluidUniforms {
  dt: f32,
  viscosity: f32,
  forceGain: f32,
  dyeFade: f32,
  hasFlow: u32,
  hasMask: u32,
  simMode: u32, // 0 = Navier-Stokes fluid, 1 = Gray-Scott reaction-diffusion
  time: f32,
};

@group(0) @binding(0) var uSamp: sampler;
@group(0) @binding(1) var uTexA: texture_2d<f32>; // Primary state input (vel / pressure / dye / rd)
@group(0) @binding(2) var uTexB: texture_2d<f32>; // Secondary input (flow / divergence / pressure / frame)
@group(0) @binding(3) var uMask: texture_2d<f32>; // Optional obstacle / seeding mask
@group(0) @binding(4) var<uniform> u: FluidUniforms;
@group(0) @binding(5) var uOut: texture_storage_2d<rgba16float, write>;

fn clampUv(uv: vec2<f32>) -> vec2<f32> {
  return clamp(uv, vec2<f32>(0.002), vec2<f32>(0.998));
}

@compute @workgroup_size(8, 8)
fn csAdvectVel(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(uOut);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims);

  let currVel = textureSampleLevel(uTexA, uSamp, uv, 0.0).xy;
  let backUv = clampUv(uv - currVel * u.dt * 0.45);
  var vel = textureSampleLevel(uTexA, uSamp, backUv, 0.0).xy * u.viscosity;

  if (u.hasFlow != 0u) {
    let fl = textureSampleLevel(uTexB, uSamp, uv, 0.0).xy;
    vel += fl * (u.forceGain * 5.2);
  } else {
    // Gentle autonomous curl stirring when OpticalFlow is unwired
    let s = sin(uv.y * 8.0 + u.time * 1.4) * cos(uv.x * 7.0 - u.time);
    let c = cos(uv.x * 9.0 + u.time * 1.1) * sin(uv.y * 6.0 + u.time * 0.9);
    vel += vec2<f32>(s, c) * (0.04 * u.forceGain);
  }

  // Mask acts as solid viscous damper / boundary
  if (u.hasMask != 0u) {
    let m = clamp(textureSampleLevel(uMask, uSamp, uv, 0.0).r, 0.0, 1.0);
    vel *= mix(1.0, 0.25, smoothstep(0.6, 0.95, m));
  }

  // Soft wall damping
  let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
  vel *= smoothstep(0.0, 0.04, edge);
  vel = clamp(vel, vec2<f32>(-2.5), vec2<f32>(2.5));

  textureStore(uOut, vec2<i32>(gid.xy), vec4<f32>(vel, 0.0, 1.0));
}

@compute @workgroup_size(8, 8)
fn csDivergence(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(uOut);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let texel = 1.0 / vec2<f32>(dims);
  let uv = (vec2<f32>(gid.xy) + 0.5) * texel;

  let vL = textureSampleLevel(uTexA, uSamp, clampUv(uv - vec2<f32>(texel.x, 0.0)), 0.0).x;
  let vR = textureSampleLevel(uTexA, uSamp, clampUv(uv + vec2<f32>(texel.x, 0.0)), 0.0).x;
  let vB = textureSampleLevel(uTexA, uSamp, clampUv(uv - vec2<f32>(0.0, texel.y)), 0.0).y;
  let vT = textureSampleLevel(uTexA, uSamp, clampUv(uv + vec2<f32>(0.0, texel.y)), 0.0).y;

  let div = 0.5 * ((vR - vL) + (vT - vB));
  textureStore(uOut, vec2<i32>(gid.xy), vec4<f32>(div, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(8, 8)
fn csJacobiPressure(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(uOut);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let texel = 1.0 / vec2<f32>(dims);
  let uv = (vec2<f32>(gid.xy) + 0.5) * texel;

  let pL = textureSampleLevel(uTexA, uSamp, clampUv(uv - vec2<f32>(texel.x, 0.0)), 0.0).r;
  let pR = textureSampleLevel(uTexA, uSamp, clampUv(uv + vec2<f32>(texel.x, 0.0)), 0.0).r;
  let pB = textureSampleLevel(uTexA, uSamp, clampUv(uv - vec2<f32>(0.0, texel.y)), 0.0).r;
  let pT = textureSampleLevel(uTexA, uSamp, clampUv(uv + vec2<f32>(0.0, texel.y)), 0.0).r;
  let div = textureSampleLevel(uTexB, uSamp, uv, 0.0).r;

  let p = (pL + pR + pB + pT - div) * 0.25;
  textureStore(uOut, vec2<i32>(gid.xy), vec4<f32>(p, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(8, 8)
fn csProjectVel(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(uOut);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let texel = 1.0 / vec2<f32>(dims);
  let uv = (vec2<f32>(gid.xy) + 0.5) * texel;

  var vel = textureSampleLevel(uTexA, uSamp, uv, 0.0).xy;
  let pL = textureSampleLevel(uTexB, uSamp, clampUv(uv - vec2<f32>(texel.x, 0.0)), 0.0).r;
  let pR = textureSampleLevel(uTexB, uSamp, clampUv(uv + vec2<f32>(texel.x, 0.0)), 0.0).r;
  let pB = textureSampleLevel(uTexB, uSamp, clampUv(uv - vec2<f32>(0.0, texel.y)), 0.0).r;
  let pT = textureSampleLevel(uTexB, uSamp, clampUv(uv + vec2<f32>(0.0, texel.y)), 0.0).r;

  vel -= 0.5 * vec2<f32>(pR - pL, pT - pB);
  textureStore(uOut, vec2<i32>(gid.xy), vec4<f32>(vel, 0.0, 1.0));
}

@compute @workgroup_size(8, 8)
fn csAdvectDye(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(uOut);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims);

  // uTexA = previous dye, uTexB = projected velocity, uMask = live video frame
  let vel = textureSampleLevel(uTexB, uSamp, uv, 0.0).xy;
  let backUv = clampUv(uv - vel * u.dt * 0.45);
  let advected = textureSampleLevel(uTexA, uSamp, backUv, 0.0).rgb * u.dyeFade;
  let src = textureSampleLevel(uMask, uSamp, uv, 0.0).rgb;

  let speed = clamp(length(vel) * 2.2, 0.0, 1.0);
  let inject = clamp(0.10 + speed * 0.48, 0.08, 0.65);
  let col = mix(advected, src, inject) + vec3<f32>(0.18, 0.34, 0.44) * speed * 0.14;
  textureStore(uOut, vec2<i32>(gid.xy), vec4<f32>(col, 1.0));
}

@compute @workgroup_size(8, 8)
fn csUpsampleDye(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(uOut);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims);
  let col = textureSampleLevel(uTexA, uSamp, uv, 0.0).rgb;
  textureStore(uOut, vec2<i32>(gid.xy), vec4<f32>(col, 1.0));
}

@compute @workgroup_size(8, 8)
fn csReactionDiffusion(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(uOut);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let texel = 1.0 / vec2<f32>(dims);
  let uv = (vec2<f32>(gid.xy) + 0.5) * texel;

  // uTexA = previous (U, V, _, _), uTexB = live frame, uMask = optical flow
  var ab = textureSampleLevel(uTexA, uSamp, uv, 0.0).xy;
  if (ab.x == 0.0 && ab.y == 0.0) {
    ab = vec2<f32>(1.0, 0.0);
  }

  let l = textureSampleLevel(uTexA, uSamp, clampUv(uv - vec2<f32>(texel.x, 0.0)), 0.0).xy;
  let r = textureSampleLevel(uTexA, uSamp, clampUv(uv + vec2<f32>(texel.x, 0.0)), 0.0).xy;
  let b = textureSampleLevel(uTexA, uSamp, clampUv(uv - vec2<f32>(0.0, texel.y)), 0.0).xy;
  let t = textureSampleLevel(uTexA, uSamp, clampUv(uv + vec2<f32>(0.0, texel.y)), 0.0).xy;
  let lap = (l + r + b + t) * 0.25 - ab;

  let src = textureSampleLevel(uTexB, uSamp, uv, 0.0).rgb;
  let luma = dot(src, vec3<f32>(0.2126, 0.7152, 0.0722));
  let flowMag = select(0.0, length(textureSampleLevel(uMask, uSamp, uv, 0.0).xy) * 18.0, u.hasFlow != 0u);

  let F = clamp(0.032 + luma * 0.022, 0.02, 0.065);
  let k = clamp(0.058 + (1.0 - clamp(u.forceGain * 0.3, 0.0, 0.9)) * 0.008, 0.052, 0.068);
  let uvv = ab.x * ab.y * ab.y;
  let stepDt = 0.85;

  var nextU = ab.x + (0.84 * lap.x - uvv + F * (1.0 - ab.x)) * stepDt;
  var nextV = ab.y + (0.42 * lap.y + uvv - (F + k) * ab.y) * stepDt;

  // Seed reagent V on motion or bright edges so patterns continuously react to live video
  if (flowMag > 0.22 || (luma > 0.78 && sin(uv.x * 40.0 + u.time) > 0.92)) {
    nextV = max(nextV, 0.38);
  }

  nextU = clamp(nextU, 0.0, 1.0);
  nextV = clamp(nextV, 0.0, 1.0);
  textureStore(uOut, vec2<i32>(gid.xy), vec4<f32>(nextU, nextV, luma, 1.0));
}

@compute @workgroup_size(8, 8)
fn csRenderRD(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(uOut);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims);

  // uTexA = RD state (U, V), uTexB = live frame
  let st = textureSampleLevel(uTexA, uSamp, uv, 0.0);
  let src = textureSampleLevel(uTexB, uSamp, uv, 0.0).rgb;
  let band = smoothstep(0.08, 0.42, st.y);
  let ridge = smoothstep(0.18, 0.26, st.y) - smoothstep(0.26, 0.36, st.y);
  let ink = mix(vec3<f32>(0.09, 0.14, 0.19), vec3<f32>(0.94, 0.90, 0.82), 1.0 - band);
  let accent = vec3<f32>(0.82, 0.52, 0.19) * ridge * 1.4;
  let col = mix(src * 0.55 + ink * 0.45, ink, 0.55) + accent;
  textureStore(uOut, vec2<i32>(gid.xy), vec4<f32>(col, 1.0));
}
