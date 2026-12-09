// Live-editable CustomWGSL node shader contract & default template.
//
// Standard Bind Group 0 (automatically prepended by RenderGraphExecutor):
//   @group(0) @binding(0) var uSamp    : sampler;
//   @group(0) @binding(1) var uTex0    : texture_2d<f32>; // Primary Texture2D input
//   @group(0) @binding(2) var uTex1    : texture_2d<f32>; // Secondary Texture2D input
//   @group(0) @binding(3) var uDepth   : texture_2d<f32>; // DepthField (r=depth, g=dx, b=dy, a=conf)
//   @group(0) @binding(4) var uFlow    : texture_2d<f32>; // VectorField (rg=uv vel, b=speed, a=conf)
//   @group(0) @binding(5) var uMask    : texture_2d<f32>; // MaskField (r=alpha, g=edge)
//   @group(0) @binding(6) var<uniform> u : CustomUniforms;
//
// CustomUniforms fields:
//   u.res   : vec2<f32>  (output width, height in px)
//   u.time  : f32        (elapsed seconds)
//   u.modVal: f32        (connected Scalar modulation value, or 0.0)
//   u.p     : vec4<f32>  (u0, u1, u2, u3 slider uniforms, modulated when bound)

export const CUSTOM_WGSL_PRELUDE = `struct CustomUniforms {
  res: vec2<f32>,
  time: f32,
  modVal: f32,
  p: vec4<f32>,
};

@group(0) @binding(0) var uSamp: sampler;
@group(0) @binding(1) var uTex0: texture_2d<f32>;
@group(0) @binding(2) var uTex1: texture_2d<f32>;
@group(0) @binding(3) var uDepth: texture_2d<f32>;
@group(0) @binding(4) var uFlow: texture_2d<f32>;
@group(0) @binding(5) var uMask: texture_2d<f32>;
@group(0) @binding(6) var<uniform> u: CustomUniforms;
@group(0) @binding(7) var uOut: texture_storage_2d<rgba16float, write>;

// Helper: sample primary texture with clamped UVs
fn sampleTex0(uv: vec2<f32>) -> vec4<f32> {
  return textureSampleLevel(uTex0, uSamp, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
}
fn sampleTex1(uv: vec2<f32>) -> vec4<f32> {
  return textureSampleLevel(uTex1, uSamp, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
}
fn sampleDepth(uv: vec2<f32>) -> vec4<f32> {
  return textureSampleLevel(uDepth, uSamp, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
}
fn sampleFlow(uv: vec2<f32>) -> vec4<f32> {
  return textureSampleLevel(uFlow, uSamp, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
}
fn sampleMask(uv: vec2<f32>) -> vec4<f32> {
  return textureSampleLevel(uMask, uSamp, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
}
`;

export const CUSTOM_WGSL_POSTLUDE = `
@compute @workgroup_size(8, 8)
fn csMain(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(uOut);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims);
  let col = shade(uv);
  textureStore(uOut, vec2<i32>(gid.xy), vec4<f32>(col.rgb, 1.0));
}
`;

export const CUSTOM_WGSL_PRELUDE_LINES = CUSTOM_WGSL_PRELUDE.split('\n').length - 1;

export const DEFAULT_CUSTOM_WGSL = `// Edit shade(uv) — compiles live on WebGPU with last-good fallback.
// Inputs: sampleTex0(uv), sampleTex1(uv), sampleDepth(uv), sampleFlow(uv), sampleMask(uv)
// Uniforms: u.res, u.time, u.modVal, u.p.x (u0), u.p.y (u1), u.p.z (u2), u.p.w (u3)
fn shade(uv: vec2<f32>) -> vec4<f32> {
  let d = sampleDepth(uv);
  let fl = sampleFlow(uv);
  let grad = d.gb;

  // Spectral refractive warp controlled by u0 (strength) and u1 (dispersion)
  let strength = u.p.x * 0.06;
  let disp = u.p.y * 0.015;
  let warp = grad * strength + fl.xy * u.p.z * 0.35;

  let r = sampleTex0(uv + warp * (1.0 + disp * 22.0)).r;
  let g = sampleTex0(uv + warp).g;
  let b = sampleTex0(uv + warp * (1.0 - disp * 22.0)).b;

  // Phase interference contours from depth + time
  let phase = sin(d.r * 38.0 - u.time * 2.4 + u.p.w * 12.0);
  let contour = smoothstep(0.86, 0.99, abs(phase)) * (0.18 + 0.35 * u.p.w);
  let tint = vec3<f32>(0.92, 0.72, 0.42) * contour;

  return vec4<f32>(vec3<f32>(r, g, b) + tint, 1.0);
}`;

export function assembleCustomWgsl(userCode: string): string {
  return `${CUSTOM_WGSL_PRELUDE}\n${userCode}\n${CUSTOM_WGSL_POSTLUDE}`;
}
