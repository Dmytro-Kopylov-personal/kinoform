// Two-input GPU Layer Compositor (Texture2D A + Texture2D B -> Texture2D Out)
// Modes:
//   0 = over       : Alpha/Mask-weighted linear interpolation
//   1 = add        : Additive luminous composite (HDR-preserving in rgba16float)
//   2 = screen     : Optical screen blend (1 - (1 - A)(1 - B))
//   3 = multiply   : Subtractive optical filter multiplication
//   4 = difference : Absolute difference (ideal for A/B layer delta inspection)
//   5 = depthMerge : Depth-plane composite splitting foreground/background at depthSplit

struct BlendUniforms {
  mode: u32,
  hasMask: u32,
  hasDepth: u32,
  _pad: u32,
  mixVal: f32,
  depthSplit: f32,
  _pad2: f32,
  _pad3: f32,
};

@group(0) @binding(0) var uSamp: sampler;
@group(0) @binding(1) var uLayerA: texture_2d<f32>;
@group(0) @binding(2) var uLayerB: texture_2d<f32>;
@group(0) @binding(3) var uMask: texture_2d<f32>;
@group(0) @binding(4) var uDepth: texture_2d<f32>;
@group(0) @binding(5) var<uniform> u: BlendUniforms;
@group(0) @binding(6) var uOut: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn csMain(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(uOut);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }

  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims);
  let a = textureSampleLevel(uLayerA, uSamp, uv, 0.0).rgb;
  let b = textureSampleLevel(uLayerB, uSamp, uv, 0.0).rgb;
  let mask = select(1.0, clamp(textureSampleLevel(uMask, uSamp, uv, 0.0).r, 0.0, 1.0), u.hasMask != 0u);
  let t = clamp(u.mixVal * mask, 0.0, 1.0);

  var blended = a;
  if (u.mode == 0u) {
    blended = mix(a, b, t);
  } else if (u.mode == 1u) {
    blended = a + b * t;
  } else if (u.mode == 2u) {
    let sc = vec3<f32>(1.0) - (vec3<f32>(1.0) - clamp(a, vec3<f32>(0.0), vec3<f32>(1.0))) *
                              (vec3<f32>(1.0) - clamp(b, vec3<f32>(0.0), vec3<f32>(1.0)));
    blended = mix(a, sc, t);
  } else if (u.mode == 3u) {
    blended = mix(a, a * b, t);
  } else if (u.mode == 4u) {
    blended = mix(a, abs(a - b) * 1.6, t);
  } else {
    // Depth Z-Merge: near depth (> depthSplit) takes Layer B, far takes Layer A
    let d = select(0.5, textureSampleLevel(uDepth, uSamp, uv, 0.0).r, u.hasDepth != 0u);
    let fg = smoothstep(u.depthSplit - 0.07, u.depthSplit + 0.07, d);
    blended = mix(a, b, fg * t);
  }

  textureStore(uOut, vec2<i32>(gid.xy), vec4<f32>(blended, 1.0));
}
