// Downsamples current video frame to filtered luminance (rgba16float) for 60fps Lucas-Kanade optical flow.

struct LumaParams {
  width: u32,
  height: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: LumaParams;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var srcFrame: texture_2d<f32>;
@group(0) @binding(3) var dstLuma: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn extractLuma(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }
  let dims = vec2<f32>(f32(params.width), f32(params.height));
  let uv = (vec2<f32>(gid.xy) + 0.5) / dims;
  let texel = 0.5 / dims;

  let c0 = textureSampleLevel(srcFrame, linearSampler, uv + vec2<f32>(-texel.x, -texel.y), 0.0).rgb;
  let c1 = textureSampleLevel(srcFrame, linearSampler, uv + vec2<f32>( texel.x, -texel.y), 0.0).rgb;
  let c2 = textureSampleLevel(srcFrame, linearSampler, uv + vec2<f32>(-texel.x,  texel.y), 0.0).rgb;
  let c3 = textureSampleLevel(srcFrame, linearSampler, uv + vec2<f32>( texel.x,  texel.y), 0.0).rgb;
  let rgb = 0.25 * (c0 + c1 + c2 + c3);
  let y = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));

  textureStore(dstLuma, vec2<i32>(gid.xy), vec4<f32>(y, 0.0, 0.0, 1.0));
}
