// 2x Gaussian/tent luminance pyramid downsample pass.
// Anti-aliases luminance in .r across 9 bilinear taps so coarse-to-fine optical flow
// tracks large motion cleanly without spatial aliasing.

struct DownParams {
  dstWidth: u32,
  dstHeight: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: DownParams;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var srcTex: texture_2d<f32>;
@group(0) @binding(3) var dstTex: texture_storage_2d<rgba16float, write>;

fn sampleSrc(uv: vec2<f32>) -> f32 {
  return textureSampleLevel(srcTex, linearSampler, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
}

@compute @workgroup_size(8, 8)
fn downsample(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.dstWidth || gid.y >= params.dstHeight) {
    return;
  }

  let dstDims = vec2<f32>(f32(params.dstWidth), f32(params.dstHeight));
  let srcDims = vec2<f32>(textureDimensions(srcTex, 0));
  let invSrc = 1.0 / max(srcDims, vec2<f32>(1.0));
  let uv = (vec2<f32>(gid.xy) + 0.5) / dstDims;

  // 9-tap separable tent/Gaussian filter in source texel space
  let c  = sampleSrc(uv);
  let l  = sampleSrc(uv + vec2<f32>(-invSrc.x, 0.0));
  let r  = sampleSrc(uv + vec2<f32>( invSrc.x, 0.0));
  let u  = sampleSrc(uv + vec2<f32>(0.0, -invSrc.y));
  let d  = sampleSrc(uv + vec2<f32>(0.0,  invSrc.y));
  let ul = sampleSrc(uv + vec2<f32>(-invSrc.x, -invSrc.y));
  let ur = sampleSrc(uv + vec2<f32>( invSrc.x, -invSrc.y));
  let dl = sampleSrc(uv + vec2<f32>(-invSrc.x,  invSrc.y));
  let dr = sampleSrc(uv + vec2<f32>( invSrc.x,  invSrc.y));

  let y = 0.25 * c + 0.125 * (l + r + u + d) + 0.0625 * (ul + ur + dl + dr);

  textureStore(dstTex, vec2<i32>(gid.xy), vec4<f32>(y, 0.0, 0.0, 1.0));
}
