// Blits GPUExternalTexture (which expires at end of JS task) into a persistent rgba8unorm frameTex.

struct BlitParams {
  outWidth: u32,
  outHeight: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: BlitParams;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var extTex: texture_external;
@group(0) @binding(3) var dstFrame: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8)
fn blitExternal(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.outWidth || gid.y >= params.outHeight) {
    return;
  }
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(f32(params.outWidth), f32(params.outHeight));
  let rgba = textureSampleBaseClampToEdge(extTex, linearSampler, uv);
  textureStore(dstFrame, vec2<i32>(gid.xy), vec4<f32>(rgba.rgb, 1.0));
}
