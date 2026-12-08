// Unpacks raw ORT depth GPU storage buffer into normalized [0, 1] rgba16float depthTex.

struct UnpackParams {
  modelWidth: u32,
  modelHeight: u32,
  texWidth: u32,
  texHeight: u32,
};

struct ReadBoundsBuffer {
  minBits: u32,
  maxBits: u32,
  smoothMin: f32,
  smoothMax: f32,
};

@group(0) @binding(0) var<uniform> params: UnpackParams;
@group(0) @binding(1) var<storage, read> rawDepthBuf: array<f32>;
@group(0) @binding(2) var<storage, read> bounds: ReadBoundsBuffer;
@group(0) @binding(3) var dstDepthTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn unpackDepth(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.texWidth || gid.y >= params.texHeight) {
    return;
  }
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(f32(params.texWidth), f32(params.texHeight));
  let mx = clamp(u32(uv.x * f32(params.modelWidth)), 0u, max(params.modelWidth, 1u) - 1u);
  let my = clamp(u32(uv.y * f32(params.modelHeight)), 0u, max(params.modelHeight, 1u) - 1u);

  let raw = rawDepthBuf[my * params.modelWidth + mx];
  let span = max(bounds.smoothMax - bounds.smoothMin, 1e-4);
  let norm = clamp((raw - bounds.smoothMin) / span, 0.0, 1.0);

  textureStore(dstDepthTex, vec2<i32>(gid.xy), vec4<f32>(norm, norm, 0.0, 1.0));
}
