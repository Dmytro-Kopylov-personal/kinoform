// Unpacks uploaded foreground alpha matte storage buffer into rgba16float maskTex
// using bilinear interpolation so 256px mattes upsample smoothly without stair-stepping.

struct UnpackMaskParams {
  modelWidth: u32,
  modelHeight: u32,
  texWidth: u32,
  texHeight: u32,
};

@group(0) @binding(0) var<uniform> params: UnpackMaskParams;
@group(0) @binding(1) var<storage, read> rawMaskBuf: array<f32>;
@group(0) @binding(2) var dstMaskTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn unpackMask(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.texWidth || gid.y >= params.texHeight) {
    return;
  }

  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(f32(params.texWidth), f32(params.texHeight));
  let maxX = max(params.modelWidth, 1u) - 1u;
  let maxY = max(params.modelHeight, 1u) - 1u;

  let sx = clamp(uv.x * f32(params.modelWidth) - 0.5, 0.0, f32(maxX));
  let sy = clamp(uv.y * f32(params.modelHeight) - 0.5, 0.0, f32(maxY));

  let x0 = u32(floor(sx));
  let y0 = u32(floor(sy));
  let x1 = min(x0 + 1u, maxX);
  let y1 = min(y0 + 1u, maxY);

  let tx = sx - f32(x0);
  let ty = sy - f32(y0);

  let row0 = y0 * params.modelWidth;
  let row1 = y1 * params.modelWidth;

  let m00 = rawMaskBuf[row0 + x0];
  let m10 = rawMaskBuf[row0 + x1];
  let m01 = rawMaskBuf[row1 + x0];
  let m11 = rawMaskBuf[row1 + x1];

  let top = mix(m00, m10, tx);
  let bot = mix(m01, m11, tx);
  let alpha = clamp(mix(top, bot, ty), 0.0, 1.0);

  textureStore(dstMaskTex, vec2<i32>(gid.xy), vec4<f32>(alpha, alpha, 0.0, 1.0));
}
