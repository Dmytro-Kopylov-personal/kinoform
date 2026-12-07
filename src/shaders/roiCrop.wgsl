struct RoiParams {
  dstWidth: u32,
  dstHeight: u32,
  padding: f32,
  hasBoxes: f32,
};

@group(0) @binding(0) var<uniform> params: RoiParams;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var srcFrame: texture_2d<f32>;
// Each box i occupies two vec4<f32> entries:
//   boxes[i * 2]     = vec4(x0, y0, x1, y1) in normalized [0, 1] UV space
//   boxes[i * 2 + 1] = vec4(score, classId, 0, 0)
@group(0) @binding(3) var<storage, read> boxes: array<vec4<f32>, 16>;
@group(0) @binding(4) var dstRoiTex: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8)
fn cropRoi(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.dstWidth || gid.y >= params.dstHeight) {
    return;
  }

  let dstSize = vec2<f32>(
    f32(max(params.dstWidth, 1u)),
    f32(max(params.dstHeight, 1u))
  );
  let dstUv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / dstSize;

  let rect = boxes[0];
  let boxInfo = boxes[1];
  let hasValidPrimary =
    params.hasBoxes > 0.5 &&
    boxInfo.x > 0.05 &&
    rect.z > rect.x + 0.01 &&
    rect.w > rect.y + 0.01;

  var rectMin = vec2<f32>(0.25, 0.25);
  var rectMax = vec2<f32>(0.75, 0.75);

  if (hasValidPrimary) {
    let boxSize = vec2<f32>(rect.z - rect.x, rect.w - rect.y);
    let pad = max(params.padding, 0.0) * boxSize;
    rectMin = clamp(rect.xy - pad, vec2<f32>(0.0), vec2<f32>(1.0));
    rectMax = clamp(rect.zw + pad, vec2<f32>(0.0), vec2<f32>(1.0));
  }

  let srcUv = clamp(mix(rectMin, rectMax, dstUv), vec2<f32>(0.0), vec2<f32>(1.0));
  var color = textureSampleLevel(srcFrame, linearSampler, srcUv, 0.0);

  let isEdge =
    gid.x == 0u ||
    gid.y == 0u ||
    gid.x + 1u == params.dstWidth ||
    gid.y + 1u == params.dstHeight;

  if (isEdge) {
    let borderTint = select(
      vec3<f32>(0.62, 0.68, 0.76),
      vec3<f32>(0.36, 0.94, 0.88),
      hasValidPrimary
    );
    color = vec4<f32>(mix(color.rgb, borderTint, 0.55), 1.0);
  } else {
    color = vec4<f32>(color.rgb, 1.0);
  }

  textureStore(dstRoiTex, vec2<i32>(gid.xy), color);
}
