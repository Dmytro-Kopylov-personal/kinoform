// Single-workgroup parallel GPU reduction for Scalar Modulation Bus extractors.
// Reduces a 16x16 stratified grid (256 samples) over OpticalFlow + DepthField into 16 bytes:
//   outStats = vec4<f32>(meanFlowSpeed, maxFlowSpeed, meanDepth, nearestDepth)
// Read back asynchronously via a 3-slot MAP_READ ring buffer (16 bytes/frame, zero stalls).

@group(0) @binding(0) var uSamp: sampler;
@group(0) @binding(1) var uFlow: texture_2d<f32>;
@group(0) @binding(2) var uDepth: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> outStats: vec4<f32>;

var<workgroup> wgFlowSum: array<f32, 256>;
var<workgroup> wgFlowMax: array<f32, 256>;
var<workgroup> wgDepthSum: array<f32, 256>;
var<workgroup> wgDepthMax: array<f32, 256>;

@compute @workgroup_size(16, 16)
fn csMain(@builtin(local_invocation_id) lid: vec3<u32>) {
  let idx = lid.y * 16u + lid.x;
  let uv = (vec2<f32>(lid.xy) + 0.5) / 16.0;

  let fl = textureSampleLevel(uFlow, uSamp, uv, 0.0);
  let speed = length(fl.xy) * 22.0;
  let d = clamp(textureSampleLevel(uDepth, uSamp, uv, 0.0).r, 0.0, 1.0);

  wgFlowSum[idx] = speed;
  wgFlowMax[idx] = speed;
  wgDepthSum[idx] = d;
  wgDepthMax[idx] = d;
  workgroupBarrier();

  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (idx < stride) {
      wgFlowSum[idx] += wgFlowSum[idx + stride];
      wgFlowMax[idx] = max(wgFlowMax[idx], wgFlowMax[idx + stride]);
      wgDepthSum[idx] += wgDepthSum[idx + stride];
      wgDepthMax[idx] = max(wgDepthMax[idx], wgDepthMax[idx + stride]);
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  if (idx == 0u) {
    outStats = vec4<f32>(
      clamp(wgFlowSum[0] / 256.0, 0.0, 2.0),
      clamp(wgFlowMax[0], 0.0, 2.0),
      clamp(wgDepthSum[0] / 256.0, 0.0, 1.0),
      clamp(wgDepthMax[0], 0.0, 1.0)
    );
  }
}
