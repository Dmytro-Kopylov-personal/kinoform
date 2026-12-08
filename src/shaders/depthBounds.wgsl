// GPU-only parallel min/max reduction over raw ORT depth output buffer (zero CPU readbacks).

struct ReduceParams {
  count: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

struct BoundsBuffer {
  minBits: atomic<u32>,
  maxBits: atomic<u32>,
  smoothMin: f32,
  smoothMax: f32,
};

@group(0) @binding(0) var<uniform> params: ReduceParams;
@group(0) @binding(1) var<storage, read> rawDepthIn: array<f32>;
@group(0) @binding(2) var<storage, read_write> bounds: BoundsBuffer;

fn floatToSortableU32(f: f32) -> u32 {
  let bits = bitcast<u32>(f);
  let mask = select(0x80000000u, 0xffffffffu, (bits & 0x80000000u) != 0u);
  return bits ^ mask;
}

fn sortableU32ToFloat(u: u32) -> f32 {
  let mask = select(0x80000000u, 0xffffffffu, (u & 0x80000000u) == 0u);
  return bitcast<f32>(u ^ mask);
}

var<workgroup> wgMin: array<f32, 256>;
var<workgroup> wgMax: array<f32, 256>;

@compute @workgroup_size(1)
fn resetBounds() {
  atomicStore(&bounds.minBits, floatToSortableU32(1e20));
  atomicStore(&bounds.maxBits, floatToSortableU32(-1e20));
}

@compute @workgroup_size(256)
fn reduceBounds(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let stride = 4u;
  let base = gid.x * stride;
  var localMin = 1e20;
  var localMax = -1e20;

  for (var k = 0u; k < stride; k = k + 1u) {
    let idx = base + k;
    if (idx < params.count) {
      let v = rawDepthIn[idx];
      if ((bitcast<u32>(v) & 0x7fffffffu) < 0x7f800000u) {
        localMin = min(localMin, v);
        localMax = max(localMax, v);
      }
    }
  }

  wgMin[lid.x] = localMin;
  wgMax[lid.x] = localMax;
  workgroupBarrier();

  var offset = 128u;
  while (offset > 0u) {
    if (lid.x < offset) {
      wgMin[lid.x] = min(wgMin[lid.x], wgMin[lid.x + offset]);
      wgMax[lid.x] = max(wgMax[lid.x], wgMax[lid.x + offset]);
    }
    workgroupBarrier();
    offset = offset >> 1u;
  }

  if (lid.x == 0u) {
    atomicMin(&bounds.minBits, floatToSortableU32(wgMin[0]));
    atomicMax(&bounds.maxBits, floatToSortableU32(wgMax[0]));
  }
}

@compute @workgroup_size(1)
fn finalizeBounds() {
  let frameMin = sortableU32ToFloat(atomicLoad(&bounds.minBits));
  let frameMax = sortableU32ToFloat(atomicLoad(&bounds.maxBits));
  if (bounds.smoothMax <= bounds.smoothMin || bounds.smoothMax > 1e10) {
    bounds.smoothMin = frameMin;
    bounds.smoothMax = max(frameMax, frameMin + 1e-4);
  } else {
    bounds.smoothMin = mix(bounds.smoothMin, frameMin, 0.25);
    bounds.smoothMax = mix(bounds.smoothMax, max(frameMax, frameMin + 1e-4), 0.25);
  }
}
