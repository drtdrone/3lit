// Back-to-front bitonic sort of the live list by distance from the camera. Steps that compare slots less than a block apart run
// together in workgroup memory (sort_block), the others take one dispatch each (sort_far). Which pass runs is in `pass_p`.
struct Particle { p0: vec4<f32>, p1: vec4<f32>, p2: vec4<f32> };
struct PartU { // the head of PartU in particles_sim.wgsl
  accel: vec4<f32>, wind: vec4<f32>, size: vec4<f32>, c0: vec4<f32>, c1: vec4<f32>, look2: vec4<f32>, cnt: vec4<f32>,
  misc: vec4<f32>,   // z = slots to sort (a power of two)
  quad: vec4<f32>,
  cam: vec4<f32>,    // camera eye position xyz
};
@group(0) @binding(0) var<storage, read> parts: array<Particle>;
@group(0) @binding(1) var<uniform> pu: PartU;
@group(0) @binding(2) var<storage, read> ctl: array<u32, 8>; // [1] = live count
@group(0) @binding(3) var<storage, read_write> alive: array<u32>;
@group(1) @binding(0) var<uniform> pass_p: vec4<u32>; // (j, k, 1 = first pass, 0)

const DEAD_SLOT: u32 = 0xFFFFFFFFu;
const BLOCK: u32 = 256u; // SORT_BLOCK in particles.rs

fn sort_key(idx: u32) -> f32 {
  if (idx == DEAD_SLOT) { return -1.0; }
  let d = parts[idx].p0.xyz - pu.cam.xyz;
  return dot(d, d);
}

// Lower slot of comparison t in a step that compares slots j apart
fn lower(t: u32, j: u32) -> u32 { return ((t & ~(j - 1u)) << 1u) | (t & (j - 1u)); }

// In stage k the final merge (k == n) has (slot & k) == 0: descending, far to near
fn wrong(slot: u32, k: u32, da: f32, db: f32) -> bool {
  if ((slot & k) != 0u) { return da > db; }
  return da < db;
}

var<workgroup> b_idx: array<u32, BLOCK>;
var<workgroup> b_key: array<f32, BLOCK>;

@compute @workgroup_size(128)
fn sort_block(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let n = u32(pu.misc.z);
  let first = pass_p.z != 0u;
  let base = g.x * BLOCK;
  for (var e = t; e < BLOCK; e += BLOCK / 2u) {
    let i = base + e;
    var v = DEAD_SLOT;
    // The list behind the live count is left over from earlier frames
    if (i < n && (!first || i < ctl[1])) { v = alive[i]; }
    b_idx[e] = v;
    b_key[e] = sort_key(v);
  }
  let last = select(pass_p.y, min(n, BLOCK), first);
  for (var k = select(pass_p.y, 2u, first); k <= last; k = k << 1u) {
    for (var j = min(k >> 1u, BLOCK >> 1u); j > 0u; j = j >> 1u) {
      workgroupBarrier();
      let a = lower(t, j);
      let b = a + j;
      let da = b_key[a];
      let db = b_key[b];
      if (wrong(base + a, k, da, db)) {
        let v = b_idx[a];
        b_idx[a] = b_idx[b]; b_key[a] = db;
        b_idx[b] = v; b_key[b] = da;
      }
    }
  }
  workgroupBarrier();
  for (var e = t; e < BLOCK; e += BLOCK / 2u) {
    if (base + e < n) { alive[base + e] = b_idx[e]; }
  }
}

@compute @workgroup_size(64)
fn sort_far(@builtin(global_invocation_id) id: vec3<u32>) {
  let j = pass_p.x;
  if (id.x >= u32(pu.misc.z) / 2u) { return; }
  let i = lower(id.x, j);
  let a = alive[i];
  let b = alive[i + j];
  if (wrong(i, pass_p.y, sort_key(a), sort_key(b))) {
    alive[i] = b;
    alive[i + j] = a;
  }
}
