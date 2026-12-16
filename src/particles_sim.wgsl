// Particle step (one thread per slot): gravity and other acceleration, linear drag toward the wind, floor bounce or death, ageing.
struct Particle { p0: vec4<f32>, p1: vec4<f32>, p2: vec4<f32> };
struct PartU { accel: vec4<f32>, wind: vec4<f32>, floor: vec4<f32>, size: vec4<f32>, c0: vec4<f32>, c1: vec4<f32> };
@group(0) @binding(0) var<storage, read_write> parts: array<Particle>;
@group(0) @binding(1) var<uniform> pu: PartU;

@compute @workgroup_size(64)
fn step(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= u32(pu.floor.w)) { return; }
  var q = parts[i];
  if (q.p0.w >= q.p1.w) { return; }
  let dt = pu.accel.w;
  var v = q.p1.xyz + pu.accel.xyz * dt;
  v = pu.wind.xyz + (v - pu.wind.xyz) * exp(-pu.wind.w * dt); // drag relaxes velocity toward the wind
  var p = q.p0.xyz + v * dt;
  if (pu.floor.z > 0.5 && p.z < pu.floor.x) {
    if (pu.floor.y > 0.0) { p.z = pu.floor.x; v = vec3<f32>(v.xy * 0.6, -v.z * pu.floor.y); }
    else { q.p0.w = q.p1.w; }
  }
  q.p0 = vec4<f32>(p, min(q.p0.w + dt, q.p1.w));
  q.p1 = vec4<f32>(v, q.p1.w);
  parts[i] = q;
}
