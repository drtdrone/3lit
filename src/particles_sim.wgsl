// Particle compute: inject (CPU spawns from the inbox), step (one thread per slot: acceleration, linear drag toward the wind,
// collision planes that bounce or kill and may spawn splash particles into another system, ageing), compact (list of live slots
// and the instance count of the indirect draw). Every spawn takes its slot from the system's head counter (ctl[4]).
struct Particle { p0: vec4<f32>, p1: vec4<f32>, p2: vec4<f32> }; // (pos, age), (vel, life), (size scale, seed, 0, 0)
struct PartU {
  accel: vec4<f32>,  // xyz acceleration, w = dt
  wind: vec4<f32>,   // xyz wind, w = drag rate
  size: vec4<f32>,   // drawing: size at birth, at death, stretch, lit
  c0: vec4<f32>, c1: vec4<f32>,
  look2: vec4<f32>,  // drawing: x soft fade distance
  cnt: vec4<f32>,    // plane count, splash plane mask, frame seed, inbox count
  misc: vec4<f32>,   // capacity, splash target capacity, 0, 0
  splash: vec4<f32>, // count per hit, speed fraction, cone half-angle [rad], chance per hit
  splash2: vec4<f32>,// life min, life max, size min, size max
  planes: array<vec4<f32>, 32>, // per plane: (centre, bounce), (normal, friction), (u axis, half u; 0 = unbounded), (v axis, half v)
};
@group(0) @binding(0) var<storage, read_write> parts: array<Particle>;
@group(0) @binding(1) var<uniform> pu: PartU;
@group(0) @binding(2) var<storage, read_write> ctl: array<atomic<u32>, 8>; // indirect draw (4 vertices, instances, 0, 0), head
@group(0) @binding(3) var<storage, read> inbox: array<Particle>;
@group(0) @binding(4) var<storage, read_write> alive: array<u32>;
@group(0) @binding(5) var<storage, read_write> child: array<Particle>;
@group(0) @binding(6) var<storage, read_write> child_ctl: array<atomic<u32>, 8>;

@compute @workgroup_size(64)
fn inject(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= u32(pu.cnt.w)) { return; }
  let k = atomicAdd(&ctl[4], 1u) % u32(pu.misc.x);
  parts[k] = inbox[id.x];
}

fn hash(a: u32) -> f32 {
  var x = a * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  return f32((x >> 22u) ^ x) / 4294967295.0;
}

fn spawn_splash(h: vec3<f32>, v: vec3<f32>, n: vec3<f32>, seed: u32) {
  let ccap = u32(pu.misc.y);
  if (ccap == 0u || hash(seed) > pu.splash.w) { return; }
  let r = reflect(v, n);
  let speed = length(r) * pu.splash.y;
  let d0 = select(n, r / max(length(r), 1e-6), length(r) > 1e-4);
  // Two axes across the reflected direction for the cone
  let a = normalize(cross(d0, select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(d0.z) > 0.9)));
  let b = cross(d0, a);
  for (var j = 0u; j < u32(pu.splash.x); j++) {
    let s = seed * 9u + j * 3u + 1u;
    let phi = hash(s) * 6.2831853;
    let th = sqrt(hash(s + 1u)) * pu.splash.z;
    var d = d0 * cos(th) + (a * cos(phi) + b * sin(phi)) * sin(th);
    if (dot(d, n) < 0.05) { d = normalize(d + n * (0.05 - dot(d, n))); } // never back into the surface
    let sp = speed * mix(0.5, 1.0, hash(s + 2u));
    let k = atomicAdd(&child_ctl[4], 1u) % ccap;
    child[k] = Particle(vec4<f32>(h + n * 0.01, 0.0), vec4<f32>(d * sp, mix(pu.splash2.x, pu.splash2.y, hash(s + 3u))),
                        vec4<f32>(mix(pu.splash2.z, pu.splash2.w, hash(s + 4u)), hash(s + 5u), 0.0, 0.0));
  }
}

@compute @workgroup_size(64)
fn step(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= u32(pu.misc.x)) { return; }
  var q = parts[i];
  if (q.p0.w >= q.p1.w) { return; }
  let dt = pu.accel.w;
  let p_old = q.p0.xyz;
  var v = q.p1.xyz + pu.accel.xyz * dt;
  v = pu.wind.xyz + (v - pu.wind.xyz) * exp(-pu.wind.w * dt); // drag relaxes velocity toward the wind
  var p = p_old + v * dt;
  let np = u32(pu.cnt.x);
  let mask = u32(pu.cnt.y);
  for (var k = 0u; k < np; k++) {
    let c = pu.planes[k * 4u]; let nf = pu.planes[k * 4u + 1u]; let u = pu.planes[k * 4u + 2u]; let w = pu.planes[k * 4u + 3u];
    let n = nf.xyz;
    let so = dot(p_old - c.xyz, n);
    let sn = dot(p - c.xyz, n);
    if (so < 0.0 || sn >= 0.0) { continue; } // only crossings from the front side
    let h = mix(p_old, p, so / (so - sn));
    let rel = h - c.xyz;
    if (u.w > 0.0 && abs(dot(rel, u.xyz)) > u.w) { continue; }
    if (w.w > 0.0 && abs(dot(rel, w.xyz)) > w.w) { continue; }
    if ((mask & (1u << k)) != 0u) { spawn_splash(h, v, n, i * 7919u + u32(pu.cnt.z) * 104729u + k); }
    if (c.w > 0.0) {
      let vn = dot(v, n);
      v = (v - n * vn) * (1.0 - nf.w) - n * vn * c.w;
      p = h + n * 1e-4;
    } else {
      q.p0.w = q.p1.w;
    }
    break;
  }
  q.p0 = vec4<f32>(p, min(q.p0.w + dt, q.p1.w));
  q.p1 = vec4<f32>(v, q.p1.w);
  parts[i] = q;
}

@compute @workgroup_size(64)
fn compact(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= u32(pu.misc.x)) { return; }
  let q = parts[i];
  if (q.p0.w >= q.p1.w) { return; }
  alive[atomicAdd(&ctl[1], 1u)] = i;
}
