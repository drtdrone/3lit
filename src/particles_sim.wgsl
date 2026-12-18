// Particle compute: inject (CPU spawns from the inbox), step (one thread per slot: acceleration, linear drag toward the wind,
// collision planes that bounce or kill and may spawn splash particles into another system, ageing), compact (list of live slots
// and the instance count of the indirect draw). Every spawn takes its slot from the system's head counter (ctl[4]).
struct Particle { p0: vec4<f32>, p1: vec4<f32>, p2: vec4<f32> }; // (pos, age), (vel, life), (size scale, seed, distance flown, 0)
struct PartU {
  accel: vec4<f32>,  // xyz acceleration, w = dt
  wind: vec4<f32>,   // xyz wind, w = linear drag rate
  size: vec4<f32>,   // drawing: size at birth, at death, stretch, lit
  c0: vec4<f32>, c1: vec4<f32>,
  look2: vec4<f32>,  // drawing: x soft fade distance
  cnt: vec4<f32>,    // plane count, splash plane mask, frame seed, inbox count
  misc: vec4<f32>,   // capacity, splash target count, sort n_pow2, 0
  quad: vec4<f32>,   // quadratic drag k, breakup distance (0 = none), drag share before breakup, sideways kick at breakup
  cam: vec4<f32>,    // camera eye position xyz (for back-to-front depth sorting)
  dcol: vec4<f32>,   // x = depth-buffer collision (>0 bounce, <0 kill, 0 off), y = prev_vp valid (0/1)
  prev_vp: mat4x4<f32>, // previous frame view_proj for scene depth-buffer collision
  // per splash target: (count, cone half-angle, along-surface share, start disc radius), (speed share min, max, off-surface speed min, max),
  // (life min, max, size min, max), (target capacity, 0, 0, 0)
  splash: array<vec4<f32>, 12>,
  planes: array<vec4<f32>, 32>, // per plane: (centre, bounce), (normal, friction), (u axis, half u; 0 = unbounded), (v axis, half v)
};
@group(0) @binding(0) var<storage, read_write> parts: array<Particle>;
@group(0) @binding(1) var<uniform> pu: PartU;
@group(0) @binding(2) var<storage, read_write> ctl: array<atomic<u32>, 8>; // indirect draw (4 vertices, instances, 0, 0), head
@group(0) @binding(3) var<storage, read> inbox: array<Particle>;
@group(0) @binding(4) var<storage, read_write> alive: array<u32>;
// Splash targets (rings and their control words); a missing target is a 1-slot dummy with capacity 0 in the uniform
@group(0) @binding(5) var<storage, read_write> child0: array<Particle>;
@group(0) @binding(6) var<storage, read_write> child0_ctl: array<atomic<u32>, 8>;
@group(0) @binding(7) var<storage, read_write> child1: array<Particle>;
@group(0) @binding(8) var<storage, read_write> child1_ctl: array<atomic<u32>, 8>;
@group(0) @binding(9) var<storage, read_write> child2: array<Particle>;
@group(0) @binding(10) var<storage, read_write> child2_ctl: array<atomic<u32>, 8>;
@group(0) @binding(11) var t_prev_depth: texture_depth_2d;
@group(1) @binding(0) var<uniform> sort_p: vec4<u32>; // (j, k, 0, 0) for bitonic sort stage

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

fn put_child(t: u32, q: Particle) {
  let cap = u32(pu.splash[t * 4u + 3u].x);
  if (cap == 0u) { return; }
  if (t == 0u) { child0[atomicAdd(&child0_ctl[4], 1u) % cap] = q; }
  else if (t == 1u) { child1[atomicAdd(&child1_ctl[4], 1u) % cap] = q; }
  else { child2[atomicAdd(&child2_ctl[4], 1u) % cap] = q; }
}

fn spawn_splash(t: u32, h: vec3<f32>, v: vec3<f32>, n: vec3<f32>, seed: u32) {
  let s0 = pu.splash[t * 4u]; let s1 = pu.splash[t * 4u + 1u]; let s2 = pu.splash[t * 4u + 2u];
  let nfull = u32(s0.x);
  let count = nfull + select(0u, 1u, hash(seed) < fract(s0.x));
  if (count == 0u) { return; }
  let r = reflect(v, n);
  let vin = length(v);
  let d0 = select(n, r / max(length(r), 1e-6), length(r) > 1e-4);
  // Axes across the reflected direction (cone) and in the surface (crown, start disc)
  let a = normalize(cross(d0, select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(d0.z) > 0.9)));
  let b = cross(d0, a);
  let ta = normalize(cross(n, select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) > 0.9)));
  let tb = cross(n, ta);
  for (var j = 0u; j < count; j++) {
    let s = seed * 9u + j * 7u + t * 131u + 1u;
    let phi = hash(s) * 6.2831853;
    let th = sqrt(hash(s + 1u)) * s0.y;
    var dc = d0 * cos(th) + (a * cos(phi) + b * sin(phi)) * sin(th);
    if (dot(dc, n) < 0.05) { dc = normalize(dc + n * (0.05 - dot(dc, n))); } // never back into the surface
    let radial = ta * cos(phi) + tb * sin(phi);
    let sp = vin * mix(s1.x, s1.y, hash(s + 2u));
    let vel = mix(dc, radial, s0.z) * sp + n * mix(s1.z, s1.w, hash(s + 6u));
    let rr = s0.w * sqrt(hash(s + 7u));
    let p = h + n * 0.01 + radial * rr;
    put_child(t, Particle(vec4<f32>(p, 0.0), vec4<f32>(vel, mix(s2.x, s2.y, hash(s + 3u))),
                          vec4<f32>(mix(s2.z, s2.w, hash(s + 4u)), hash(s + 5u), 0.0, 0.0)));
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
  var dist = q.p2.z;
  if (pu.quad.x > 0.0) {
    // Quadratic drag, semi-implicit (stable for fast jets): v_rel / (1 + k |v_rel| dt)
    let rel = v - pu.wind.xyz;
    let before = pu.quad.y > 0.0 && dist < pu.quad.y;
    let k = pu.quad.x * length(rel) * select(1.0, pu.quad.z, before);
    v = pu.wind.xyz + rel / (1.0 + k * dt);
  }
  let d_new = dist + length(v) * dt;
  if (pu.quad.y > 0.0 && dist < pu.quad.y && d_new >= pu.quad.y) {
    let s = i * 2654435761u + u32(pu.cnt.z) * 40503u;
    let kick = vec3<f32>(hash(s) - 0.5, hash(s + 1u) - 0.5, hash(s + 2u) - 0.5) * 2.0;
    v += kick * length(v) * pu.quad.w;
  }
  q.p2.z = d_new;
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
    if ((mask & (1u << k)) != 0u) {
      for (var t = 0u; t < u32(pu.misc.y); t++) { spawn_splash(t, h, v, n, i * 7919u + u32(pu.cnt.z) * 104729u + k); }
    }
    if (c.w > 0.0) {
      let vn = dot(v, n);
      v = (v - n * vn) * (1.0 - nf.w) - n * vn * c.w;
      p = h + n * 1e-4;
    } else {
      q.p0.w = q.p1.w;
    }
    break;
  }
  // Scene depth-buffer collision against previous frame's opaque depth (requires set_scene_copy(true))
  if (pu.dcol.y > 0.5 && pu.dcol.x != 0.0 && q.p0.w < q.p1.w) {
    let dim = textureDimensions(t_prev_depth);
    if (dim.x > 1u) {
      let qc = pu.prev_vp * vec4<f32>(p, 1.0);
      if (qc.w > 0.05) {
        let ndc = qc.xyz / qc.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (all(uv > vec2<f32>(0.0)) && all(uv < vec2<f32>(1.0))) {
          let px = clamp(vec2<i32>(uv * vec2<f32>(dim)), vec2<i32>(0), vec2<i32>(dim) - vec2<i32>(1));
          let sz = textureLoad(t_prev_depth, px, 0);
          let qo = pu.prev_vp * vec4<f32>(p_old, 1.0);
          let oz = select(1.0, qo.z / max(qo.w, 1e-4), qo.w > 0.05);
          // Reverse-Z: larger depth is closer to the camera. Hit when crossing behind scene surface sz.
          if (sz > 0.0 && ndc.z < sz && oz >= sz - 0.05) {
            if (pu.dcol.x > 0.0) {
              v = -v * pu.dcol.x;
              p = p_old;
            } else {
              q.p0.w = q.p1.w;
            }
          }
        }
      }
    }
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

const DEAD_SLOT: u32 = 0xFFFFFFFFu;

fn sort_key(idx: u32) -> f32 {
  if (idx == DEAD_SLOT) { return -1.0; }
  let d = parts[idx].p0.xyz - pu.cam.xyz;
  return dot(d, d);
}

@compute @workgroup_size(64)
fn sort_init(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  let n = u32(pu.misc.z);
  if (i >= n) { return; }
  let live = atomicLoad(&ctl[1]);
  if (i >= live) { alive[i] = DEAD_SLOT; }
}

@compute @workgroup_size(64)
fn sort_step(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  let n = u32(pu.misc.z);
  if (i >= n) { return; }
  let j = sort_p.x;
  let k = sort_p.y;
  let ixj = i ^ j;
  if (ixj > i && ixj < n) {
    let a = alive[i];
    let b = alive[ixj];
    let da = sort_key(a);
    let db = sort_key(b);
    // Final merge (k == n) has (i & k) == 0 -> descending (far-to-near back-to-front).
    let asc = (i & k) != 0u;
    if ((asc && da > db) || (!asc && da < db)) {
      alive[i] = b;
      alive[ixj] = a;
    }
  }
}
