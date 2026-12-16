// Particle drawing (camera-facing quads, optionally stretched along velocity). Appended after shader.wgsl and compiled as one module
// (shares frame values and fog). The simulation step is particles_sim.wgsl.
struct Particle { p0: vec4<f32>, p1: vec4<f32>, p2: vec4<f32> }; // (pos, age), (vel, life), (size scale, seed, 0, 0)
struct PartU {
  accel: vec4<f32>,  // xyz acceleration [m/s²], w = dt [s]
  wind: vec4<f32>,   // xyz wind [m/s] x coupling, w = drag [1/s]
  floor: vec4<f32>,  // x floor height [m], y bounce (0 = die on the floor), z floor on, w capacity
  size: vec4<f32>,   // x size at birth, y size at death [m], z velocity stretch [s], w lit (0 unlit .. 1 lit by sun and sky)
  c0: vec4<f32>,     // colour at birth (linear rgb, alpha)
  c1: vec4<f32>,     // colour at death
};
@group(1) @binding(30) var<storage, read> parts: array<Particle>;
@group(1) @binding(31) var<uniform> pu: PartU;

struct POut { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) col: vec4<f32> };

// Four corners as a triangle strip; lighting and fog are worked out once per corner (a particle is small, so per-pixel adds nothing)
@vertex
fn vs_particle(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> POut {
  var o: POut;
  let q = parts[ii];
  if (q.p0.w >= q.p1.w) { o.clip = vec4<f32>(0.0, 0.0, -2.0, 1.0); return o; } // dead: outside the clip volume
  let f = clamp(q.p0.w / max(q.p1.w, 1e-4), 0.0, 1.0);
  let s = mix(pu.size.x, pu.size.y, f) * q.p2.x;
  let corner = vec2<f32>(f32(vi & 1u) * 2.0 - 1.0, f32(vi >> 1u) * 2.0 - 1.0);
  let p = q.p0.xyz;
  let to_cam = normalize(fr.cam.xyz - p);
  var right = normalize(cross(vec3<f32>(0.0, 0.0, 1.0), to_cam) + vec3<f32>(1e-5, 0.0, 0.0));
  var up = cross(to_cam, right);
  var half_len = s * 0.5;
  // Stretched along the velocity seen across the view: streaks for fast jets and rain
  let v = q.p1.xyz;
  let vs = v - to_cam * dot(v, to_cam);
  let vl = length(vs);
  if (pu.size.z > 0.0 && vl > 1e-3) {
    up = vs / vl;
    right = normalize(cross(up, to_cam));
    half_len = s * 0.5 + vl * pu.size.z * 0.5;
  }
  let w = p + right * corner.x * s * 0.5 + up * corner.y * half_len;
  o.clip = fr.view_proj * vec4<f32>(w, 1.0);
  o.uv = corner;
  let c = mix(pu.c0, pu.c1, f);
  // Lit: sky from above and the sun, brighter when the sun is behind the particle (forward scattering of water drops)
  let fwd = 0.6 + 0.8 * pow(max(dot(-to_cam, fr.sun_dir.xyz), 0.0), 4.0);
  let light = fr.hemi_sky.rgb + fr.sun_col.rgb * fwd * 0.5;
  o.col = vec4<f32>(fog_mix(mix(c.rgb, c.rgb * light, pu.size.w), p), c.a);
  return o;
}

@fragment
fn fs_particle(i: POut) -> @location(0) vec4<f32> {
  let r2 = min(dot(i.uv, i.uv), 1.0);
  return vec4<f32>(i.col.rgb, i.col.a * (1.0 - r2) * (1.0 - r2));
}
