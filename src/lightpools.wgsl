// Light pools (lightpools.rs): additive squares lying on a surface under a lamp, Gaussian falloff. Appended after shader.wgsl and
// compiled as one module (shares frame values). One instance per pool, four corners as a triangle strip.
struct LightPool { p: vec4<f32>, n: vec4<f32>, c: vec4<f32> }; // (centre, half width m), (normal, 0), (colour x intensity, 0)
struct PoolsU { ch: vec4<f32> }; // x = glow channel (Material::glow_ch numbering)
@group(1) @binding(43) var<storage, read> pl: array<LightPool>;
@group(1) @binding(44) var<storage, read> pl_i: array<f32>;
@group(1) @binding(45) var<uniform> plu: PoolsU;

struct POut { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) col: vec3<f32> };

fn pl_gain() -> f32 { let c = u32(plu.ch.x); return select(fr.glow[c / 4u][c % 4u], 1.0, c == 0u); }

@vertex
fn vs_pool(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> POut {
  var o: POut;
  o.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
  let q = pl[ii];
  let v = q.p.xyz - fr.cam.xyz;
  let dist = length(v);
  // Fog transmittance (the fog colour is not added: the pool is additive) and a fade from 1.2 to 2 km
  var f = 1.0 - smoothstep(1200.0, 2000.0, dist);
  if (fr.fog.x > 1.5) { f *= exp(-fr.fog.y * dist); } else if (fr.fog.x > 0.5) { f *= 1.0 - smoothstep(fr.fog.y, fr.fog.z, dot(v, fr.cam_fwd.xyz)); }
  let col = q.c.rgb * pl_i[ii] * pl_gain() * f;
  if (max(col.r, max(col.g, col.b)) < 1e-5 || q.p.w <= 0.0) { return o; }
  let n = q.n.xyz;
  var a = vec3<f32>(1.0, 0.0, 0.0);
  if (abs(n.x) > 0.9) { a = vec3<f32>(0.0, 1.0, 0.0); }
  let t = normalize(cross(n, a));
  let b = cross(n, t);
  let corner = vec2<f32>(f32(vi & 1u) * 2.0 - 1.0, f32(vi >> 1u) * 2.0 - 1.0);
  // Lifted 2 cm off the surface, then pulled 0.2 % of the distance toward the camera in depth (reverse-Z: larger is nearer)
  let w = q.p.xyz + n * 0.02 + (t * corner.x + b * corner.y) * q.p.w;
  o.clip = fr.view_proj * vec4<f32>(w, 1.0);
  o.clip.z = o.clip.z * 1.002;
  o.uv = corner;
  o.col = col;
  return o;
}

@fragment
fn fs_pool(i: POut) -> @location(0) vec4<f32> {
  let r2 = dot(i.uv, i.uv);
  let a = max((exp(-r2 * 2.2) - 0.11) / 0.89, 0.0);
  return out_space(vec4<f32>(i.col * a, 1.0));
}
