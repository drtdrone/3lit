// Light points (lightpoints.rs): camera-facing glow sprites for lamps seen from afar (street lamps, runway and approach lights,
// car head and tail lights). Appended after shader.wgsl and compiled as one module (shares frame values). One instance per point,
// four corners as a triangle strip, added to the scene colour (depth-tested, no depth write).
struct LightPoint { p: vec4<f32>, c: vec4<f32>, d: vec4<f32>, k: vec4<f32> }; // (pos, size m), (colour, min px), (axis dir, axis_min), (cos inner, cos outer, far_min, star)
struct PointsU { ch: vec4<f32> }; // x = glow channel (Material::glow_ch numbering)
@group(1) @binding(40) var<storage, read> lp: array<LightPoint>;
@group(1) @binding(41) var<storage, read> lp_i: array<f32>;
@group(1) @binding(42) var<uniform> lpu: PointsU;

struct LOut { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) col: vec3<f32>, @location(2) fl: vec3<f32> }; // fl = (flash level, radius px, star growth k)

fn lp_gain() -> f32 { let c = u32(lpu.ch.x); return select(fr.glow[c / 4u][c % 4u], 1.0, c == 0u); }
// Share of light that reaches the camera through the fog (the fog colour itself is not added: the sprite is additive)
fn lp_fog(p: vec3<f32>) -> f32 {
  let v = p - fr.cam.xyz;
  if (fr.fog.x > 1.5) { return exp(-fr.fog.y * length(v)); }
  if (fr.fog.x > 0.5) { return 1.0 - smoothstep(fr.fog.y, fr.fog.z, dot(v, fr.cam_fwd.xyz)); }
  return 1.0;
}

@vertex
fn vs_point(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> LOut {
  var o: LOut;
  o.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
  let q = lp[ii];
  let p = q.p.xyz;
  let to_cam = fr.cam.xyz - p;
  let dist = max(length(to_cam), 0.1);
  let depth = dot(p - fr.cam.xyz, fr.cam_fwd.xyz);
  if (depth < 0.05) { return o; }
  // Directional lights: dark behind (cone), brighter toward the axis (axis_min + (1 - axis_min) f²). Zero axis = all directions
  var lobe = 1.0;
  if (dot(q.d.xyz, q.d.xyz) > 0.25) {
    let f = dot(normalize(q.d.xyz), to_cam / dist);
    lobe = smoothstep(q.k.y, q.k.x, f) * (q.d.w + (1.0 - q.d.w) * f * f);
  }
  // Glow radius in pixels from its size in metres, never under min_px; below that it dims with its true size, down to far_min
  let px = q.p.w * fr.shadow_px.w / depth;
  var mn = q.c.w;
  var cap = 1.0;
  if (fr.probe.w > 0.0 && fr.probe.z < 0.5) {
    // Probe capture: the smallest radius covers the angle it has on screen, but at least 1.25 px of the coarser face, dimmed to
    // the same total light. Flashers are left out (a capture would freeze them)
    if (q.k.w > 0.0) { return o; }
    mn = max(q.c.w * fr.probe.w, 1e-3);
    let r = max(mn, px);
    cap = min(1.0, (r * r) / (1.25 * 1.25));
  }
  var sz = max(max(mn, px), select(0.0, 1.25, cap < 1.0));
  let dim = clamp(px / max(mn, 1e-3), q.k.z, 1.0) * cap;
  let col = q.c.rgb * lp_i[ii] * lobe * dim * lp_gain() * lp_fog(p);
  if (max(col.r, max(col.g, col.b)) < 1e-4) { return o; }
  let corner = vec2<f32>(f32(vi & 1u) * 2.0 - 1.0, f32(vi >> 1u) * 2.0 - 1.0);
  // Quad facing the camera, its half width = sz pixels at this depth (a circle, so camera roll does not matter)
  let tc = to_cam / dist;
  var right = normalize(cross(vec3<f32>(0.0, 0.0, 1.0), tc) + vec3<f32>(1e-5, 0.0, 0.0));
  var up = cross(tc, right);
  o.fl = vec3<f32>(0.0, sz, 1.0);
  if (q.k.w > 0.0) {
    // Flash star: grows with the flash level; rays follow the screen axes (camera right and up are the first two rows of view_proj)
    let level = clamp(lp_i[ii], 0.0, 1.0);
    let k = 1.0 + q.k.w * level;
    sz = min(sz * k, max(sz, 300.0));
    right = normalize(vec3<f32>(fr.view_proj[0].x, fr.view_proj[1].x, fr.view_proj[2].x));
    up = normalize(vec3<f32>(fr.view_proj[0].y, fr.view_proj[1].y, fr.view_proj[2].y));
    o.fl = vec3<f32>(level, sz, k);
  }
  let m = sz * depth / fr.shadow_px.w;
  o.clip = fr.view_proj * vec4<f32>(p + (right * corner.x + up * corner.y) * m, 1.0);
  o.uv = corner;
  o.col = col;
  return o;
}

// One diffraction ray along unit u: about 1.5 px wide (sz = quad half width in px), fading toward the quad edge
fn lp_ray(p: vec2<f32>, u: vec2<f32>, sz: f32) -> f32 {
  let along = abs(dot(p, u));
  let across = abs(p.x * u.y - p.y * u.x);
  return exp(-across * sz / 1.3) * pow(max(1.0 - along, 0.0), 2.2);
}

@fragment
fn fs_point(i: LOut) -> @location(0) vec4<f32> {
  let r = length(i.uv);
  var a = exp(-r * r * 9.0) * 1.2 + exp(-r * r * 2.5) * 0.25;
  if (i.fl.x > 0.0) {
    // Flash: the core shrinks by the growth so it keeps its pixel size; long rays along x and y, shorter ones on the diagonals
    let rc = r * i.fl.z;
    a = exp(-rc * rc * 6.0) * 1.6 + exp(-rc * rc * 1.2) * 0.45 + exp(-r * r * 5.0) * 0.12;
    let d = i.uv * 1.7;
    a += (lp_ray(i.uv, vec2<f32>(1.0, 0.0), i.fl.y) + lp_ray(i.uv, vec2<f32>(0.0, 1.0), i.fl.y)) * 1.1
       + (lp_ray(d, vec2<f32>(0.7071, 0.7071), i.fl.y) + lp_ray(d, vec2<f32>(0.7071, -0.7071), i.fl.y)) * 0.55;
  }
  a *= smoothstep(1.0, 0.75, r);
  return out_space(vec4<f32>(i.col * a, 1.0));
}
