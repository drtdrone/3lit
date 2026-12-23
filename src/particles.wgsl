// Particle drawing (camera-facing quads, optionally stretched along velocity), one instance per live slot (alive list from
// the compact step, indirect draw). Appended after shader.wgsl and compiled as one module (shares frame values and fog).
// The simulation is particles_sim.wgsl. group(3) = scene copy (colour, depth): with the copy on, particles fade where they
// meet surfaces and clear water bends what is behind; with it off the copy is a 1-pixel image and neither happens.
struct Particle { p0: vec4<f32>, p1: vec4<f32>, p2: vec4<f32> }; // (pos, age), (vel, life), (size scale, seed, 0, 0)
struct PartU {
  accel: vec4<f32>, wind: vec4<f32>,
  size: vec4<f32>,   // x size at birth, y size at death [m], z velocity stretch [s], w lit (0 unlit .. 1 lit by sun and sky)
  c0: vec4<f32>,     // colour at birth (linear rgb, alpha)
  c1: vec4<f32>,     // colour at death
  look2: vec4<f32>,  // x soft fade distance [m] (0 = off), y refraction strength (0 = off)
};
const MIN_PX: f32 = 1.5;
@group(1) @binding(30) var<storage, read> parts: array<Particle>;
@group(1) @binding(31) var<uniform> pu: PartU;
@group(1) @binding(32) var<storage, read> alive: array<u32>;
@group(1) @binding(33) var<uniform> pside: vec4<f32>; // (0 all particles / 1 those below z / 2 the others, z [m], 0, 0)
@group(3) @binding(0) var p_scene: texture_2d<f32>;
@group(3) @binding(1) var p_sdepth: texture_depth_2d;

// dz = (view depth, near); lens = (radius in pixels, 1 if stretched (drawn as a cylinder across its width)); right, up, to_cam = quad axes
struct POut { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) col: vec4<f32>, @location(2) dz: vec2<f32>,
  @location(3) lens: vec2<f32>, @location(4) right: vec3<f32>, @location(5) up: vec3<f32>, @location(6) to_cam: vec3<f32>,
  @location(7) sun: f32, @location(8) seed_age: vec2<f32> };

// Sunlight reaching the particle: one tap of the near shadow cascade (a particle is small; the 3x3 filter adds nothing)
fn sun_at(p: vec3<f32>) -> f32 {
  if (fr.sun_col.w < 0.5) { return 1.0; }
  if (fr.rays.x > 0.5 && sun_ray(p, vec3<f32>(0.0)) <= 0.0) { return 0.0; }
  let q = fr.shadow_vp * vec4<f32>(p, 1.0);
  let uv = vec2<f32>(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);
  if (any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0)) || q.z > 1.0) { return 1.0; }
  return textureSampleCompareLevel(t_shadow, s_cmp, uv, 0, q.z + fr.shadow_px.y);
}

// Four corners as a triangle strip; lighting and fog are worked out once per corner (a particle is small, so per-pixel adds nothing)
@vertex
fn vs_particle(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> POut {
  var o: POut;
  let q = parts[alive[ii]];
  let f = clamp(q.p0.w / max(q.p1.w, 1e-4), 0.0, 1.0);
  let c = mix(pu.c0, pu.c1, f);
  // Fully faded (no pixel would change an 8-bit colour): drop the quad. Fading mist is often largest at the end of its life
  if (c.a < 1.0 / 255.0 || (pside.x > 0.5 && (q.p0.z < pside.y) != (pside.x < 1.5))) { o.clip = vec4<f32>(0.0, 0.0, -2.0, 1.0); return o; }
  var s = mix(pu.size.x, pu.size.y, f) * q.p2.x;
  // Drops smaller than a pixel would vanish between pixel centres (a far jet of 2 cm drops): draw them at least
  // MIN_PX wide and fade them by the share of that width they really cover, like an anti-aliased thin line
  var cover = 1.0;
  let depth = max(dot(q.p0.xyz - fr.cam.xyz, fr.cam_fwd.xyz), 1e-3);
  let px = s * fr.shadow_px.w / depth;
  if (px < MIN_PX) { cover = px / MIN_PX; s = s / max(cover, 1e-4); }
  let corner = vec2<f32>(f32(vi & 1u) * 2.0 - 1.0, f32(vi >> 1u) * 2.0 - 1.0);
  let p = q.p0.xyz;
  let to_cam = normalize(fr.cam.xyz - p);
  var right = normalize(cross(vec3<f32>(0.0, 0.0, 1.0), to_cam) + vec3<f32>(1e-5, 0.0, 0.0));
  var up = cross(to_cam, right);
  var half_len = s * 0.5;
  var cyl = 0.0;
  // Stretched along the velocity seen across the view: streaks for fast jets and rain
  let v = q.p1.xyz;
  let vs = v - to_cam * dot(v, to_cam);
  let vl = length(vs);
  if (pu.size.z > 0.0 && vl > 1e-3) {
    up = vs / vl;
    right = normalize(cross(up, to_cam));
    half_len = s * 0.5 + vl * pu.size.z * 0.5;
    cyl = 1.0;
  } else if (pu.look2.x > 0.0 && pu.look2.y <= 0.0) {
    // Random initial rotation + slow per-particle angular velocity breaks circular "beads-on-a-string" symmetry for smoke/mist
    let ang0 = q.p2.y * 6.2831853;
    let ang_v = (fract(q.p2.y * 17.31) - 0.5) * 0.72;
    let ang = ang0 + q.p0.w * ang_v;
    let ca = cos(ang);
    let sa = sin(ang);
    let r_rot = right * ca + up * sa;
    let u_rot = -right * sa + up * ca;
    right = r_rot;
    up = u_rot;
  }
  let w = p + right * corner.x * s * 0.5 + up * corner.y * half_len;
  o.clip = fr.view_proj * vec4<f32>(w, 1.0);
  o.uv = corner;
  // Reverse-Z infinite projection: clip.z is the near distance, clip.w the view depth
  o.dz = vec2<f32>(o.clip.w, o.clip.z);
  o.lens = vec2<f32>(s * 0.5 * fr.shadow_px.w / max(o.clip.w, 1e-3), cyl);
  o.right = right; o.up = up; o.to_cam = to_cam;
  o.sun = sun_at(p);
  o.seed_age = vec2<f32>(q.p2.y, q.p0.w);
  // Lit: sky from above and the sun, brighter when the sun is behind the particle (forward scattering of water drops)
  let fwd = 0.6 + 0.8 * pow(max(dot(-to_cam, fr.sun_dir.xyz), 0.0), 4.0);
  let light = fr.hemi_sky.rgb + fr.sun_col.rgb * fwd * 0.5 * o.sun;
  o.col = vec4<f32>(fog_mix(mix(c.rgb, c.rgb * light, pu.size.w), p), c.a * cover);
  return o;
}

@fragment
fn fs_particle(i: POut) -> @location(0) vec4<f32> {
  let r2 = min(dot(i.uv, i.uv), 1.0);
  var soft = 1.0;
  let dim = textureDimensions(p_sdepth);
  if (pu.look2.x > 0.0 && dim.x > 1u) {
    let spx = clamp(vec2<i32>(i.clip.xy * fr.water2.zw * vec2<f32>(dim)), vec2<i32>(0), vec2<i32>(dim) - vec2<i32>(1));
    let d = textureLoad(p_sdepth, spx, 0);
    if (d > 0.0) { soft = clamp((i.dz.y / d - i.dz.x) / pu.look2.x, 0.0, 1.0); }
  }
  if (pu.look2.y > 0.0) { return refracted(i, r2, soft); }
  var mask = (1.0 - r2) * (1.0 - r2);
  if (pu.look2.x > 0.0) {
    // 2-octave procedural value-noise alpha erosion scrolling with UV & age for billowing smoke/mist silhouettes
    let sd = i.seed_age.x * 37.17;
    let ag = i.seed_age.y;
    let nuv = i.uv * 1.45 + vec2<f32>(sd + ag * 0.18, sd * 0.73 - ag * 0.26);
    let n0 = vnoise(nuv);
    let n1 = vnoise(nuv * 2.15 + vec2<f32>(4.3 - ag * 0.35, 1.9 + ag * 0.22));
    let n_puff = n0 * 0.65 + n1 * 0.35;
    let radial = max(1.0 - r2, 0.0);
    mask = smoothstep(0.16, 0.76, radial * (0.62 + 0.88 * n_puff) - 0.15 * (1.0 - n_puff));
  }
  let a = i.col.a * mask * soft;
  // Skip pixels that would not change an 8-bit colour: thin mist quads are mostly such pixels, and blending is the cost
  if (a < 1.0 / 255.0) { discard; }
  return vec4<f32>(i.col.rgb, a);
}

// Unit sphere (or cylinder) in quad axes: where an eye ray entering at n leaves after k internal reflections, and in which
// direction. eta = 1 / refractive index. Returns the exit direction (zero if the ray is trapped)
fn drop_exit(n: vec3<f32>, d: vec3<f32>, eta: f32, k: i32) -> vec3<f32> {
  var t = refract(d, n, eta);
  if (dot(t, t) < 0.5) { return vec3<f32>(0.0); }
  var p = n;
  for (var j = 0; j <= k; j++) {
    p = p - t * 2.0 * dot(p, t); // next point on the unit sphere along t
    if (j < k) { t = reflect(t, -p); }
  }
  let o = refract(t, -p, 1.0 / eta);
  return o;
}

// Sunlight that comes out of the drop toward the eye: off the front surface, straight through (bright when the sun is behind
// the drop), and after one internal reflection with a refractive index per colour (the rainbow about 42° from the antisolar
// point). Traced backwards from the eye in the drop's own frame
fn sun_paths(nl: vec3<f32>, i: POut, n: vec3<f32>, V: vec3<f32>, R: vec3<f32>) -> vec3<f32> {
  let sun = fr.sun_dir.xyz;
  let sl = normalize(vec3<f32>(dot(sun, i.right), dot(sun, i.up), dot(sun, i.to_cam))); // sun in quad axes
  let d = vec3<f32>(0.0, 0.0, -1.0); // eye ray in quad axes
  var c = vec3<f32>(pow(max(dot(R, sun), 0.0), 300.0) * 3.0);
  // Straight through leaves within about 40° of the eye ray's direction, so it needs the sun behind the drop;
  // the rainbow ray turns back by about 138°, so it needs the sun behind the eye. Skip the path that cannot reach the eye
  if (sl.z < 0.0) {
    c += pow(max(dot(drop_exit(nl, d, 1.0 / 1.333, 0), sl), 0.0), 60.0) * 1.5;
  } else if (sl.z > 0.5) {
    let eta = vec3<f32>(1.0 / 1.331, 1.0 / 1.335, 1.0 / 1.343);
    c += vec3<f32>(pow(max(dot(drop_exit(nl, d, eta.x, 1), sl), 0.0), 400.0),
                   pow(max(dot(drop_exit(nl, d, eta.y, 1), sl), 0.0), 400.0),
                   pow(max(dot(drop_exit(nl, d, eta.z, 1), sl), 0.0), 400.0)) * 0.8;
  }
  return c;
}

// Clear water: the drop (a sphere, or a cylinder across a streak) bends the scene behind it like a small lens, reflects the
// sky at grazing angles and catches the sun. Needs the scene copy; without it the plain colour is drawn
fn refracted(i: POut, r2: f32, soft: f32) -> vec4<f32> {
  let dim = textureDimensions(p_scene);
  if (dim.x <= 1u) { return vec4<f32>(i.col.rgb, i.col.a * (1.0 - r2) * (1.0 - r2) * soft); }
  var nl = vec3<f32>(i.uv, sqrt(max(1.0 - r2, 0.0)));
  if (i.lens.y > 0.5) { nl = vec3<f32>(i.uv.x, 0.0, sqrt(max(1.0 - i.uv.x * i.uv.x, 0.0))); }
  // A drop is an inverting lens: the background seen through its edge comes from the other side
  let off = -nl.xy * i.lens.x * pu.look2.y * vec2<f32>(1.0, -1.0);
  let uv_bg = clamp((i.clip.xy + off) * fr.water2.zw, vec2<f32>(0.0), vec2<f32>(1.0));
  let px = clamp(vec2<i32>(uv_bg * vec2<f32>(dim)), vec2<i32>(0), vec2<i32>(dim) - 1);
  let bg = textureLoad(p_scene, px, 0).rgb;
  let n = normalize(i.right * nl.x + i.up * nl.y + i.to_cam * nl.z);
  let V = normalize(i.to_cam);
  let fres = 0.02 + 0.98 * pow(1.0 - max(dot(n, V), 0.0), 5.0);
  let R = reflect(-V, n);
  let c = mix(bg * i.col.rgb, sky_color(R), fres) + sun_paths(nl, i, n, V, R) * fr.sun_col.rgb * i.sun;
  // Coverage: a clear drop hides the background only through what it bends, so the edge stays crisp and the inside opaque
  let edge = select(1.0 - r2, 1.0 - i.uv.x * i.uv.x, i.lens.y > 0.5);
  if (edge <= 0.0) { discard; }
  return vec4<f32>(c, i.col.a * smoothstep(0.0, 0.15, edge) * soft);
}
