// Volumetric cloud layer: ray march (density, light) and composite. Coordinates ENU.
// 1. Ray march (reduced resolution): per screen cell, step through the cloud layer interval and accumulate light (sun-side optical depth, three octaves of multiple scattering) and transmittance.
//    Output: color (S light, T transmittance), distance (mean distance, front distance, ground distance). Step jitter changes every frame and the previous frame is reprojected and blended (temporal accumulation, so noise
//    does not flicker when the camera shakes). No frame splitting or heightmap occlusion (occlusion is done by the composite depth test)
// 2. Composite (inside the scene pass, after opaque and before transparent): S + scene x T over the scene, depth = cloud front distance -> objects nearer than the cloud occlude it
struct C {
  inv_vp: mat4x4<f32>,
  view_proj: mat4x4<f32>,
  prev_vp: mat4x4<f32>,  // previous frame view-projection (reprojection)
  cam: vec4<f32>,
  sun_dir: vec4<f32>,
  sun_col: vec4<f32>,   // sun color x intensity x quality light scale (0.55)
  amb_top: vec4<f32>,
  amb_bot: vec4<f32>,
  layer: vec4<f32>,     // base, top, coverage threshold, extinction [1/m]
  wind: vec4<f32>,      // flow [m] (Y-up axes x, z)
  cfg: vec4<f32>,       // step count, sun-side step count, max distance, ground height
  cfg2: vec4<f32>,      // x = fog extinction (exponential fog σ), y = temporal accumulation fraction, z = frame number, w = previous frame present 0/1
  size: vec4<f32>,      // cloud texture size (W, H), z = 2x2 checkerboard march on (Quality::cloud_checker)
};
@group(0) @binding(0) var<uniform> c: C;
@group(0) @binding(1) var t_w: texture_2d<f32>;
@group(0) @binding(2) var t_s: texture_3d<f32>;
@group(0) @binding(3) var s_r: sampler;
@group(0) @binding(4) var t_col: texture_2d<f32>;
@group(0) @binding(5) var t_dep: texture_2d<f32>;
@group(0) @binding(6) var h_col: texture_2d<f32>;
@group(0) @binding(7) var h_dep: texture_2d<f32>;
@group(0) @binding(8) var s_l: sampler;

struct VO { @builtin(position) pos: vec4<f32>, @location(0) ndc: vec2<f32> };
@vertex
fn vs(@builtin(vertex_index) k: u32) -> VO {
  let p = vec2<f32>(f32((k << 1u) & 2u) * 2.0 - 1.0, f32(k & 2u) * 2.0 - 1.0);
  var o: VO; o.pos = vec4<f32>(p, 0.0, 1.0); o.ndc = p; return o;
}

// inv_vp = inverse of view-projection without camera position (camera = origin): a point on the near plane is the direction
fn view_dir(ndc: vec2<f32>) -> vec3<f32> {
  let a = c.inv_vp * vec4<f32>(ndc, 1.0, 1.0);
  return normalize(a.xyz / a.w);
}

// Density: coverage noise (one 16 km tile) -> coverage threshold -> height profile, eroded by large-shape 3D noise (1800 m) and edges refined by fine detail (380 m)
fn density(p: vec3<f32>, detail: bool) -> f32 {
  let hf = (p.z - c.layer.x) / (c.layer.y - c.layer.x);
  if (hf <= 0.0 || hf >= 1.0) { return 0.0; }
  let q2 = vec2<f32>(p.x + c.wind.x, -p.y + c.wind.y);
  let w = textureSampleLevel(t_w, s_r, q2 / 16000.0, 0.0).r;
  let thr = c.layer.z;
  if (w < thr - 0.04) { return 0.0; }
  let wv = clamp((w - thr + 0.04) / (1.0 - thr + 0.04), 0.0, 1.0);
  let top = mix(0.35, 1.0, sqrt(wv));
  let prof = smoothstep(0.0, 0.05, hf) * (1.0 - smoothstep(top * 0.45, top, hf));
  let d0 = clamp(wv * 3.0, 0.0, 1.0) * prof;
  if (d0 <= 0.0) { return 0.0; }
  let q = vec3<f32>(q2, p.z);
  let n = textureSampleLevel(t_s, s_r, q / 1800.0, 0.0).r;
  var d = clamp((d0 - (1.0 - n) * 0.75) / max(1.0 - (1.0 - n) * 0.75, 1e-3), 0.0, 1.0);
  if (detail && d > 0.0 && d < 0.6) {
    let e = textureSampleLevel(t_s, s_r, q / 380.0 + vec3<f32>(0.37, 0.11, 0.73), 0.0).r;
    let er = mix(1.0 - e, e, clamp(hf * 4.0, 0.0, 1.0)) * 0.35;
    d = clamp((d - er) / (1.0 - er), 0.0, 1.0);
  }
  return d;
}
fn hg(mu: f32, g: f32) -> f32 { let g2 = g * g; return (1.0 - g2) / pow(1.0 + g2 - 2.0 * g * mu, 1.5); }
fn light_od(p: vec3<f32>, ls: i32) -> f32 {
  var od = 0.0; var st = 22.0; var t = 0.0;
  for (var k = 0; k < 8; k++) {
    if (k >= ls) { break; }
    t += st * 0.5; od += density(p + c.sun_dir.xyz * t, k < 1) * st; t += st * 0.5; st *= 1.9;
  }
  return od * c.layer.w;
}
fn hash12(p: vec2<f32>) -> f32 {
  var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

// Find world point p in the previous frame image: reject if off screen or if the ground distance then differs greatly from now (previously occluded)
// hf = cloud front distance there (0 = none)
fn reproject(p: vec3<f32>, sceneT: f32, hc: ptr<function, vec4<f32>>, hf: ptr<function, f32>) -> bool {
  let q = c.prev_vp * vec4<f32>(p, 1.0);
  if (q.w < 1.0) { return false; }
  let pu = vec2<f32>(q.x / q.w * 0.5 + 0.5, 0.5 - q.y / q.w * 0.5);
  if (any(pu < vec2<f32>(0.0)) || any(pu > vec2<f32>(1.0))) { return false; }
  let n = vec2<i32>(c.size.xy);
  let hd = textureLoad(h_dep, clamp(vec2<i32>(pu * c.size.xy), vec2<i32>(0), n - 1), 0);
  let a = min(hd.z, 1e8); let b = min(sceneT, 1e8);
  if (abs(a - b) > 0.05 * max(b, 1.0) + 2.0) { return false; }
  *hc = textureSampleLevel(h_col, s_l, pu, 0.0);
  *hf = hd.y;
  return true;
}

struct MO { @location(0) col: vec4<f32>, @location(1) dep: vec4<f32> };
@fragment
fn fs_march(i: VO) -> MO {
  let dir = view_dir(i.ndc);
  let ro = c.cam.xyz;
  let maxd = c.cfg.z; let base = c.layer.x; let top = c.layer.y;
  // Immediate horizon early-out: rays below horizontal from below the cloud base never hit clouds.
  if (ro.z < base && dir.z <= 0.001) {
    var o: MO;
    o.col = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    o.dep = vec4<f32>(0.0, 0.0, 1e9, 0.0);
    return o;
  }
  var t0 = 0.0; var t1 = 0.0;
  if (ro.z > base && ro.z < top) {
    if (dir.z > 1e-5) { t1 = (top - ro.z) / dir.z; } else if (dir.z < -1e-5) { t1 = (base - ro.z) / dir.z; } else { t1 = maxd; }
  } else if (abs(dir.z) > 1e-5) {
    let ta = (base - ro.z) / dir.z; let tb = (top - ro.z) / dir.z;
    t0 = max(min(ta, tb), 0.0); t1 = max(ta, tb);
  }
  t1 = min(t1, maxd);
  var sceneT = 1e9;
  if (dir.z < -1e-5 && ro.z > c.cfg.w) { sceneT = (c.cfg.w - ro.z) / dir.z; }
  t1 = min(t1, sceneT); // do not march below the ground (plane)
  var S = vec3<f32>(0.0); var T = 1.0; var tw = 0.0; var ws = 0.0; var tfront = 0.0;
  // 2x2 temporal checkerboard update when history is valid: only 1 in 4 pixels raymarches per frame,
  // while the other 3 reuse reprojected history (falling back to full raymarch on disocclusion).
  if (t1 > t0 && c.cfg2.y > 0.0 && c.cfg2.w > 0.5 && c.size.z > 0.5) {
    let pix = vec2<u32>(floor(i.pos.xy));
    let slot = (pix.x & 1u) + (pix.y & 1u) * 2u;
    let do_march = slot == (u32(c.cfg2.z) & 3u);
    if (!do_march) {
      let mid_p = ro + dir * (0.5 * (t0 + t1));
      let q0 = c.prev_vp * vec4<f32>(mid_p, 1.0);
      if (q0.w >= 1.0) {
        let pu0 = vec2<f32>(q0.x / q0.w * 0.5 + 0.5, 0.5 - q0.y / q0.w * 0.5);
        if (all(pu0 >= vec2<f32>(0.0)) && all(pu0 <= vec2<f32>(1.0))) {
          let n = vec2<i32>(c.size.xy);
          let hd0 = textureLoad(h_dep, clamp(vec2<i32>(pu0 * c.size.xy), vec2<i32>(0), n - 1), 0);
          let d_est = select(min(maxd, sceneT), hd0.x, hd0.x > 0.0);
          var hc = vec4<f32>(0.0);
          var hf = 0.0;
          if (reproject(ro + dir * d_est, sceneT, &hc, &hf)) {
            var o: MO;
            o.col = hc;
            o.dep = vec4<f32>(hd0.x, hd0.y, sceneT, 0.0);
            return o;
          }
        }
      }
    }
  }
  if (t1 > t0) {
    let LS = i32(c.cfg.y);
    let L = t1 - t0;
    let N = i32(c.cfg.x * (1.0 + 0.5 * clamp(L / 8000.0, 0.0, 1.0)));
    let pw = mix(1.0, 2.0, clamp(L / 6000.0, 0.0, 1.0));
    let temporal = c.cfg2.y > 0.0;
    let jit = hash12(floor(i.pos.xy) + select(0.0, f32(u32(c.cfg2.z) & 63u) * 17.31, temporal));
    let mu = dot(dir, c.sun_dir.xyz);
    var tp = t0;
    for (var k = 0; k < 160; k++) {
      if (k >= N) { break; }
      let tn = t0 + L * pow((f32(k) + 1.0) / f32(N), pw);
      let ds = tn - tp; let t = tp + ds * jit;
      tp = tn;
      let p = ro + dir * t;
      let d = density(p, ds < 150.0);
      if (d > 0.002) {
        let sig = d * c.layer.w; let od = light_od(p, LS);
        var Ls = vec3<f32>(0.0); var a = 1.0; var b = 1.0; var g = 1.0;
        for (var o = 0; o < 3; o++) { let ph = mix(hg(mu, -0.2 * g), hg(mu, 0.8 * g), 0.6); Ls += c.sun_col.rgb * (a * exp(-od * b) * ph); a *= 0.5; b *= 0.4; g *= 0.5; }
        let hf = (p.z - base) / (top - base);
        let src = Ls + mix(c.amb_bot.rgb, c.amb_top.rgb, clamp(hf, 0.0, 1.0));
        let Ts = exp(-sig * ds); let w = T * (1.0 - Ts);
        if (ws == 0.0) { tfront = t; }
        S += src * w; tw += w * t; ws += w; T *= Ts;
        if (T < 0.01) { break; }
      }
      if (tp >= t1) { break; }
    }
  }
  var cd = 0.0;
  if (ws > 0.0) { cd = tw / ws; }
  // same aerial fog as the scene: distant clouds fade and blend into the sky behind (fog color is not added)
  if (ws > 0.0 && c.cfg2.x > 0.0) { let th = exp(-c.cfg2.x * cd); S *= th; T = 1.0 - (1.0 - T) * th; }
  if (c.cfg2.y > 0.0 && c.cfg2.w > 0.5) {
    var hc = vec4<f32>(0.0);
    var hf = 0.0;
    // A ray that met no cloud this time looks for the previous frame at the middle of the layer, not on the ground far behind it
    let miss = select(min(maxd, sceneT), 0.5 * (t0 + t1), t1 > t0);
    if (reproject(ro + dir * select(miss, cd, ws > 0.0), sceneT, &hc, &hf)) {
      S = mix(S, hc.rgb, c.cfg2.y); T = mix(T, hc.a, c.cfg2.y);
      // what is left of the previous frames' cloud keeps its place in depth
      if (ws == 0.0 && T < 0.999) { tfront = hf; }
    }
  }
  var o: MO;
  o.col = vec4<f32>(S, T);
  o.dep = vec4<f32>(cd, tfront, sceneT, 0.0);
  return o;
}

struct CO { @location(0) col: vec4<f32>, @builtin(frag_depth) depth: f32 };
@fragment
fn fs_comp(i: VO) -> CO {
  let uv = vec2<f32>(i.ndc.x * 0.5 + 0.5, 0.5 - i.ndc.y * 0.5);
  let col = textureSampleLevel(t_col, s_r, uv, 0.0);
  if (col.a > 0.999) { discard; }
  let n = vec2<i32>(c.size.xy);
  // Front distance: nearest of the four cells the colour is filtered from. A cell without cloud has none, and taking it alone would put
  // the edge of the cloud behind the ground (seen from above) in some frames only
  let p0 = vec2<i32>(floor(uv * c.size.xy - 0.5));
  var tf = 0.0;
  for (var k = 0; k < 4; k++) {
    let d = textureLoad(t_dep, clamp(p0 + vec2<i32>(k & 1, k >> 1u), vec2<i32>(0), n - 1), 0).y;
    if (d > 0.0 && (tf == 0.0 || d < tf)) { tf = d; }
  }
  var depth = 0.0; // reverse-Z: 0 = farthest (sky)
  if (tf > 0.0) { let q = c.view_proj * vec4<f32>(c.cam.xyz + view_dir(i.ndc) * tf, 1.0); depth = clamp(q.z / q.w, 0.0, 1.0); }
  var o: CO; o.col = col; o.depth = depth; return o;
}
