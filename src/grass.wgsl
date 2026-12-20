// Grass near layer (vertex bending, lighting model). Appended after shader.wgsl and compiled as one module
// (shares frame values, shadow and fog functions). Instances and hashes are computed in Y-up axes (x, z = −ENU y) (the same cell always gets the same clump).
// Not yet implemented: downwash bending, far ring / patch layers, seasons (monthly color, height, snow, flowers).
struct GrassU {
  cfg: vec4<f32>,     // cell spacing, cells per side, blend stride, tile clump count
  wind: vec4<f32>,    // wind (Y-up axes x, z), time s, ground height (flat)
  mask: vec4<f32>,    // mask origin (Y-up axes x, z), size [m]
  mflag: vec4<f32>,   // mask on, strip half width (−1 if none), heightmap on, 0
  strip: vec4<f32>,   // one point on the strip (Y-up axes x, z), direction
  hm: vec4<f32>,      // heightmap origin (ENU x, y), size [m]
  hmn: vec4<f32>,     // heightmap column and row counts, 0, 0
  bare: vec4<f32>,    // bare ground map origin (ENU x, y), size [m], on
  mesh: vec4<f32>,    // x = 1 for real grass mesh clumps (GrassField::mesh), y, z = scale range, 0
  tiles: array<vec4<f32>, 128>, // tile origins (Y-up axes x, z)
};
@group(1) @binding(10) var<uniform> gu: GrassU;
@group(1) @binding(11) var g_mask: texture_2d<f32>;
@group(1) @binding(12) var g_hm: texture_2d<f32>;
@group(1) @binding(13) var g_gm: texture_2d<f32>;
@group(1) @binding(14) var g_bare: texture_2d<f32>;
@group(1) @binding(15) var<uniform> g_order: array<vec4<u32>, 1024>; // mesh clumps: cell of the i-th clump in a tile

// Bare ground map bake (square around the camera): the extension's ext_bare (man-made floor) = 1. Default ground (grass field) = 0
struct BakeU { o: vec4<f32> } // origin (ENU x, y), size [m], pixel count
@group(1) @binding(0) var<uniform> bk: BakeU;
struct BOut { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex
fn vs_bare(@builtin(vertex_index) i: u32) -> BOut {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  var o: BOut; o.clip = vec4<f32>(p, 0.0, 1.0); o.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5); return o;
}
@fragment
fn fs_bare(i: BOut) -> @location(0) vec4<f32> {
  let e = bk.o.xy + vec2<f32>(i.uv.x, 1.0 - i.uv.y) * bk.o.z;
  let b = ext_bare(e, bk.o.z / bk.o.w);
  return vec4<f32>(b, 0.0, 0.0, 1.0);
}

struct GIn {
  @location(0) pos: vec3<f32>,
  @location(1) nrm: vec3<f32>,
  @location(2) tb: vec4<f32>,   // t, blade index fraction, phase, flutter value
  @location(3) col: vec4<f32>,
};
struct GOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) wpos: vec3<f32>,
  @location(1) nrm: vec3<f32>,
  @location(2) axis: vec3<f32>,
  @location(3) col: vec4<f32>,
  @location(4) k: vec4<f32>,    // t, brightness hash, bend, far fraction
  @location(5) gnd: f32,        // blend with ground grass color
};

fn ghash(p: vec2<f32>) -> f32 {
  var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
// Bilinear heightmap (R32Float is a non-filterable texture, so the four cells are read directly)
fn hm_at(t: texture_2d<f32>, uv: vec2<f32>) -> f32 {
  let n = vec2<f32>(textureDimensions(t));
  let q = uv * n - 0.5;
  let i = floor(q); let f = q - i;
  let m = vec2<i32>(n) - 1;
  let a = vec2<i32>(clamp(i, vec2<f32>(0.0), n - 1.0)); let b = vec2<i32>(clamp(i + 1.0, vec2<f32>(0.0), n - 1.0));
  let v00 = textureLoad(t, min(a, m), 0).r; let v10 = textureLoad(t, vec2<i32>(b.x, a.y), 0).r;
  let v01 = textureLoad(t, vec2<i32>(a.x, b.y), 0).r; let v11 = textureLoad(t, b, 0).r;
  return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}

@vertex
fn vs_grass(v: GIn, @builtin(instance_index) ii: u32) -> GOut {
  let sp = gu.cfg.x; let side = u32(gu.cfg.y); let stride = u32(gu.cfg.z); let full = u32(gu.cfg.w);
  let tile = ii / full; let id = ii % full;
  let org = gu.tiles[tile].xy;
  let mesh = gu.mesh.x > 0.5;
  let k = select((id * stride) % (side * side), g_order[id / 4u][id % 4u], mesh);
  let cell = floor(org / sp + 0.5) + vec2<f32>(f32(k % side), f32(k / side));
  let root = (cell + vec2<f32>(ghash(cell), ghash(cell + 17.3))) * sp;
  var ground = gu.wind.w; var gmask = 1.0;
  if (gu.mflag.z > 0.5) {
    let hu = ((vec2<f32>(root.x, -root.y) - gu.hm.xy) / gu.hm.zw * (gu.hmn.xy - 1.0) + 0.5) / gu.hmn.xy;
    ground = hm_at(g_hm, hu); gmask = hm_at(g_gm, hu);
  }
  let cam = vec3<f32>(fr.cam.x, fr.cam.z, -fr.cam.y); // Y-up axes
  let rootE = vec3<f32>(root.x, -root.y, ground);
  let dist = length(vec3<f32>(root.x, ground, root.y) - cam);
  let c0 = fr.view_proj * vec4<f32>(rootE + vec3<f32>(0.0, 0.0, 0.08), 1.0);
  let lim = c0.w * 1.08 + 0.3;
  let early = dist > 30.0 || c0.w < -0.3 || abs(c0.x) > lim || abs(c0.y) > lim || v.tb.y > clamp(select(4.0, 8.0, mesh) / max(dist, 0.01), 0.3, 1.0);
  var o: GOut;
  var p = vec3<f32>(root.x, ground - 1.0, root.y);
  var nrm = vec3<f32>(0.0, 1.0, 0.0);
  o.axis = vec3<f32>(0.0, 0.0, 1.0); o.col = v.col; o.k = vec4<f32>(0.0, 0.0, 0.0, 1.0); o.gnd = 0.0;
  if (!early) {
    var keep = 1.0 - smoothstep(20.0, 30.0, dist);
    var h = select(mix(0.07, 0.13, ghash(cell + 5.1)), mix(gu.mesh.y, gu.mesh.z, ghash(cell + 5.1)), mesh);
    keep *= smoothstep(1.005, 1.995, h * fr.shadow_px.w / max(dist, 0.01));
    keep *= smoothstep(0.35, 0.65, gmask);
    let fr2 = clamp(pow(3.0 / max(dist, 3.0), 2.0), 0.05, 1.0); let rk = (f32(id) + 0.5) / f32(full);
    keep *= clamp((fr2 - rk) / (0.25 * fr2), 0.0, 1.0);
    let thr = ghash(cell + 41.7) * 0.75; let grow = clamp((keep - thr) / 0.25, 0.0, 1.0);
    var gone = grow <= 0.0;
    if (!gone && gu.mflag.x > 0.5) {
      let mu = (root - gu.mask.xy) / gu.mask.zw;
      if (all(mu >= vec2<f32>(0.0)) && all(mu < vec2<f32>(1.0))) {
        let ts = vec2<f32>(textureDimensions(g_mask));
        if (textureLoad(g_mask, vec2<i32>(mu * ts), 0).r > 0.5) { gone = true; }
      }
    }
    if (!gone && gu.bare.w > 0.5) {
      let bu = (vec2<f32>(root.x, -root.y) - gu.bare.xy) / gu.bare.z;
      if (all(bu >= vec2<f32>(0.0)) && all(bu < vec2<f32>(1.0))) {
        let bs = vec2<f32>(textureDimensions(g_bare));
        // man-made floor: only sparse grass growing in cracks (0.01 % of clumps)
        if (textureLoad(g_bare, vec2<i32>(vec2<f32>(bu.x, 1.0 - bu.y) * bs), 0).r > 0.5 && ghash(cell + 73.1) > 0.0001) { gone = true; }
      }
    }
    if (!gone && gu.mflag.y > 0.0) { let se = root - gu.strip.xy; if (abs(-se.x * gu.strip.w + se.y * gu.strip.z) < gu.mflag.y) { gone = true; } }
    h *= grow;
    if (h < 0.01) { gone = true; }
    if (!gone) {
      let yaw = ghash(cell + 9.9) * 6.2832;
      let rot = mat2x2<f32>(vec2<f32>(cos(yaw), sin(yaw)), vec2<f32>(-sin(yaw), cos(yaw)));
      let local = rot * v.pos.xz * grow * select(1.0, h, mesh);
      let t = v.tb.x; let ph = v.tb.z * 6.2832;
      let gw = gu.wind.xy; let s = length(gw); let tm = gu.wind.z;
      var wd = vec2<f32>(1.0, 0.0); if (s > 1e-3) { wd = gw / s; }
      let lean = min(0.85, 0.06 * s + 0.01 * s * s);
      let wave = sin(dot(root, wd) * 1.05 - tm * (0.8 * s + 0.6) + ph * 0.3);
      var bend = wd * lean * (0.75 + 0.25 * wave);
      bend += vec2<f32>(sin(tm * 1.3 + ph), cos(tm * 1.1 + ph * 1.7)) * 0.02;
      let bl = min(length(bend), 0.95);
      if (length(bend) > 1e-4) { bend = bend / length(bend) * bl; }
      let hy = v.pos.y;
      let off = bend * h * hy * t;
      let y = h * hy * sqrt(max(0.0, 1.0 - bl * bl * t * t));
      p = vec3<f32>(root.x + local.x + off.x, ground + y, root.y + local.y + off.y);
      let n0 = rot * v.nrm.xz;
      var upw = clamp(0.5 + 0.5 * bl * (0.5 + t), 0.0, 1.0);
      let far = smoothstep(12.0, 30.0, dist);
      o.gnd = smoothstep(10.0, 30.0, dist) * 0.85;
      upw = mix(upw, 1.0, far);
      nrm = normalize(mix(vec3<f32>(n0.x, 0.0, n0.y), vec3<f32>(0.0, 1.0, 0.0), upw));
      let ax = normalize(vec3<f32>(bend.x * h, max(h * sqrt(max(0.0, 1.0 - bl * bl)), 1e-4), bend.y * h));
      o.axis = vec3<f32>(ax.x, -ax.z, ax.y);
      o.k = vec4<f32>(t, ghash(cell + 3.3), bl, far);
    }
  }
  let pe = vec3<f32>(p.x, -p.z, p.y);
  o.wpos = pe; o.nrm = vec3<f32>(nrm.x, -nrm.z, nrm.y);
  o.clip = fr.view_proj * vec4<f32>(pe, 1.0);
  return o;
}

fn lin(c: vec3<f32>) -> vec3<f32> { return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045)); }

@fragment
fn fs_grass(i: GOut, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
  var n = normalize(i.nrm);
  if (!ff) { n = -n; }
  n = normalize(n + 2.0 * max(0.0, -n.z) * vec3<f32>(0.0, 0.0, 1.0)); // blades lying flat show their top face from either side
  let t = i.k.x;
  var c = mix(mix(lin(vec3<f32>(0.435, 0.561, 0.333)), lin(vec3<f32>(0.62, 0.74, 0.42)), t * t) * (0.88 + 0.24 * i.k.y), lin(vec3<f32>(0.415, 0.535, 0.315)), i.gnd);
  c = mix(c * i.col.rgb, lin(vec3<f32>(0.66, 0.62, 0.42)) * (0.7 + 0.3 * t), i.col.a * (1.0 - i.gnd));
  // Real grass mesh: its own (baked texture) colour, varied per clump, blending into the ground grass colour far away
  if (gu.mesh.x > 0.5) { c = mix(i.col.rgb * (0.88 + 0.24 * i.k.y), lin(vec3<f32>(0.415, 0.535, 0.315)), i.gnd); }
  let L = fr.sun_dir.xyz; let C = fr.sun_col.rgb;
  let ndl = dot(n, L); let nl = max(ndl, 0.0);
  let sh = select(1.0, shadow_at(i.wpos, n), nl > 0.0);
  var out = sunlit(c, n, i.wpos);
  out += 0.25 * max(-ndl, 0.0) * c * 0.31830988618 * C; // thin-blade transmission
  // anisotropic GGX specular along the blade length (roughness 0.45, F0 0.04)
  let lspec = mix(0.08, 1.0, i.k.z * i.k.z) * t * (1.0 - i.k.w);
  if (lspec > 0.002 && nl > 0.0) {
    let V = normalize(fr.cam.xyz - i.wpos); let hv = normalize(V + L);
    let ax = normalize(i.axis);
    let nh = max(dot(n, hv), 0.0); let nv = max(dot(n, V), 1e-3);
    let a = 0.2025; let at = a * 1.45; let ab = a * 0.55;
    let bx = normalize(cross(n, ax)); let tx = cross(bx, n);
    let th = dot(hv, tx); let bh = dot(hv, bx);
    let dd = th * th / (at * at) + bh * bh / (ab * ab) + nh * nh;
    let d = 1.0 / (3.14159265 * at * ab * dd * dd); let vis = 0.25 / max(max(nl, nv), 1e-3);
    let f = 0.04 + 0.96 * pow(1.0 - max(dot(V, hv), 0.0), 5.0);
    out += lspec * f * d * vis * nl * C * sh;
  }
  return vec4<f32>(fog_mix(out, i.wpos), 1.0);
}
