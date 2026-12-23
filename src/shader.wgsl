// Extension materials (ext.rs) may use screen derivatives inside branches: derivatives are computed the same as outside the branch; only the uniformity check is disabled
diagnostic(off, derivative_uniformity);
// Draw shader. No tone mapping; the sRGB surface does the output conversion.
// Indoor: no sun or sky light; baked illuminance (floor map -> detail map -> spatial grid) x luminaire color x Lambert (1/π) + emission.
// Both: up to 128 dynamic point/spot lights per frame (dyn_lights), culled per 16×9×24 frustum cluster (passes/lights.rs), up to 4 spots with shadow maps (atlas row below the sun cascades).
// Outdoor: sun (shadow map, follows the camera) + hemisphere light, Lambert (1/π) + emission, fog (exponential is 1 − exp(−σ distance), linear is smoothstep).
struct Frame {
  view_proj: mat4x4<f32>,
  floor0: vec4<f32>,
  vol0: vec4<f32>,
  vols: vec4<f32>,
  lamp: vec4<f32>,
  detr: vec4<f32>, // detail map lookup range (X0, Y0, 1/(X1−X0), 1/(Y1−Y0))
  dets: vec4<f32>, // (1/atlas width, 1/atlas height, on, 0)
  sun_dir: vec4<f32>,  // xyz toward the sun (ENU), w = 1 outdoor
  sun_col: vec4<f32>,  // sun color x intensity, w = shadows on
  hemi_sky: vec4<f32>,
  hemi_gnd: vec4<f32>,
  fog: vec4<f32>,      // x mode (0 none, 1 linear, 2 exponential), y near or σ, z far, w = distance of complete fog (Env::haze, 0 = off)
  fog_col: vec4<f32>,  // w = share of the colour taken from the sky behind
  cam: vec4<f32>,      // camera position
  cam_fwd: vec4<f32>,  // w = depth pull scale of layered parts in the mirrored water view (0 elsewhere)
  zenith: vec4<f32>,   // w = 1 / fog scale height [1/m] (0 = uniform)
  horizon: vec4<f32>,  // w = height of the full fog density [m]
  sun_disc: vec4<f32>, // w = sun visible
  cloud: vec4<f32>,    // w = overcast layer
  macro_lo: vec4<f32>,
  macro_hi: vec4<f32>,
  shadow_vp: mat4x4<f32>,
  inv_vp: mat4x4<f32>,
  shadow_px: vec4<f32>, // (1/shadow map size, depth bias, normal bias m at grazing light, screen height pixels / (2 tan(fov/2)))
  water: vec4<f32>,     // (time s, wind direction x, y (ENU), wave slope = waterSlope(wind speed))
  water2: vec4<f32>,    // x = capillary ripple slope variance (capillaryVar), y = river time s
  shadow_vp2: mat4x4<f32>, // mid shadow cascade
  shadow_px2: vec4<f32>,   // (normal bias m, depth bias, cascade count 1..3, water screen-space reflection steps (0 = off))
  shadow_vp3: mat4x4<f32>, // optional 3rd (ultra-far) shadow cascade
  shadow_px3: vec4<f32>,   // (normal bias m, depth bias, 0, 0)
  lights: array<LightU, 128>, // dynamic lights (scene::Light), first nlight.x are used
  nlight: vec4<f32>,          // (count, cluster z_near, cluster 1/ln(z_far/z_near), clustered enabled)
  spot_vp: array<mat4x4<f32>, 4>, // spot shadow cameras
  maps: vec4<f32>, // (1 / size of a spot shadow map, IBL on, 0, 0)
  refl: vec4<f32>,   // reflected ground (albedo, z)
  refl2: vec4<f32>,  // (single origin, mode: 0 sky only, 1 ground, 2 ground seen from the single origin)
  probe: vec4<f32>,  // (probes usable, highest roughness mip, 0, capture face pixels per screen pixel; 0 outside a capture)
  glow: array<vec4<f32>, 4>, // glow channel gains (channel c at [c / 4][c % 4]; channel 0 = 1)
  night: array<vec4<f32>, 12>, // Env::night: (night_w, stars, mag_limit, milky_way), (glow, star_grid), (city_glow, star_density), (mag_min, mag_max, 0, 0), sky_rot rows, (moon_pos, moon_k), (moon_color, radius m), (sun dir for the moon, lit fraction), (moon x axis, in air), (moon z axis, 0)
  hist_vp: mat4x4<f32>, // camera of the frame held in the scene copy while opaque parts are drawn (the previous frame)
  hist: vec4<f32>,      // (glossy reflection steps or 0, 0, 0, 0)
  detail_vp: mat4x4<f32>, // detail shadow map (Renderer::set_shadow_detail), layer after the spot lights
  detail: vec4<f32>,      // (normal bias m, depth bias, on, 0)
  water_plane: vec4<f32>, // plane mirrored by the planar water reflection (unit normal, distance from the origin; 1e9 = none)
  refl_vp: mat4x4<f32>,   // camera of that mirrored picture
  sea: SeaU,              // open sea (Renderer::set_sea)
  under: array<vec4<f32>, 3>, // camera below the water: (light lost per metre of depth, 1 + shafts; 0 = off), (light scattered at the surface, its height), (light lost along the view, height of the waves)
};
// Horizontal positions are measured from the anchor (camera of the main view)
struct SeaU {
  mean: vec4<f32>,   // (mean level at the anchor, slope x, y, wave count / 4)
  curv: vec4<f32>,   // (curvature xx, xy, yy, hole count)
  anchor: vec4<f32>, // (anchor x, y, whitecap share, wave height in standard deviations where whitecaps start)
  sigma: vec4<f32>,  // (1 / standard deviation of the wave height, slope variance of ripples, of capillaries, 0)
  waves: array<array<vec4<f32>, 4>, 8>,      // waves in fours: wave vectors x, y, amplitudes, phases at the anchor
  holes: array<array<vec4<f32>, 2>, 8>,      // (centre, cos, sin of the heading), (half length, half width, foam, foam width)
};
// pos.w = range [m]; dir = unit spot direction, w = cos(outer) (-2 for a point light); col = colour x intensity, w = cos(inner)
struct LightU { pos: vec4<f32>, dir: vec4<f32>, col: vec4<f32>, sh: vec4<f32> }; // sh = (shadow map or -1, texel world size at 1 m, 0, 0)
struct Mat {
  base: vec4<f32>,
  emissive: vec4<f32>, // w = metalness
  flags: vec4<f32>,    // x = 0 no texture, 1 UV texture, 2 image surface (three-direction projection in part coordinates); y = tile length [m]; z = brightness scale; w = alpha cut
  photo: vec4<f32>,    // x = rotate 90°, y = per-object offset, z = unlit, w = ground (macro variation)
  extra: vec4<f32>,    // x = priority pull (distance ratio), y = mode (0 default, 1 tree leaves, 2 tree bark, 3 heightmap terrain, 4 tree impostor, 5 water), z, w = switch to impostor (screen size [part m/pixel], band fraction) / for water z = kind (1 lake, 2 river, 3 sea)
  imp: vec4<f32>,      // impostor (half extent, center height, 0, variant) / for water (shallow water color rgb, turbidity) / for extension modes defined by the extension
  ext: array<vec4<f32>, 22>, // extension material values (mode 6 and up, ext.rs)
  dith: vec4<f32>,     // x, y = screen-door range [lo, hi) of swap_noise kept (cross-fades between groups; [0, 1) = all)
  pbr: vec4<f32>,      // (roughness, normal_scale, ao_strength, pbr_flags: bit0=nrm bit1=mr bit2=ao bit3=emi bit4=vertex_tangent)
  pbr_uv: vec4<f32>,   // (offset_u, offset_v, scale_u, scale_v) for Mode 0 PBR maps
  skin: vec4<u32>,     // x = joint palette offset + 1 (0 = unskinned), y = joint count
  pane: vec4<f32>,     // curtain-wall panes (Material::panes): width, height [m], tilt [rad], bow [rad]; width 0 = off
  wire: vec4<f32>,     // welded wire mesh (Material::wire): pitch along the face, pitch up it, wire width [m], glow channel (Material::glow_ch); pitch 0 = off
};
@group(0) @binding(0) var<uniform> fr: Frame;
@group(0) @binding(1) var t_floor: texture_2d<f32>;
@group(0) @binding(2) var t_vola: texture_3d<f32>;
@group(0) @binding(3) var t_volb: texture_3d<f32>;
@group(0) @binding(4) var s_lin: sampler;
@group(0) @binding(5) var t_det: texture_2d<f32>;
@group(0) @binding(6) var t_meta: texture_2d<f32>;
@group(0) @binding(7) var t_idx: texture_2d<f32>;
@group(0) @binding(10) var t_macro: texture_2d<f32>;
@group(1) @binding(0) var<uniform> mat: Mat;
@group(1) @binding(1) var t_base: texture_2d<f32>;
@group(1) @binding(2) var s_rep: sampler;
@group(1) @binding(3) var t_nrm: texture_2d<f32>;
@group(1) @binding(4) var t_mr: texture_2d<f32>;
@group(1) @binding(5) var t_ao: texture_2d<f32>;
@group(1) @binding(6) var t_emi: texture_2d<f32>;
@group(0) @binding(8) var t_shadow: texture_depth_2d_array; // sun cascades
@group(0) @binding(9) var s_cmp: sampler_comparison;
@group(0) @binding(21) var<storage, read> cluster_counts: array<u32>;
@group(0) @binding(22) var<storage, read> cluster_indices: array<u32>;
@group(0) @binding(23) var<storage, read> joints: array<mat4x4<f32>>;
@group(0) @binding(24) var t_env: texture_cube<f32>;
@group(0) @binding(25) var t_brdf: texture_2d<f32>;
/// Cached shadow maps of fixed lights (one layer per light) and their light cameras (Renderer::set_fixed_lights)
@group(0) @binding(26) var t_fix: texture_depth_2d_array;
@group(0) @binding(27) var<storage, read> fix_vp: array<mat4x4<f32>>;
/// Reflection probes (Renderer::set_probes): capture point (w = fade margin), box min, box max
struct Probe { pos: vec4<f32>, lo: vec4<f32>, hi: vec4<f32> };
@group(0) @binding(28) var t_probe: texture_cube_array<f32>;
@group(0) @binding(29) var<storage, read> probes: array<Probe>;
// Moon surface map (Renderer::set_moon_map): layer 0 colour (sRGB bytes), layer 1 slopes east, north (±0.5 over 0..1)
@group(0) @binding(30) var t_moon: texture_2d_array<f32>;
@group(0) @binding(31) var t_spots: texture_depth_2d_array; // spot light shadow maps, then the detail map
/// Scene copy after opaque + clouds (set_scene_copy(true)): color & reverse-Z depth for water absorption/contact foam and shader extensions.
@group(2) @binding(0) var t_scene: texture_2d<f32>;
@group(2) @binding(1) var t_sdepth: texture_depth_2d;
/// Optional half-res planar water reflection (set_water_reflection(Some(z))); 1x1 dummy when off.
@group(2) @binding(2) var t_refl: texture_2d<f32>;

const CLUSTER_X: u32 = 16u;
const CLUSTER_Y: u32 = 9u;
const CLUSTER_Z: u32 = 24u;
const MAX_PER_CLUSTER: u32 = 128u;

struct VIn {
  @location(0) pos: vec3<f32>,
  @location(1) nrm: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(7) col: vec4<f32>,
  @location(3) m0: vec4<f32>,
  @location(4) m1: vec4<f32>,
  @location(5) m2: vec4<f32>,
  @location(6) m3: vec4<f32>,
  @location(8) icol: vec4<f32>,
  @location(9) ext: vec4<f32>,  // vertex value used by extension materials
};
struct VOut {
  @builtin(position) @invariant clip: vec4<f32>, // same depth as the alpha-cut material depth pre-pass (Equal compare)
  @location(0) wpos: vec3<f32>,
  @location(1) nrm: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) lp: vec3<f32>,   // position and normal in part coordinates (Y-up axes: x, up, −y), for image surfaces
  @location(4) ln: vec3<f32>,
  @location(5) vo: vec3<f32>,   // per-object image offset (0-1)
  @location(6) col: vec4<f32>,  // vertex color x instance color
};

// Indoor: no vertex color varying and no outdoor lighting. Indoor scenes can have many triangles (8.8 M in the test scene), so even one varying or shader size alone drops fps by 20 %
struct VOutI {
  @builtin(position) clip: vec4<f32>,
  @location(0) wpos: vec3<f32>,
  @location(1) nrm: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) lp: vec3<f32>,
  @location(4) ln: vec3<f32>,
  // Per-object image offset packed into one flat word (x, y 15 bits each, flip bit 30): keeps the indoor vertex output small (HSR-bound warehouse scenes)
  @location(5) @interpolate(flat) vo: u32,
  @location(6) col: vec4<f32>,  // vertex color x instance color (alpha = instance fade for standard materials), as in VOut
};

// Fixed material kind (pipeline constant): per-material pipelines bake in MODE and GROUND so the shader compiler
// removes branches of other materials (with all materials in one shader, every face pays the register and branch cost). −1 = read the material value (mat) at run time
override MODE: f32 = -1.0;
override GROUND: f32 = -1.0;
// 1 = dithered variant of a pipeline (Renderer::set_group_dither); 0 leaves the branch out so normal pipelines keep hidden surface removal
override DITHER: f32 = 0.0;
// 1 = display-space variant (Material::display): output sRGB-encoded colour to a non-sRGB view, so blending happens on display values
override DISPLAY: f32 = 0.0;
// 0 = pipeline for views from above the water: what the water does to things (`under`) is left out (wet.rs)
override WET: f32 = 1.0;
fn out_space(c: vec4<f32>) -> vec4<f32> {
  if (DISPLAY < 0.5) { return c; }
  let x = max(c.rgb, vec3<f32>(0.0));
  return vec4<f32>(select(1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - 0.055, x * 12.92, x <= vec3<f32>(0.0031308)), c.a);
}
fn mmode() -> f32 { if (MODE >= 0.0) { return MODE; } return mat.extra.y; }
fn mground() -> f32 { if (GROUND >= 0.0) { return GROUND; } return mat.photo.w; }

fn is_sea() -> bool { return mground() > 0.5 && mmode() > 4.5 && mmode() < 5.5; }
fn vary(m3: vec4<f32>) -> vec3<f32> {
  // per-object image offset: hash of the object position (Y-up coordinates) rounded to 1 dm
  let k = floor(vec3<f32>(m3.x, m3.z, -m3.y) * 10.0 + 0.5);
  return fract(sin(vec3<f32>(dot(k, vec3<f32>(12.9898, 78.233, 37.719)), dot(k, vec3<f32>(39.346, 11.135, 83.155)), dot(k, vec3<f32>(73.156, 52.235, 9.151)))) * 43758.5453);
}

// Billboards (standard materials, imp.z bits 1-2): 1 = faces the viewer (quad axes = view right and up), 2 = turns about the part's own Z axis only.
// The quad is authored in the part's XZ plane: x -> right, z -> up (or the Z axis), y -> away from the viewer. Instance scale applies per axis.
// eye.w = 1: eye is the viewer position (axis lock turns toward it); 0: viewer direction comes from vp (shadow passes)
// Leaf cards thinned with distance (lod.rs card_lods): imp.x = part length per pixel from which cards go, imp.y = share left in the end,
// ext = offset from the card centre and the card's place in the order. The size of the rest makes up for the area gone. The sun's shadow
// passes use the same size (distance from the viewer); spot light shadow maps are shared or kept between
// views and draw the cards of the level at their plain size
fn thinned(v: VIn) -> VIn {
  var o = v;
  if (mmode() > 0.5 && mmode() < 1.5 && mat.imp.x > 0.0) { o.pos += v.ext.xyz * (card_size(v) - 1.0); }
  return o;
}
fn card_size(v: VIn) -> f32 {
  let scl = max(length(v.m0.xyz), max(length(v.m1.xyz), length(v.m2.xyz)));
  let keep = clamp(mat.imp.x * fr.shadow_px.w * scl / max(distance(fr.cam.xyz, v.m3.xyz), 1e-3), mat.imp.y, 1.0);
  // Cards up to `full` in the order have their whole size, the next 0.15 are on their way out; area = sum of the squared sizes over all cards
  let full = keep * 1.15 - 0.15;
  let gone = 1.0 - clamp((1.0 - full) / 0.15, 0.0, 1.0);
  let area = full + 0.05 * (1.0 - gone * gone * gone);
  return clamp((full - v.ext.w) / 0.15 + 1.0, 0.0, 1.0) / sqrt(area);
}
struct Placed { w: vec4<f32>, n: vec3<f32> };
fn bb_mode() -> u32 { if (mmode() > 0.5) { return 0u; } return (u32(mat.imp.z) >> 1u) & 3u; }
fn place(v: VIn, vp: mat4x4<f32>, eye: vec4<f32>) -> Placed {
  var pos = v.pos;
  var nrm = v.nrm;
  if (mat.skin.x > 0u) {
    let base = mat.skin.x - 1u;
    let j0 = u32(floor(v.ext.x)); let w0 = (v.ext.x - floor(v.ext.x)) * 2.0;
    let j1 = u32(floor(v.ext.y)); let w1 = (v.ext.y - floor(v.ext.y)) * 2.0;
    let j2 = u32(floor(v.ext.z)); let w2 = (v.ext.z - floor(v.ext.z)) * 2.0;
    let j3 = u32(floor(v.ext.w)); let w3 = (v.ext.w - floor(v.ext.w)) * 2.0;
    let sm = joints[base + j0] * w0 + joints[base + j1] * w1 + joints[base + j2] * w2 + joints[base + j3] * w3;
    pos = (sm * vec4<f32>(pos, 1.0)).xyz;
    nrm = (sm * vec4<f32>(nrm, 0.0)).xyz;
  }
  let m = mat4x4<f32>(v.m0, v.m1, v.m2, v.m3);
  let b = bb_mode();
  if (b == 0u) { return Placed(m * vec4<f32>(pos, 1.0), (m * vec4<f32>(nrm, 0.0)).xyz); }
  let c = v.m3.xyz;
  let s = vec3<f32>(length(v.m0.xyz), length(v.m1.xyz), length(v.m2.xyz));
  let r0 = normalize(vec3<f32>(vp[0].x, vp[1].x, vp[2].x));
  let r1 = normalize(vec3<f32>(vp[0].y, vp[1].y, vp[2].y));
  var right = r0; var up = r1;
  if (b == 2u) {
    up = v.m2.xyz / max(s.z, 1e-6);
    var d = normalize(cross(r0, r1));
    if (eye.w > 0.5) { d = eye.xyz - c; }
    let x = cross(up, d);
    right = select(normalize(r0 - up * dot(r0, up) + vec3<f32>(1e-6, 0.0, 0.0)), normalize(x), dot(x, x) > 1e-10);
  }
  let n = normalize(cross(right, up));
  return Placed(vec4<f32>(c + right * (v.pos.x * s.x) + up * (v.pos.z * s.z) - n * (v.pos.y * s.y), 1.0), n);
}

// Layered parts are pulled forward by a share of their distance. With infinite reverse-Z, depth = near plane / distance, so clip z times
// (1 + share); the mirrored water view has its near plane laid on the water, where depth changes by cam_fwd.w / distance
fn pull(z: f32) -> f32 { return select(z * (1.0 + mat.extra.x), z + mat.extra.x * fr.cam_fwd.w, fr.cam_fwd.w > 0.0); }

@vertex
fn vs_in(v0: VIn) -> VOutI {
  let v = thinned(v0);
  let pl = place(v, fr.view_proj, vec4<f32>(fr.cam.xyz, 1.0));
  let w = pl.w;
  var o: VOutI;
  o.clip = fr.view_proj * w;
  o.clip.z = pull(o.clip.z);
  o.wpos = w.xyz;
  o.nrm = pl.n;
  o.uv = v.uv;
  o.lp = vec3<f32>(v.pos.x, v.pos.z, -v.pos.y);
  o.ln = vec3<f32>(v.nrm.x, v.nrm.z, -v.nrm.y);
  if (mmode() < 0.5 && mat.flags.x < 1.5 && (u32(mat.pbr.w) & 16u) != 0u) {
    let m = mat4x4<f32>(v.m0, v.m1, v.m2, v.m3);
    o.lp = (m * vec4<f32>(v.ext.xyz, 0.0)).xyz;
    o.ln = vec3<f32>(v.ext.w, 0.0, 0.0);
  }
  let vo = vary(v.m3);
  o.vo = u32(vo.x * 32767.0) | (u32(vo.y * 32767.0) << 15u) | (select(0u, 1u, vo.z > 0.5) << 30u);
  o.col = v.col * vec4<f32>(v.icol.rgb, select(1.0, v.icol.a, mmode() < 0.5));
  return o;
}

// Tree mesh fraction (near 1 to 0 impostor): switch distance D = switch screen size x screen scale x tree scale; the switch happens in the band before it (fraction extra.w). Mesh and impostor use the same value
fn tree_mix(v: VIn) -> f32 {
  if (mat.extra.z <= 0.0) { return 1.0; }
  let scl = max(length(v.m0.xyz), max(length(v.m1.xyz), length(v.m2.xyz)));
  let D = mat.extra.z * fr.shadow_px.w * scl;
  return 1.0 - smoothstep(D * (1.0 - mat.extra.w), D, distance(fr.cam.xyz, v.m3.xyz));
}
// Per-pixel threshold (interleaved gradient noise): the mesh draws only pixels with threshold < fraction, the impostor only pixels with threshold >= fraction, so the two share coverage in the overlap band
fn swap_noise(p: vec2<f32>) -> f32 { return fract(52.9829189 * fract(dot(floor(p), vec2<f32>(0.06711056, 0.00583715)))); }
// Per-mode vertex color (tree leaves and bark, summer): instance color x = per-tree color jitter (−1..1), vertex color a = baked shading
fn tree_col(v: VIn) -> vec4<f32> {
  let t = v.icol.x;
  let ao = v.col.a;
  if (mmode() < 1.5) {
    var c = vec3<f32>(0.9 + 0.2 * (t * 0.5 + 0.5));
    c = mix(c, c * vec3<f32>(1.12, 1.05, 0.8), max(t, 0.0) * 0.4);
    return vec4<f32>(c * (0.62 + 0.38 * ao) * 1.15, 1.0);
  }
  return vec4<f32>(vec3<f32>((0.92 + 0.12 * t) * (0.55 + 0.45 * ao)), 1.0);
}

// Impostor: the quad faces the camera. Camera direction into tree body coordinates -> hemi-octahedral cell, blend four neighboring cells.
// Cell layout (variant v is 2 x 2, cell (i, j) is row j from the top). Body-coordinate Y-up axes (x, up, z) = ENU (x, −z, y)
fn imp_vs(v: VIn) -> VOut {
  var o: VOut;
  let sxz = length(v.m0.xyz); let sy = length(v.m2.xyz);
  let R = mat3x3<f32>(v.m0.xyz / sxz, v.m1.xyz / sxz, v.m2.xyz / sy);
  let half = mat.imp.x; let cy = mat.imp.y;
  let ctr = v.m3.xyz + vec3<f32>(0.0, 0.0, cy * sy);
  let b = transpose(R) * normalize(fr.cam.xyz - ctr);
  var l3 = vec3<f32>(b.x, b.z, -b.y);
  l3.y = max(l3.y, 0.02); l3 = normalize(l3);
  let l1 = abs(l3.x) + abs(l3.y) + abs(l3.z);
  let oc = vec2<f32>(l3.x, l3.z) / l1;
  let hv = vec2<f32>(oc.x + oc.y, oc.x - oc.y);
  let gq = clamp((hv * 0.5 + 0.5) * 8.0 - 0.5, vec2<f32>(0.0), vec2<f32>(7.0));
  let fq = floor(gq);
  let fd = R * vec3<f32>(l3.x, -l3.z, l3.y);
  var upv = vec3<f32>(0.0, 0.0, 1.0);
  if (fd.z > 0.999) { upv = R * vec3<f32>(0.0, 1.0, 0.0); }
  let rgt = normalize(cross(upv, fd)); let up2 = cross(fd, rgt);
  let q = (rgt * v.uv.x * sxz + up2 * v.uv.y * sy) * 2.0 * half;
  let wp = ctr + q;
  let m = tree_mix(v);
  o.clip = fr.view_proj * vec4<f32>(wp, 1.0);
  if (m > 0.999) { o.clip = vec4<f32>(0.0, 0.0, 0.0, 1.0); } // near tree: collapse the quad to a point (not drawn)
  o.wpos = wp;
  // quad normal shaped like a round crown (center = toward the camera, sideways and up toward the edges), leaning up as leaves do:
  // without that a far forest seen from the side is a dark band
  o.nrm = normalize(fd + q / half * 0.8 + vec3<f32>(0.0, 0.0, 0.7));
  let off = imp_off();
  let loc = vec2<f32>(v.uv.x + 0.5, 0.5 - v.uv.y);
  o.uv = (off + fq + loc) / 16.0;
  o.col = vec4<f32>(fq, min(fq + vec2<f32>(1.0), vec2<f32>(7.0)));
  o.lp = vec3<f32>(loc, v.icol.x);
  o.ln = vec3<f32>(gq - fq, m);
  o.vo = vec3<f32>(R[0].xy, 2.0 * half * sy / 0.28); // xy = heading of the tree, z = leaf clumps (0.28 m) across the quad
  return o;
}
// First cell of this material's variant (2 x 2 variants of 8 x 8 cells)
fn imp_off() -> vec2<f32> { let vi = i32(mat.imp.w); return vec2<f32>(f32(vi % 2), f32(vi / 2)) * 8.0; }
// Average leaf normal under this pixel, in the world: length 1 where the leaves face one way, shorter where they are mixed
fn imp_normal(i: VOut) -> vec3<f32> {
  let g0 = dpdx(i.uv); let g1 = dpdy(i.uv);
  let s = 1.0 / 16.0; let w = i.ln.xy; let off = imp_off();
  let sz = f32(textureDimensions(t_nrm).x);
  let mg = 0.5 * max(1.0, max(length(g0), length(g1)) * sz) * 16.0 / sz;
  let lc = clamp(i.lp.xy, vec2<f32>(mg), vec2<f32>(1.0 - mg));
  let t = mix(mix(textureSampleGrad(t_nrm, s_rep, (off + i.col.xy + lc) * s, g0, g1), textureSampleGrad(t_nrm, s_rep, (off + i.col.zy + lc) * s, g0, g1), w.x),
              mix(textureSampleGrad(t_nrm, s_rep, (off + i.col.xw + lc) * s, g0, g1), textureSampleGrad(t_nrm, s_rep, (off + i.col.zw + lc) * s, g0, g1), w.x), w.y);
  let m = t.xyz / max(t.a, 0.02) * 2.0 - 1.0;
  return vec3<f32>(i.vo.x * m.x - i.vo.y * m.y, i.vo.y * m.x + i.vo.x * m.y, m.z);
}
fn imp_frag(i: VOut) -> vec4<f32> {
  let g0 = dpdx(i.uv); let g1 = dpdy(i.uv);
  let s = 1.0 / 16.0; let off = imp_off();
  let cell = i.lp.xy * i.vo.z;
  let cpx = max(length(dpdx(cell)), length(dpdy(cell)));
  let w = i.ln.xy;
  // pull inward from cell edges (half a pixel at the mip level) so neighboring cells (other view directions) do not bleed in through mip filtering
  let sz = vec2<f32>(textureDimensions(t_base));
  let mp = max(0.0, log2(max(length(g0), length(g1)) * sz.x));
  let mg = 0.5 * exp2(mp) * 16.0 / sz.x;
  let lc = clamp(i.lp.xy, vec2<f32>(mg), vec2<f32>(1.0 - mg));
  let t = mix(mix(textureSampleGrad(t_base, s_rep, (off + i.col.xy + lc) * s, g0, g1), textureSampleGrad(t_base, s_rep, (off + i.col.zy + lc) * s, g0, g1), w.x),
              mix(textureSampleGrad(t_base, s_rep, (off + i.col.xw + lc) * s, g0, g1), textureSampleGrad(t_base, s_rep, (off + i.col.zw + lc) * s, g0, g1), w.x), w.y);
  let mip = max(0.0, log2(max(length(g0 * sz), length(g1 * sz))));
  var col = t.rgb / max(t.a, 0.02);
  var a = clamp(t.a * (1.0 + mip * 0.5), 0.0, 1.0);
  // One image pixel is wider than a screen pixel close to the switch, which rounds off the crown: break outline and brightness up in
  // clumps of leaves (green only, so thin trunks stay whole), gone where a clump is smaller than a pixel
  let ih = fract(sin(dot(floor(cell), vec2<f32>(12.9898, 78.233))) * 43758.5453);
  let ik = (1.0 - smoothstep(0.5, 1.4, cpx)) * clamp((1.0 - col.r / max(col.g, 1e-3)) * 8.0, 0.0, 1.0);
  a = clamp(a + (ih - 0.5) * 0.9 * ik * step(0.02, a), 0.0, 1.0);
  col *= 1.0 + (fract(ih * 17.0) - 0.5) * 0.5 * ik;
  let tint = i.lp.z;
  let leafy = clamp((col.g - max(col.r, col.b) * 0.95) * 10.0, 0.0, 1.0);
  col = mix(col, col * (0.9 + 0.2 * (tint * 0.5 + 0.5)), leafy);
  col = mix(col, col * vec3<f32>(1.12, 1.05, 0.8), max(tint, 0.0) * 0.4 * leafy);
  return vec4<f32>(col, a);
}

@vertex
fn vs(v0: VIn) -> VOut {
  if (mmode() > 3.5 && mmode() < 4.5) { return imp_vs(v0); }
  let v = thinned(v0);
  let pl = place(v, fr.view_proj, vec4<f32>(fr.cam.xyz, 1.0));
  let w = pl.w;
  var o: VOut;
  o.clip = fr.view_proj * w;
  if (is_sea()) {
    // Lift the vertex by the waves. m3 is the anchor, so the offset from it comes from the part's own small numbers
    let q = (mat3x3<f32>(v.m0.xyz, v.m1.xyz, v.m2.xyz) * v.pos).xy;
    o.wpos = vec3<f32>(w.xy, sea_height(q, v.uv.x));
    o.clip = fr.view_proj * vec4<f32>(o.wpos, 1.0);
    o.nrm = vec3<f32>(0.0, 0.0, 1.0);
    o.col = v.col;
    return o;
  }
  // priority: with infinite reverse-Z, depth = near plane / distance, so multiplying clip.z by (1 + p) equals dividing distance by (1 + p) (screen position unchanged)
  o.clip.z = pull(o.clip.z);
  o.wpos = w.xyz;
  o.nrm = pl.n; // no object scale (objects are assumed to have rotation and translation only)
  o.uv = v.uv;
  // Instance alpha (icol.a) fades standard-material instances: multiplies alpha on blended materials, dithers alpha-cut ones, scales coverage under alpha-to-coverage
  o.col = v.col * vec4<f32>(v.icol.rgb, select(1.0, v.icol.a, mmode() < 0.5));
  if (mmode() > 2.5 && mmode() < 3.5) {
    // heightmap terrain: vertex color = (color outside grass, grass fraction), uv.x = large mountain shadow (blended in at 140-200 m outside the shadow map). Grass pattern tile is 10 m
    let f = 1.0 - 0.5 * v.uv.x * smoothstep(140.0, 200.0, distance(w.xyz, fr.cam.xyz));
    o.col = v.col * f;
    o.uv = w.xy / 10.0;
  } else if (mmode() > 0.5 && mmode() < 2.5) { o.col = tree_col(v); o.vo = vec3<f32>(tree_mix(v), 0.0, 0.0); }
  o.lp = vec3<f32>(v.pos.x, v.pos.z, -v.pos.y);
  o.ln = vec3<f32>(v.nrm.x, v.nrm.z, -v.nrm.y);
  if (mmode() < 0.5 && mat.flags.x < 1.5 && (u32(mat.pbr.w) & 16u) != 0u) {
    let m = mat4x4<f32>(v.m0, v.m1, v.m2, v.m3);
    o.lp = (m * vec4<f32>(v.ext.xyz, 0.0)).xyz;
    o.ln = vec3<f32>(v.ext.w, 0.0, 0.0);
  }
  if (mmode() < 0.5 || mmode() > 2.5) { o.vo = vary(v.m3); }
  ext_vs(v, &o);
  return o;
}

// One detail map: illuminance only when the normal matches the map direction and the cell depth matches; otherwise −1
// Map header: m0 = (u0, v0, 1/cell, layer count), m1 = (nu, nv, reference plane, direction), m2 = (atlas x, atlas y, depth tolerance, 0)
fn det_map(idf: f32, uv: vec2<f32>, dc: f32) -> f32 {
  if (idf < 0.0) { return -1.0; }
  let row = i32(idf);
  let m0 = textureLoad(t_meta, vec2<i32>(0, row), 0);
  let m1 = textureLoad(t_meta, vec2<i32>(1, row), 0);
  let m2 = textureLoad(t_meta, vec2<i32>(2, row), 0);
  let f = (uv - m0.xy) * m0.z;
  if (f.x < 0.0 || f.y < 0.0 || f.x >= m1.x || f.y >= m1.y) { return -1.0; }
  let t = (dc - m1.z) * m1.w;
  let tol2 = m2.z * m2.z;
  let fl = floor(f);
  let fc = clamp(f, vec2<f32>(0.5), m1.xy - vec2<f32>(0.5));
  for (var l = 0; l < 6; l++) {
    if (f32(l) >= m0.w) { break; }
    let y0 = m2.y + f32(l) * m1.y;
    let td = textureLoad(t_det, vec2<i32>(vec2<f32>(m2.x, y0) + fl), 0).g;
    let e = t - td;
    if (td >= 0.0 && e * e < tol2) { return textureSampleLevel(t_det, s_lin, (vec2<f32>(m2.x, y0) + fc) * fr.dets.xy, 0.0).r; }
  }
  return -1.0;
}
fn indoor_det(ep: vec3<f32>, en: vec3<f32>) -> f32 {
  if (fr.dets.z < 0.5) { return -1.0; }
  var c = 0.0; var dc = 0.0; var sel = 0.0; var uv = vec2<f32>(0.0);
  if (en.z > 0.8) { c = 4.0; uv = ep.xy; dc = ep.z; sel = (ep.y - fr.detr.y) * fr.detr.w; }
  else if (abs(en.x) > 0.8) { c = step(en.x, 0.0); uv = ep.yz; dc = ep.x; sel = (ep.x - fr.detr.x) * fr.detr.z; }
  else if (abs(en.y) > 0.8) { c = 2.0 + step(en.y, 0.0); uv = ep.xz; dc = ep.y; sel = (ep.y - fr.detr.y) * fr.detr.w; }
  else { return -1.0; }
  if (sel < 0.0 || sel >= 1.0) { return -1.0; }
  let ids = textureLoad(t_idx, vec2<i32>(i32(floor(sel * 1024.0)), i32(c)), 0);
  var r = det_map(ids.x, uv, dc);
  if (r < 0.0) { r = det_map(ids.y, uv, dc); }
  if (r < 0.0) { r = det_map(ids.z, uv, dc); }
  if (r < 0.0) { r = det_map(ids.w, uv, dc); }
  return r;
}

fn indoor_irr(p: vec3<f32>, n: vec3<f32>) -> f32 {
  let fuv = (p.xy - fr.floor0.xy) * fr.floor0.zw;
  if (p.z < 0.08 && n.z > 0.8 && all(fuv > vec2<f32>(0.0)) && all(fuv < vec2<f32>(1.0))) {
    return textureSampleLevel(t_floor, s_lin, fuv, 0.0).r;
  }
  let dt = indoor_det(p, n);
  if (dt >= 0.0) { return dt; }
  let q = (p + n * 0.5 - fr.vol0.xyz) * fr.vols.xyz;
  let a = textureSampleLevel(t_vola, s_lin, q, 0.0);
  let b = textureSampleLevel(t_volb, s_lin, q, 0.0);
  let n2 = n * n;
  return n2.x * select(a.g, a.r, n.x > 0.0) + n2.y * select(a.a, a.b, n.y > 0.0) + n2.z * select(b.g, b.r, n.z > 0.0);
}

// 3×3 comparison average for cascade c
fn shadow_pcf(uv: vec2<f32>, d: f32, c: i32) -> f32 {
  let t = fr.shadow_px.x;
  var s = 0.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    s += textureSampleCompareLevel(t_shadow, s_cmp, uv + vec2<f32>(f32(x), f32(y)) * t, c, d);
  } }
  return s / 9.0;
}
fn shadow_at(p: vec3<f32>, n: vec3<f32>) -> f32 {
  if (fr.sun_col.w < 0.5) { return 1.0; }
  // The offset along the normal matters only where the light grazes the surface
  let ndl = dot(n, fr.sun_dir.xyz);
  let slope = sqrt(max(1.0 - ndl * ndl, 0.0));
  if (fr.detail.z > 0.5) {
    let q = fr.detail_vp * vec4<f32>(p + n * fr.detail.x * slope, 1.0);
    let e = max(abs(q.x), abs(q.y));
    if (e < 0.98 && q.z >= 0.0 && q.z <= 1.0) {
      let s = tile_pcf(4, vec2<f32>(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5), q.z + fr.detail.y);
      let w = smoothstep(0.85, 0.98, e);
      if (w <= 0.0) { return s; }
      return mix(s, shadow_cascades(p, n, slope), w);
    }
  }
  return shadow_cascades(p, n, slope);
}
// Sun cascades only. slope = sine of the angle between the normal and the sun
fn shadow_cascades(p: vec3<f32>, n: vec3<f32>, slope: f32) -> f32 {
  let nc = max(fr.shadow_px2.z, 1.0);
  let q = fr.shadow_vp * vec4<f32>(p + n * fr.shadow_px.z * slope, 1.0);
  let uv = vec2<f32>(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);
  // with two cascades, leave out one and a half texels at the edge, where the filter would reach past the map (with one, use the map up to its edge)
  let m = select(0.0, 1.5 * fr.shadow_px.x, nc > 1.5);
  let in0 = all(uv > vec2<f32>(m)) && all(uv < vec2<f32>(1.0 - m)) && q.z <= 1.0;
  var s0 = 1.0;
  if (in0) { s0 = shadow_pcf(uv, q.z + fr.shadow_px.y, 0); }
  if (nc < 1.5) { return s0; }
  // blend into the second cascade over the outer 15 % of the near cascade
  let e = max(abs(q.x), abs(q.y));
  let w = select(1.0, smoothstep(0.85, 1.0 - 2.0 * m, e), in0);
  if (w <= 0.0) { return s0; }
  let q2 = fr.shadow_vp2 * vec4<f32>(p + n * fr.shadow_px2.x, 1.0);
  let uv2 = vec2<f32>(q2.x * 0.5 + 0.5, 0.5 - q2.y * 0.5);
  let in1 = all(uv2 > vec2<f32>(m)) && all(uv2 < vec2<f32>(1.0 - m)) && q2.z <= 1.0;
  var s1 = 1.0;
  if (in1) {
    s1 = shadow_pcf(uv2, q2.z + fr.shadow_px2.y, 1);
    if (nc < 2.5) {
      // 2 cascades: fade shadows out at the far cascade edge (avoid a hard cutoff line)
      s1 = mix(s1, 1.0, smoothstep(0.85, 1.0, max(abs(q2.x), abs(q2.y))));
    }
  }
  if (nc >= 2.5) {
    let e2 = max(abs(q2.x), abs(q2.y));
    let w2 = select(1.0, smoothstep(0.85, 1.0 - 2.0 * m, e2), in1);
    if (w2 > 0.0) {
      let q3 = fr.shadow_vp3 * vec4<f32>(p + n * fr.shadow_px3.x, 1.0);
      let uv3 = vec2<f32>(q3.x * 0.5 + 0.5, 0.5 - q3.y * 0.5);
      var s2 = 1.0;
      if (all(uv3 > vec2<f32>(m)) && all(uv3 < vec2<f32>(1.0 - m)) && q3.z <= 1.0) {
        s2 = shadow_pcf(uv3, q3.z + fr.shadow_px3.y, 2);
        s2 = mix(s2, 1.0, smoothstep(0.85, 1.0, max(abs(q3.x), abs(q3.y))));
      }
      s1 = mix(s1, s2, w2);
    }
  }
  return mix(s0, s1, w);
}

fn sky_color(d: vec3<f32>) -> vec3<f32> { return sky_at(d, 1.0); }
// disc_k = strength of the sun disc (fog takes the sky without it)
fn sky_at(d: vec3<f32>, disc_k: f32) -> vec3<f32> {
  let sd = fr.sun_dir.xyz;
  let s = max(dot(d, sd), 0.0);
  var col = mix(fr.horizon.rgb, fr.zenith.rgb, pow(max(d.z, 0.0), 0.55));
  col += fr.sun_disc.rgb * (pow(s, 48.0) * 0.32 + pow(s, 6.0) * 0.07) * fr.sun_disc.w;
  col = mix(col, fr.cloud.rgb * mix(0.85, 1.0, max(d.z, 0.0)), fr.cloud.w * 0.6 * smoothstep(0.0, 0.2, d.z));
  let disc = smoothstep(0.99935, 0.9997, s) * disc_k;
  col = mix(col, fr.sun_disc.rgb, disc * sqrt(fr.sun_disc.w) * (1.0 - 0.6 * fr.cloud.w));
  let nw = fr.night[0].x;
  if (nw > 0.0) {
    // Twilight glow low over the horizon toward the sun's bearing, and city light glow near the horizon all around
    let sh = sd.xy; let dh = d.xy;
    var az = 0.0;
    if (dot(sh, sh) > 1e-8 && dot(dh, dh) > 1e-8) { az = max(dot(normalize(sh), normalize(dh)), 0.0); }
    let up = max(d.z, 0.0);
    col = mix(col, fr.night[1].rgb, nw * 0.85 * az * az * az * exp(-up * 6.0));
  }
  if (dot(fr.night[2].rgb, vec3<f32>(1.0)) > 0.0) {
    let up = max(d.z, 0.0);
    col += fr.night[2].rgb * (0.9 * exp(-up * 10.0) + 0.15 * exp(-up * 2.5));
  }
  return col;
}

fn n_h31(q: vec3<f32>) -> f32 { var p = fract(q * vec3<f32>(0.1031, 0.1030, 0.0973)); p += dot(p, p.yzx + 33.33); return fract((p.x + p.y) * p.z); }
fn n_h33(q: vec3<f32>) -> vec3<f32> { var p = fract(q * vec3<f32>(0.1031, 0.1030, 0.0973)); p += dot(p, p.yxz + 33.33); return fract((p.xxy + p.yxx) * p.zyx); }
fn n_vnoise(q: vec3<f32>) -> f32 {
  let i = floor(q); let f = q - i; let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(n_h31(i), n_h31(i + vec3<f32>(1.0, 0.0, 0.0)), u.x), mix(n_h31(i + vec3<f32>(0.0, 1.0, 0.0)), n_h31(i + vec3<f32>(1.0, 1.0, 0.0)), u.x), u.y),
             mix(mix(n_h31(i + vec3<f32>(0.0, 0.0, 1.0)), n_h31(i + vec3<f32>(1.0, 0.0, 1.0)), u.x), mix(n_h31(i + vec3<f32>(0.0, 1.0, 1.0)), n_h31(i + vec3<f32>(1.0, 1.0, 1.0)), u.x), u.y), u.z);
}
// Generated star field around equatorial direction e: one star in a share of grid cells, magnitude m = mag_max + 2 log10(u) so
// bright stars are rare (N(<m) ∝ 10^(0.5 m)); fades out near the limiting magnitude; brightness ∝ (10^(−0.4 (m − limit)))^0.35;
// a Gaussian 0.7–1.6 pixel angles wide; px = pixel angle [rad]. Pixels wider than 0.0008 rad divide the light by their area so a
// star's total light does not depend on resolution
fn n_star(e: vec3<f32>, px: f32, lim: f32) -> vec3<f32> {
  let c = floor(e * fr.night[1].w);
  if (n_h31(c) > fr.night[2].w) { return vec3<f32>(0.0); }
  let r = n_h33(c + 7.1);
  let sd = normalize(c + 0.25 + 0.5 * r);
  let m = max(fr.night[3].x, fr.night[3].y + 2.0 * log(max(fract(r.x * 13.7 + r.y), 1e-4)) / log(10.0));
  let vis = smoothstep(lim + 0.4, lim - 0.6, m);
  if (vis <= 0.0) { return vec3<f32>(0.0); }
  let flux = exp(-0.4 * (m - lim) * log(10.0));
  let ang = length(e - sd);
  let rad = px * clamp(0.7 + 0.18 * log(flux), 0.7, 1.6);
  let tint = mix(vec3<f32>(0.74, 0.82, 1.0), vec3<f32>(1.0, 0.86, 0.66), r.z * r.z);
  let px0 = 0.0008;
  return tint * vis * min(1.2, 0.1 * pow(flux, 0.35)) * min(1.0, (px0 * px0) / (px * px)) * exp(-(ang * ang) / (rad * rad));
}
// Stars and the Milky Way seen along d (world, unit) on the sky background; px = pixel angle [rad] from the caller (fwidth)
fn night_stars(d: vec3<f32>, px: f32) -> vec3<f32> {
  let k = fr.night[0].y;
  if (k <= 0.001 || d.z <= -0.02) { return vec3<f32>(0.0); }
  let e = vec3<f32>(dot(fr.night[4].xyz, d), dot(fr.night[5].xyz, d), dot(fr.night[6].xyz, d));
  let ext = smoothstep(-0.02, 0.25, d.z) * (1.0 - 0.6 * fr.cloud.w * smoothstep(0.0, 0.2, d.z)); // dimmed near the horizon and by the veil
  var col = n_star(e, px, fr.night[0].z) * k * ext;
  let milky = fr.night[0].w;
  if (milky > 0.0) {
    // Band around the galactic equator (north galactic pole at RA 192.9°, Dec 27.1°), broken by noise
    let gb = dot(e, vec3<f32>(-0.8677, -0.1981, 0.4560));
    let n = n_vnoise(e * 9.0) * 0.5 + n_vnoise(e * 23.0 + 3.7) * 0.3 + n_vnoise(e * 61.0 + 7.1) * 0.2;
    col += vec3<f32>(0.78, 0.84, 1.0) * milky * k * ext * exp(-gb * gb / 0.03) * smoothstep(0.25, 0.85, n);
  }
  return col;
}

// Moon over the background c along d: an exact sphere (centre fr.night[7], radius fr.night[8].w) seen from the camera. Lit
// by the sun direction fr.night[9] on its true normals, so the phase and a close view both come out right; darker maria from
// noise fixed to the moon's axes; faint earthshine on the dark side. Seen through the air (fr.night[10].w) it is hidden below
// the horizon and has a soft glow scaled by the lit fraction. Pixels wider than the disc share its light (min(1, 0.09 / aa²)).
// Worked in units of the distance D so f32 holds at 384 000 km: sin of the angular radius ms = R / D
fn night_moon(c: vec3<f32>, d: vec3<f32>, px: f32) -> vec3<f32> {
  let rel = fr.night[7].xyz - fr.cam.xyz;
  let dist = length(rel);
  let md = rel / dist;
  let ms = min(fr.night[8].w / dist, 0.9999);
  let mc = dot(d, md);
  let cos_a = sqrt(1.0 - ms * ms);
  let air = fr.night[10].w > 0.5;
  // outside the disc and its glow (smoothly fades to zero by ~10°)
  let glow_cut = 0.985;
  if (mc < min(cos_a - 2.0 * px, select(cos_a - 2.0 * px, glow_cut, air))) { return c; }
  var k = fr.night[7].w;
  if (air) { k *= smoothstep(-0.01, 0.0, d.z); }
  let sd = fr.night[9].xyz;
  var col = c;
  let o = d - md * mc;
  let rr = length(o) / ms;
  let aa = max(px / ms, 0.02);
  if (rr < 1.0 + aa && mc > 0.0) {
    // ray–sphere hit in units of D: camera at −md, hit at −md + t d with t = mc − √(ms² − |o|²); normal = hit / ms
    let t = mc - sqrt(max(ms * ms - dot(o, o), 0.0));
    let nn = (d * t - md) / ms;
    let lit = smoothstep(-0.04, 0.06, dot(nn, sd));
    let ax = fr.night[10].xyz; let az = fr.night[11].xyz; let ay = cross(az, ax);
    let q = vec3<f32>(dot(nn, ax), dot(nn, ay), dot(nn, az));
    var mcol: vec3<f32>;
    if (fr.night[11].w > 0.0) {
      // Map: longitude from the near-side centre (x) toward east (y), latitude from z. Mip level from the pixel's size on the
      // surface (a texel spans 2π ms / width radians seen face-on, less toward the limb); sampled by level so the longitude seam has
      // no derivative jump
      let uv = vec2<f32>(0.5 + atan2(q.y, q.x) / 6.2831853, 0.5 - asin(clamp(q.z, -1.0, 1.0)) / 3.1415927);
      let tw = f32(textureDimensions(t_moon).x);
      let lod = max(log2(px * tw / (6.2831853 * ms * max(dot(nn, -d), 0.1))), 0.0); // foreshortened toward the limb
      let s = textureSampleLevel(t_moon, s_lin, uv, 0, lod).rgb;
      let alb = select(pow((s + 0.055) / 1.055, vec3<f32>(2.4)), s / 12.92, s <= vec3<f32>(0.04045)) * fr.night[11].w;
      // Relief: tilt the normal by the stored slopes along the local east and north. Lommel–Seeliger reflectance
      // 2 μ0 / (μ0 + μ) (μ0 = n·sun, μ = n·view), the law of the dusty lunar surface: the full moon stays evenly bright to its
      // limb and the craters show toward the terminator
      let sl = (textureSampleLevel(t_moon, s_lin, uv, 1, lod).rg * 2.0 - 1.0) / 2.0;
      let e = normalize(cross(az, nn) + vec3<f32>(1e-6, 0.0, 0.0)); let nth = cross(nn, e);
      let n2 = normalize(nn - (e * sl.x + nth * sl.y) * smoothstep(0.0, 0.3, dot(nn, -d))); // relief fades at the limb
      let mu0 = max(dot(n2, sd), 0.0);
      let shade = 2.0 * mu0 / (mu0 + max(dot(n2, -d), 1e-3));
      mcol = fr.night[8].rgb * alb * (0.035 + 0.965 * lit * shade);
    } else {
      let mar = n_vnoise(q * 2.2 + 0.37) * 0.65 + n_vnoise(q * 5.3 + 1.7) * 0.35;
      mcol = fr.night[8].rgb * (0.035 + 0.965 * lit) * (0.72 + 0.28 * smoothstep(0.35, 0.65, mar));
    }
    col = mix(col, max(col, mcol), k * min(1.0, 0.09 / (aa * aa)) * (1.0 - smoothstep(1.0 - aa, 1.0 + aa, rr)));
  }
  if (!air) { return col; }
  let g = max(mc, 0.0);
  let g_fade = smoothstep(glow_cut, 0.9986, mc);
  let glow = (pow(g, 6000.0) * 0.12 + pow(g, 400.0) * 0.035) * g_fade;
  return col + fr.night[8].rgb * k * smoothstep(-0.01, 0.0, md.z) * fr.night[9].w * glow;
}

/// What a glossy surface at p reflects along R (unit): `sky` (the caller's sky radiance for R) or, for rays going down when
/// `Renderer::set_reflections` has a ground, the lit ground where the ray meets it (painted by ext_ground_refl). rough blurs the ground
/// toward its plain lit colour. For shader extensions too (facade glass)
// Reflection from the probes around p: the ray p + R t is cut by each probe's box and the cube is read toward that point
// from the capture point (box projection); rays leaving through the box top read the sky by direction. Weight 1 inside a box, fading to 0 at `margin` outside; where the weights add
// to less than 1 the rest is `other` (ground plane or sky)
fn probe_only(p: vec3<f32>, R: vec3<f32>, rough: f32, other: vec3<f32>) -> vec3<f32> {
  let n = u32(fr.probe.x);
  if (n == 0u) { return other; }
  var acc = vec3<f32>(0.0);
  var wsum = 0.0;
  let inv = 1.0 / select(R, vec3<f32>(1e-6), abs(R) < vec3<f32>(1e-6));
  for (var k = 0u; k < n; k++) {
    let b = probes[k];
    let d = min(p - b.lo.xyz, b.hi.xyz - p);
    let w = clamp(1.0 + min(min(d.x, d.y), d.z) / b.pos.w, 0.0, 1.0);
    if (w <= 0.0) { continue; }
    let tf = max((b.hi.xyz - p) * inv, (b.lo.xyz - p) * inv);
    let t = max(min(min(tf.x, tf.y), tf.z), 0.0);
    // the box top is open sky: rays leaving through it read the cube by direction (infinitely far)
    let up = R.z > 0.0 && tf.z <= min(tf.x, tf.y);
    let dir = select(p + R * t - b.pos.xyz, R, up);
    acc += textureSampleLevel(t_probe, s_lin, dir, k, sqrt(rough) * fr.probe.y).rgb * w;
    wsum += w;
  }
  if (wsum > 1.0) { return acc / wsum; }
  return acc + other * (1.0 - wsum);
}
// What a surface at p mirrors along unit R: things on screen by their picture in the previous frame (Renderer::set_glossy_ssr), the rest
// from the probes, then `other`. For shader extensions too (facade glass)
fn probe_refl(p: vec3<f32>, R: vec3<f32>, rough: f32, other: vec3<f32>) -> vec3<f32> {
  let s = glossy_ssr(p, R, rough);
  if (s.a > 0.995) { return s.rgb; }
  return mix(probe_only(p, R, rough, other), s.rgb, s.a);
}

fn refl_ground(p: vec3<f32>, R: vec3<f32>, rough: f32, sky: vec3<f32>) -> vec3<f32> {
  if (fr.refl2.w < 0.5 || R.z > -1e-4) { return sky; }
  let o = select(p, fr.refl2.xyz, fr.refl2.w > 1.5);
  let h = fr.refl.w;
  if (o.z <= h) { return sky; }
  let H = o + R * ((h - o.z) / R.z);
  let up = vec3<f32>(0.0, 0.0, 1.0);
  let ndl = max(fr.sun_dir.z, 0.0);
  let light = fr.sun_col.rgb * ndl * select(1.0, shadow_at(H, up), ndl > 0.0) + fr.hemi_sky.rgb;
  let plain = fr.refl.rgb * (fr.sun_col.rgb * ndl + fr.hemi_sky.rgb) * 0.31830988618;
  var g = mix(ext_ground_refl(H.xy, fr.refl.rgb) * light * 0.31830988618, plain, clamp(rough * rough * 2.0, 0.0, 1.0));
  g = fog_mix(g, H);
  // the last few degrees above the horizon blend into the sky, as distant haze does
  return mix(sky, g, smoothstep(0.0, 0.02, -R.z));
}

// Share of the fog colour between the camera and p. Density falling with height is integrated exactly along the ray
// ---------- Below the water (Renderer::set_underwater) ----------
fn under() -> bool { return WET > 0.5 && fr.under[0].w > 0.5; }
// Share of the daylight that reaches p
fn under_light(p: vec3<f32>) -> vec3<f32> {
  if (!under()) { return vec3<f32>(1.0); }
  return exp(-fr.under[0].rgb * max(fr.under[1].w - p.z, 0.0));
}
// Sunlight gathered by the waves, on average 1: threads that run down along the bent sun direction. q = where that line meets the surface
fn under_threads(q: vec2<f32>) -> f32 {
  let t = fr.water.x;
  let w = sin(q.yx * vec2<f32>(0.83, 1.07) + vec2<f32>(0.31, -0.23) * t);
  let r = 1.0 - abs(2.0 * vnoise(q * 1.3 + 0.55 * w - vec2<f32>(0.17, 0.26) * t) - 1.0);
  return r * r * 1.9;
}
// What the water adds between p0 (`depth` below the surface) and L metres on along d, whose light falls off with K per metre of depth
fn under_glow(d: vec3<f32>, depth: f32, L: f32) -> vec3<f32> {
  let sg = fr.under[2].rgb;
  let g = sg - fr.under[0].rgb * d.z; // light grows on the way up, never as fast as it is lost
  // most light goes on nearly as it came: bright toward the sun, dim with it behind (mean over all directions 1)
  let m = 0.5 + 0.5 * dot(d, under_sun());
  let ph = 0.55 + 0.9 * m * m * m + 1.6 * pow(m, 14.0);
  return fr.under[1].rgb * ph * exp(-fr.under[0].rgb * depth) * sg / g * (vec3<f32>(1.0) - exp(-g * L));
}
// Way to the sun as it runs in the water, bent at the surface
fn under_sun() -> vec3<f32> { let h = fr.sun_dir.xy / 1.333; return vec3<f32>(h, sqrt(max(1.0 - dot(h, h), 0.05))); }
// Shafts of light on a line of sight from the camera: mean of the threads along it, weighted by what still reaches the eye. Water scatters
// light mostly onward, so the shafts stand out toward the sun and are gone with it behind (where one would look down them as a net)
fn under_shafts(d: vec3<f32>, L: f32, toward: f32) -> f32 {
  let k = (fr.under[0].w - 1.0) * smoothstep(-0.2, 0.6, toward);
  if (k <= 0.0) { return 1.0; }
  let s = under_sun();
  let far = min(L, 2.5 / fr.under[2].g);
  var sum = 0.0; var w = 0.0;
  // Even steps, close enough that the threads of one step run into those of the next
  for (var i = 0; i < 12; i++) {
    let f = (f32(i) + 0.5) / 12.0;
    let q = fr.cam.xyz + d * (far * f);
    let e = exp(-2.5 * f) * smoothstep(0.0, 0.2, f);
    sum += e * under_threads(q.xy + s.xy / s.z * (fr.under[1].w - q.z)); w += e;
  }
  let m = sum / w;
  return mix(1.0, m * m, k);
}
// Colour c at p seen through the water between it and the camera; beyond the surface there is none
fn under_mix(c: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
  let v = p - fr.cam.xyz;
  let len = max(length(v), 1e-4);
  let d = v / len;
  let top = fr.under[1].w + fr.under[2].w;
  let L = min(len, (top - fr.cam.z) / max(d.z, 1e-5));
  return c * exp(-fr.under[2].rgb * L) + under_glow(d, fr.under[1].w - fr.cam.z, L) * under_shafts(d, L, dot(d, under_sun()));
}

fn fog_amount(p: vec3<f32>) -> f32 {
  let v = p - fr.cam.xyz;
  if (under()) { return 1.0 - exp(-fr.under[2].g * length(v)); }
  var f = 0.0;
  if (fr.fog.x > 1.5) {
    var k = fr.fog.y;
    if (fr.zenith.w > 0.0) {
      let a = clamp((fr.cam.z - fr.horizon.w) * fr.zenith.w, -10.0, 60.0);
      let b = clamp(v.z * fr.zenith.w, -60.0, 60.0);
      // mean of exp(-h) from h = a to a + b
      k *= select((exp(-a) - exp(-a - b)) / b, exp(-a) * (1.0 - 0.5 * b), abs(b) < 1e-2);
    }
    f = 1.0 - exp(-k * length(v));
  }
  else if (fr.fog.x > 0.5) { f = smoothstep(fr.fog.y, fr.fog.z, dot(v, fr.cam_fwd.xyz)); }
  // closes from half the distance on, evenly over the screen (ground rows below the horizon go with 1 / distance)
  if (fr.fog.w > 0.0) { f = 1.0 - (1.0 - f) * smoothstep(1.0, 2.0, fr.fog.w / max(length(v.xy), 1e-3)); }
  return f;
}
fn fog_mix(c: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
  if (under()) { return under_mix(c, p); }
  let f = fog_amount(p);
  var col = fr.fog_col.rgb;
  if (fr.fog_col.w > 0.0 && f > 0.002) {
    let v = p - fr.cam.xyz;
    col = mix(col, sky_at(normalize(vec3<f32>(v.xy, max(v.z, 0.0)) + vec3<f32>(1e-4, 0.0, 0.0)), 0.0), fr.fog_col.w);
  }
  return mix(c, col, f);
}

// Opaque faces use the entry point without discard (fs): any discard in a shader prevents Apple GPU hidden surface removal (HSR),
// which makes triangle-heavy indoor scenes more than 2x slower. Only alpha-cut materials use fs_cut.
@fragment
fn fs(i: VOut, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> { dither(i.clip.xy); return out_space(shade(i, ff)); }
// Screen-door cross-fade: keep pixels whose noise falls in [dith.x, dith.y). Complementary ranges on two groups cover each pixel exactly once
fn dithered(p: vec2<f32>) -> bool { let n = swap_noise(p); return n < mat.dith.x || n >= mat.dith.y; }
fn dither(p: vec2<f32>) { if (DITHER > 0.5 && dithered(p)) { discard; } }

// Tree leaves: scale alpha by mip level so leaves do not vanish as alpha blurs in far mips (a *= 1 + mip x 0.35)
fn leaf_alpha(i: VOut, a: f32) -> f32 {
  if (mmode() < 0.5 || mmode() > 1.5) { return a; }
  let sz = vec2<f32>(textureDimensions(t_base));
  let dx = dpdx(i.uv * sz); let dy = dpdy(i.uv * sz);
  let mip = max(0.0, 0.5 * log2(max(dot(dx, dx), dot(dy, dy))));
  return a * (1.0 + mip * 0.35);
}
// Alpha-cut materials (leaves, impostors, bark switch band) draw twice: depth only first (discarding by alpha cut and switch pattern), then color only for pixels at the same depth (Equal), with no discard.
// Apple GPUs cannot do hidden surface removal with discarding shaders and would light every overlapping leaf, so the expensive shading runs only once on visible pixels
@fragment
fn fs_cut_pre(i: VOut) -> @location(0) vec4<f32> {
  dither(i.clip.xy);
  if (mmode() > 3.5) {
    if (imp_frag(i).a < mat.flags.w || swap_noise(i.clip.xy) < i.ln.z) { discard; }
    return vec4<f32>(0.0);
  }
  let a = surface(mat.base * i.col, i.uv, i.lp, i.ln, i.vo).a * wire_cover(i.wpos, i.nrm);
  if (leaf_alpha(i, a / fade(i)) < mat.flags.w || faded(i)) { discard; }
  if (mmode() > 0.5 && mmode() < 2.5 && swap_noise(i.clip.xy) >= i.vo.x) { discard; }
  return vec4<f32>(0.0);
}
@fragment
fn fs_cut_eq(i: VOut, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
  dither(i.clip.xy);
  if (mmode() > 3.5) { let t = imp_frag(i); return vec4<f32>(fog_mix(imp_lit(t.rgb, normalize(i.nrm), imp_normal(i), i.wpos), i.wpos), 1.0); }
  return vec4<f32>(shade(i, ff).rgb, 1.0);
}

@fragment
fn fs_cut(i: VOut, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
  dither(i.clip.xy);
  if (mmode() > 3.5) {
    let t = imp_frag(i);
    if (fr.probe.z > 0.5) { discard; }
    if (t.a < mat.flags.w || swap_noise(i.clip.xy) < i.ln.z) { discard; }
    return vec4<f32>(fog_mix(imp_lit(t.rgb, normalize(i.nrm), imp_normal(i), i.wpos), i.wpos), 1.0);
  }
  let c = shade(i, ff);
  if (leaf_alpha(i, c.a / fade(i)) < mat.flags.w || faded(i)) { discard; }
  if (fr.probe.z < 0.5 && mmode() > 0.5 && mmode() < 2.5 && swap_noise(i.clip.xy) >= i.vo.x) { discard; }
  return c;
}

// Instance fade of a standard material (vertex alpha x instance alpha; 1 for other kinds). Alpha-cut materials dither it per pixel
fn fade(i: VOut) -> f32 { if (mmode() < 0.5) { return max(i.col.a, 1e-4); } return 1.0; }
fn faded(i: VOut) -> bool { return mmode() < 0.5 && i.col.a < 1.0 && swap_noise(i.clip.xy) >= i.col.a; }
// Under MSAA instead of alpha cut: sharpen alpha to a one-pixel-wide ramp around the threshold for sample coverage (same form as alpha-to-coverage).
// No discard, so Apple GPU hidden surface removal is less disrupted
fn a2c(a: f32) -> f32 { return clamp((a - mat.flags.w) / max(fwidth(a), 1e-4) + 0.5, 0.0, 1.0); }
@fragment
fn fs_a2c(i: VOut, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
  dither(i.clip.xy);
  let c = shade(i, ff);
  return vec4<f32>(c.rgb, a2c(leaf_alpha(i, c.a / fade(i))) * fade(i));
}

@fragment
fn fs_in(i: VOutI, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> { dither(i.clip.xy); return out_space(shade_in(i, ff)); }

@fragment
fn fs_in_cut(i: VOutI, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
  dither(i.clip.xy);
  let c = shade_in(i, ff);
  if (c.a / fade_i(i) < mat.flags.w || faded_i(i)) { discard; }
  return c;
}
@fragment
fn fs_in_a2c(i: VOutI, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
  dither(i.clip.xy);
  let c = shade_in(i, ff);
  return vec4<f32>(c.rgb, a2c(c.a / fade_i(i)) * fade_i(i));
}

fn shade_in(i: VOutI, ff: bool) -> vec4<f32> {
  var n = normalize(i.nrm);
  if (!ff) { n = -n; }
  let vo = vec3<f32>(f32(i.vo & 32767u) / 32767.0, f32((i.vo >> 15u) & 32767u) / 32767.0, f32((i.vo >> 30u) & 1u));
  var base = surface(mat.base * i.col, i.uv, i.lp, i.ln, vo);
  base.a *= wire_cover(i.wpos, i.nrm);
  if (mat.photo.z > 0.5) { return vec4<f32>(base.rgb * glow_gain(), base.a); }
  let pf = select(0u, u32(mat.pbr.w), mmode() < 0.5);
  let puv = i.uv * mat.pbr_uv.zw + mat.pbr_uv.xy;
  if ((pf & 1u) != 0u) {
    if ((pf & 16u) != 0u && mat.flags.x < 1.5) { n = perturb_normal_tangent(n, i.lp, i.ln.x, puv, mat.pbr.y); }
    else { n = perturb_normal(n, i.wpos, puv, mat.pbr.y); }
  }
  if (mmode() < 0.5 && mat.pane.x > 0.0) { n = pane_normal(n, i.wpos, mat.pane.xy, mat.pane.z, mat.pane.w); }
  var metal = mat.emissive.w;
  var rough = select(1.0, mat.pbr.x, mat.pbr.x > 0.0);
  if ((pf & 2u) != 0u) {
    let mr = textureSample(t_mr, s_rep, puv);
    rough *= mr.g;
    metal *= mr.b;
  }
  metal = clamp(metal, 0.0, 1.0);
  let ao = select(1.0, mix(1.0, textureSample(t_ao, s_rep, puv).r, mat.pbr.z), (pf & 4u) != 0u);
  var emi = select(mat.emissive.rgb, mat.emissive.rgb * textureSample(t_emi, s_rep, puv).rgb, (pf & 8u) != 0u) * glow_gain();
  let recv = !mflag(0u);
  let irr = indoor_irr(i.wpos, n);
  let amb = irr * fr.lamp.rgb * ao;
  let use_spec = mmode() < 0.5 && (mat.pbr.x > 0.0 || (pf & 2u) != 0u);
  var col: vec3<f32>;
  if (!use_spec) {
    col = base.rgb * (1.0 - metal) * (amb + dyn_lights_r(n, i.wpos, recv)) * 0.31830988618 + emi;
  } else {
    let r0 = clamp(rough, 0.04, 1.0);
    let a = r0 * r0;
    let a2 = spec_aa_a2(n, a * a);
    let r = clamp(sqrt(sqrt(a2)), r0, 1.0);
    let V = normalize(fr.cam.xyz - i.wpos);
    let ndv = max(dot(n, V), 1e-4);
    let F0 = mix(vec3<f32>(0.04), base.rgb, metal);
    let dl = dyn_lights_pbr(n, V, i.wpos, F0, a2, ndv, recv);
    let F_env = F0 + (max(vec3<f32>(1.0 - r), F0) - F0) * pow(1.0 - ndv, 5.0);
    // Ambient specular reads the baked light arriving from the mirror direction (6-direction light volume), and the light
    // it reflects is taken out of the diffuse part, so a dielectric under uniform light keeps its brightness
    let ks = F_env * (1.0 - r * 0.5);
    let R = reflect(-V, n);
    var amb_r = indoor_irr(i.wpos, R) * fr.lamp.rgb * ao;
    let ss = glossy_ssr(i.wpos, R, r);
    amb_r = mix(amb_r, ss.rgb * 3.14159265359, ss.a);
    col = base.rgb * (1.0 - metal) * (amb * (1.0 - ks) + dl.diff) * 0.31830988618 + dl.spec + amb_r * ks * 0.31830988618 + emi;
  }
  return vec4<f32>(col, base.a);
}
// Indoor counterparts of fade / faded (instance fade of standard materials)
fn fade_i(i: VOutI) -> f32 { if (mmode() < 0.5) { return max(i.col.a, 1e-4); } return 1.0; }
fn faded_i(i: VOutI) -> bool { return mmode() < 0.5 && i.col.a < 1.0 && swap_noise(i.clip.xy) >= i.col.a; }

/// Material color x texture. Texture coordinates: UV for UV textures; for image surfaces, three-direction projection in part coordinates (top and bottom faces = (x, −z), vertical faces = (horizontal, height))
fn surface(b: vec4<f32>, uv0: vec2<f32>, lp: vec3<f32>, ln: vec3<f32>, vo: vec3<f32>) -> vec4<f32> {
  var base = b;
  var uv = uv0;
  if (mat.flags.x > 1.5) {
    let ia = abs(ln);
    if (ia.y >= ia.x && ia.y >= ia.z) { uv = vec2<f32>(lp.x, -lp.z); } else if (ia.x > ia.z) { uv = vec2<f32>(-lp.z, lp.y); } else { uv = vec2<f32>(lp.x, lp.y); }
    if (mat.photo.x > 0.5) { uv = uv.yx; }
    uv = uv / mat.flags.y;
    if (mat.photo.y > 0.5) { if (vo.z > 0.5) { uv.x = -uv.x; } uv = uv + vo.xy; }
  }
  let tex = textureSample(t_base, s_rep, uv);
  if (mat.flags.x > 1.5) { base = vec4<f32>(base.rgb * tex.rgb * mat.flags.z, base.a); }
  else if (mat.flags.x > 0.5) { base = base * tex; }
  return base;
}

/// Spot shadow: 3×3 comparison average in this light's map. texel = world size of one shadow texel at p (normal offset)
fn spot_shadow(k: i32, p: vec3<f32>, n: vec3<f32>, texel: f32) -> f32 {
  let q = fr.spot_vp[k] * vec4<f32>(p + n * texel * 1.5, 1.0);
  if (q.w <= 0.0) { return 1.0; }
  let c = q.xyz / q.w;
  let uv = vec2<f32>(c.x * 0.5 + 0.5, 0.5 - c.y * 0.5);
  let m = 1.5 * fr.maps.x;
  if (any(uv < vec2<f32>(m)) || any(uv > vec2<f32>(1.0 - m)) || c.z > 1.0) { return 1.0; }
  return tile_pcf(k, uv, c.z);
}
// 3×3 comparison average in spot map k (4 = detail map)
fn tile_pcf(k: i32, uv: vec2<f32>, d: f32) -> f32 {
  var s = 0.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    s += textureSampleCompareLevel(t_spots, s_cmp, uv + vec2<f32>(f32(x), f32(y)) * fr.maps.x, k, d);
  } }
  return s / 9.0;
}

/// Irradiance (sun scale) below which a fixed light skips its shadow lookup, and above which it takes the 3×3 average
const FIX_SHADOW_MIN: f32 = 0.02;
const FIX_SHADOW_WIDE: f32 = 0.3;
/// Fixed-light shadow in the light's cached layer: 3×3 comparison average, or one filtered tap when `wide` is false
fn fixed_shadow(k: i32, p: vec3<f32>, n: vec3<f32>, texel: f32, wide: bool) -> f32 {
  let q = fix_vp[k] * vec4<f32>(p + n * texel * 1.5, 1.0);
  if (q.w <= 0.0) { return 1.0; }
  let c = q.xyz / q.w;
  let uv = vec2<f32>(c.x * 0.5 + 0.5, 0.5 - c.y * 0.5);
  let t = 1.0 / f32(textureDimensions(t_fix).x);
  if (any(uv < vec2<f32>(1.5 * t)) || any(uv > vec2<f32>(1.0 - 1.5 * t)) || c.z > 1.0) { return 1.0; }
  if (!wide) { return textureSampleCompareLevel(t_fix, s_cmp, uv, k, c.z); }
  var s = 0.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    s += textureSampleCompareLevel(t_fix, s_cmp, uv + vec2<f32>(f32(x), f32(y)) * t, k, c.z);
  } }
  return s / 9.0;
}

/// Locate the 3D frustum cluster index for world position p, or -1 if outside the view frustum.
fn cluster_id_at(p: vec3<f32>) -> i32 {
  let q = fr.view_proj * vec4<f32>(p, 1.0);
  if (q.w <= 1e-5) { return -1; }
  let ndc = q.xy / q.w;
  if (abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0) { return -1; }
  let z = dot(p - fr.cam.xyz, fr.cam_fwd.xyz);
  if (z < 0.0) { return -1; }
  let cx = u32(clamp(floor((ndc.x * 0.5 + 0.5) * f32(CLUSTER_X)), 0.0, f32(CLUSTER_X - 1u)));
  let cy = u32(clamp(floor((ndc.y * 0.5 + 0.5) * f32(CLUSTER_Y)), 0.0, f32(CLUSTER_Y - 1u)));
  var cz = 0u;
  if (z > fr.nlight.y) {
    let t = log(z / fr.nlight.y) * fr.nlight.z;
    cz = u32(clamp(floor(t * f32(CLUSTER_Z)), 0.0, f32(CLUSTER_Z - 1u)));
  }
  return i32(cx + cy * CLUSTER_X + cz * (CLUSTER_X * CLUSTER_Y));
}

struct DynLit { diff: vec3<f32>, spec: vec3<f32> };

/// Unified per-light evaluation (diffuse irradiance + optional GGX specular) with a single shadow tap.
fn eval_dyn_lit(j: u32, n: vec3<f32>, V: vec3<f32>, p: vec3<f32>, F0: vec3<f32>, a2: f32, ndv: f32, recv: bool, do_spec: bool) -> DynLit {
  let l = fr.lights[j];
  if (!do_spec && l.sh.z > 0.5) { return DynLit(vec3<f32>(0.0), vec3<f32>(0.0)); }
  let v = l.pos.xyz - p;
  let d2 = max(dot(v, v), 1e-4);
  let r2 = l.pos.w * l.pos.w;
  let w = clamp(1.0 - (d2 * d2) / (r2 * r2), 0.0, 1.0);
  if (w <= 0.0) { return DynLit(vec3<f32>(0.0), vec3<f32>(0.0)); }
  let L = v * inverseSqrt(d2);
  var cone = 1.0;
  if (l.dir.w > -1.5) { cone = smoothstep(l.dir.w, l.col.w, dot(-L, l.dir.xyz)); }
  let ndl = max(dot(n, L), 0.0);
  if (cone * ndl <= 0.0) { return DynLit(vec3<f32>(0.0), vec3<f32>(0.0)); }
  var vis = 1.0;
  if (recv && l.sh.x >= 0.0) { vis = spot_shadow(i32(l.sh.x), p, n, sqrt(d2) * l.sh.y); }
  else if (recv && l.sh.w > 0.5) {
    // Many fixed lights reach each pixel: weak ones skip the lookup or take one filtered tap (the 3×3 average only where the light is strong)
    let e = dot(l.col.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)) * ndl * cone * w * w / d2;
    if (e > FIX_SHADOW_MIN) { vis = fixed_shadow(i32(l.sh.w) - 1, p, n, sqrt(d2) * l.sh.y, e > FIX_SHADOW_WIDE); }
  }
  let rad = l.col.rgb * (ndl * cone * vis * w * w / d2);
  var spec = vec3<f32>(0.0);
  if (do_spec) { spec = rad * ggx_brdf(n, V, L, F0, a2, ndv, ndl); }
  // Baked light (Renderer::set_baked_lights): its diffuse is already in the bake, only the highlight is added
  return DynLit(select(rad, vec3<f32>(0.0), l.sh.z > 0.5), spec);
}

/// Light arriving from the dynamic lights on a surface at p with normal n (same scale as sun_col x n·l).
/// Inverse-square falloff with a smooth window to zero at range (as three.js), spot cone by smoothstep.
/// Uses the 16×9×24 cluster table when active, falling back to a linear scan if disabled or outside the frustum.
fn dyn_lights(n: vec3<f32>, p: vec3<f32>) -> vec3<f32> { return dyn_lights_r(n, p, true); }
fn dyn_lights_r(n: vec3<f32>, p: vec3<f32>, recv: bool) -> vec3<f32> {
  return dyn_lights_core(n, vec3<f32>(0.0), p, vec3<f32>(0.0), 1.0, 1.0, recv, false).diff;
}

/// Combined diffuse + GGX specular dynamic lighting in a single cluster lookup and shadow loop.
fn dyn_lights_pbr(n: vec3<f32>, V: vec3<f32>, p: vec3<f32>, F0: vec3<f32>, a2: f32, ndv: f32, recv: bool) -> DynLit {
  return dyn_lights_core(n, V, p, F0, a2, ndv, recv, true);
}

fn dyn_lights_core(n: vec3<f32>, V: vec3<f32>, p: vec3<f32>, F0: vec3<f32>, a2: f32, ndv: f32, recv: bool, do_spec: bool) -> DynLit {
  let k = u32(fr.nlight.x);
  if (k == 0u) { return DynLit(vec3<f32>(0.0), vec3<f32>(0.0)); }
  var d_acc = vec3<f32>(0.0);
  var s_acc = vec3<f32>(0.0);
  if (fr.nlight.w > 0.5) {
    let cid = cluster_id_at(p);
    if (cid >= 0) {
      let base = u32(cid) * MAX_PER_CLUSTER;
      let cnt = cluster_counts[u32(cid)];
      for (var m = 0u; m < cnt; m++) {
        let dl = eval_dyn_lit(cluster_indices[base + m], n, V, p, F0, a2, ndv, recv, do_spec);
        d_acc += dl.diff;
        s_acc += dl.spec;
      }
      return DynLit(d_acc, s_acc);
    }
  }
  for (var j = 0u; j < k; j++) {
    let dl = eval_dyn_lit(j, n, V, p, F0, a2, ndv, recv, do_spec);
    d_acc += dl.diff;
    s_acc += dl.spec;
  }
  return DynLit(d_acc, s_acc);
}

/// MikkTSpace vertex-tangent normal mapping (when glTF TANGENT attribute is present).
fn perturb_normal_tangent(N: vec3<f32>, t_in: vec3<f32>, sign_w: f32, uv: vec2<f32>, scale: f32) -> vec3<f32> {
  let T = normalize(t_in - N * dot(t_in, N) + vec3<f32>(1e-6, 0.0, 0.0));
  let B = cross(N, T) * select(-1.0, 1.0, sign_w >= 0.0);
  var map_n = textureSample(t_nrm, s_rep, uv).xyz * 2.0 - 1.0;
  map_n = vec3<f32>(map_n.xy * scale, map_n.z);
  return normalize(T * map_n.x + B * map_n.y + N * map_n.z);
}

/// Screen-space derivative tangent frame for tangent-space normal maps (no per-vertex tangent required, screen-Y invariant).
fn perturb_normal(N: vec3<f32>, p: vec3<f32>, uv: vec2<f32>, scale: f32) -> vec3<f32> {
  let dp1 = dpdx(p);
  let dp2 = dpdy(p);
  let duv1 = dpdx(uv);
  let duv2 = dpdy(uv);
  let det = duv1.x * duv2.y - duv1.y * duv2.x;
  let s = select(-1.0, 1.0, det >= 0.0);
  var T = (dp1 * duv2.y - dp2 * duv1.y) * s;
  var B = (dp2 * duv1.x - dp1 * duv2.x) * s;
  T = T - N * dot(T, N);
  B = B - N * dot(B, N);
  let invmax = inverseSqrt(max(dot(T, T), dot(B, B)) + 1e-12);
  let tbn = mat3x3<f32>(T * invmax, B * invmax, N);
  var map_n = textureSample(t_nrm, s_rep, uv).xyz * 2.0 - 1.0;
  map_n = vec3<f32>(map_n.xy * scale, map_n.z);
  return normalize(tbn * map_n);
}

/// Kaplanyan/Toksvig geometric specular anti-aliasing: raises GGX alpha^2 from screen-space normal variance.
fn spec_aa_a2(n: vec3<f32>, a2: f32) -> f32 {
  let dndx = dpdx(n);
  let dndy = dpdy(n);
  let v = min(0.5 * (dot(dndx, dndx) + dot(dndy, dndy)), 0.18);
  return clamp(a2 + v, a2, 1.0);
}

/// Cook-Torrance GGX specular BRDF (D * F * V).
fn ggx_brdf(n: vec3<f32>, V: vec3<f32>, L: vec3<f32>, F0: vec3<f32>, a2: f32, ndv: f32, ndl: f32) -> vec3<f32> {
  let H = normalize(L + V);
  let ndh = max(dot(n, H), 0.0);
  let vdh = max(dot(V, H), 0.0);
  let dd = ndh * ndh * (a2 - 1.0) + 1.0;
  let D = a2 / (3.14159265 * dd * dd);
  let F = F0 + (vec3<f32>(1.0) - F0) * pow(1.0 - vdh, 5.0);
  let vis = 0.5 / max(ndl * sqrt(ndv * ndv * (1.0 - a2) + a2) + ndv * sqrt(ndl * ndl * (1.0 - a2) + a2), 1e-5);
  return D * F * vis;
}

// Sun (shadow map) + hemisphere light + dynamic lights, Lambert
fn sunlit(d: vec3<f32>, n: vec3<f32>, p: vec3<f32>) -> vec3<f32> { return sunlit_r(d, n, p, true); }
// recv = false: lit as if nothing shadows it (sun and spot shadows skipped)
fn sunlit_r(d: vec3<f32>, n: vec3<f32>, p: vec3<f32>, recv: bool) -> vec3<f32> {
  let ndl = max(dot(n, fr.sun_dir.xyz), 0.0);
  let sh = select(1.0, shadow_at(p, n), recv && ndl > 0.0);
  let hemi = mix(fr.hemi_gnd.rgb, fr.hemi_sky.rgb, n.z * 0.5 + 0.5);
  return d * ((fr.sun_col.rgb * ndl * sh + hemi) * under_light(p) + dyn_lights_r(n, p, recv)) * 0.31830988618;
}
// Impostor light: sunlit() for a pixel that holds many leaves, plus sun coming through them toward the shaded side.
// m = their average normal (imp_normal): the part |m| faces along m, the rest every way (a sphere of directions catches 1/4 of the sun).
// n = smooth crown normal, only to start the shadow lookup on the sun side.
// Light through green leaves turns yellow-green, light through pale petals keeps their colour (imp.z: 0 leaves .. 1 petals)
fn imp_lit(d: vec3<f32>, n: vec3<f32>, m: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
  let l = fr.sun_dir.xyz;
  let sh = shadow_at(p, select(-n, n, dot(n, l) >= 0.0));
  let r = min(length(m), 1.0);
  let front = 0.25 * (1.0 - r) + max(dot(m, l), 0.0);
  let behind = front - dot(m, l);
  let hemi = mix(fr.hemi_gnd.rgb, fr.hemi_sky.rgb, m.z * 0.5 + 0.5);
  let back = (behind * 0.45 + 0.06) * mix(vec3<f32>(1.05, 1.1, 0.55), vec3<f32>(1.3, 1.16, 1.2), mat.imp.z);
  return d * (fr.sun_col.rgb * sh * (front + back) + hemi + dyn_lights_r(m / max(r, 1e-3), p, true)) * 0.31830988618;
}
// Glow channel gain of this material (Material::glow_ch, Renderer::set_glow_gain); 1 when not on a channel. Extensions may call it
fn glow_gain() -> f32 { let c = u32(mat.wire.w); return select(fr.glow[c / 4u][c % 4u], 1.0, c == 0u); }
// Standard-material flags packed in imp.z (render.rs MatU): bit 0 = does not receive shadows
fn mflag(bit: u32) -> bool { return mmode() < 0.5 && ((u32(mat.imp.z) >> bit) & 1u) == 1u; }

fn shade(i: VOut, ff: bool) -> vec4<f32> {
  { var eo = vec4<f32>(0.0); if (ext_shade(i, ff, &eo)) { return eo; } }
  if (mmode() > 4.5 && mmode() < 5.5) { return water(i, ff); }
  var n = normalize(i.nrm);
  if (!ff) { n = -n; }
  var base: vec4<f32>;
  if (mmode() > 2.5 && mmode() < 3.5) { base = vec4<f32>(i.col.rgb + i.col.a * textureSample(t_base, s_rep, i.uv).rgb, 1.0); }
  else { base = surface(mat.base * i.col, i.uv, i.lp, i.ln, i.vo); }
  base.a *= wire_cover(i.wpos, i.nrm);
  let pf = select(0u, u32(mat.pbr.w), mmode() < 0.5);
  let puv = i.uv * mat.pbr_uv.zw + mat.pbr_uv.xy;
  if ((pf & 1u) != 0u) {
    if ((pf & 16u) != 0u && mat.flags.x < 1.5) { n = perturb_normal_tangent(n, i.lp, i.ln.x, puv, mat.pbr.y); }
    else { n = perturb_normal(n, i.wpos, puv, mat.pbr.y); }
  }
  if (mmode() < 0.5 && mat.pane.x > 0.0) { n = pane_normal(n, i.wpos, mat.pane.xy, mat.pane.z, mat.pane.w); }
  var metal = mat.emissive.w;
  var rough = select(1.0, mat.pbr.x, mat.pbr.x > 0.0);
  if ((pf & 2u) != 0u) {
    let mr = textureSample(t_mr, s_rep, puv);
    rough *= mr.g;
    metal *= mr.b;
  }
  metal = clamp(metal, 0.0, 1.0);
  let ao = select(1.0, mix(1.0, textureSample(t_ao, s_rep, puv).r, mat.pbr.z), (pf & 4u) != 0u);
  var emi = select(mat.emissive.rgb, mat.emissive.rgb * textureSample(t_emi, s_rep, puv).rgb, (pf & 8u) != 0u) * glow_gain();
  let diffuse = base.rgb * (1.0 - metal);
  var d = diffuse;
  // ground macro variation: a prebuilt 256² texture read at two scales (173 m, 1130 m), strength 0.6. Layer count depends on quality tier (macro_hi.w)
  if (mground() > 0.5 && fr.macro_hi.w > 0.5) {
    let tp = vec2<f32>(i.wpos.x, -i.wpos.y);
    var mc = textureSample(t_macro, s_rep, tp / 173.0).r;
    if (fr.macro_hi.w > 1.5) { mc = mc * 0.6 + textureSample(t_macro, s_rep, tp / 1130.0 + vec2<f32>(0.37, 0.61)).r * 0.4; }
    d = d * mix(vec3<f32>(1.0), mix(fr.macro_lo.rgb, fr.macro_hi.rgb, smoothstep(0.2, 0.8, mc)), 0.6);
  }
  // extension: paint the ground (outdoor ground material only), change the surface (false = this pixel transparent; alpha 0 instead of discard preserves hidden surface removal for opaque faces)
  if (mground() > 0.5) { d = ext_ground(i.wpos.xy, d); }
  // Shoreline / piling / rock wetness line (0..0.25 m above water level) & underwater caustics (below water level) when Renderer::set_wetness_level is set
  var wet = 0.0;
  if (fr.shadow_px3.z > 0.5 && (mmode() < 0.5 || (mmode() > 2.5 && mmode() < 3.5))) {
    let wz = i.wpos.z - fr.shadow_px3.w;
    if (wz < 0.30) {
      let w_jit = (vnoise(i.wpos.xy * 1.6) - 0.5) * 0.08;
      wet = 1.0 - smoothstep(0.02, 0.25 + w_jit, wz);
      d = mix(d, d * 0.52, wet);
      rough = mix(rough, 0.15, wet);
      if (wz < 0.0 && wz > -4.5 && n.z > 0.1) {
        let ct = fr.water.x;
        let cd = distance(fr.cam.xyz, i.wpos);
        let cfade = smoothstep(0.0, 0.16, -wz) * (1.0 - smoothstep(1.2, 4.5, -wz)) * smoothstep(0.1, 0.45, n.z) * (1.0 - smoothstep(35.0, 95.0, cd));
        if (cfade > 0.005) {
          let cp = i.wpos.xy * 0.85;
          let c1 = vnoise(cp + vec2<f32>(ct * 0.22, -ct * 0.16));
          let c2 = vnoise(cp * 1.35 + vec2<f32>(-ct * 0.19, ct * 0.25) + vec2<f32>(c1 * 1.1, c1 * 0.8));
          let ridge = exp(-abs(c1 - 0.5) * 26.0) * exp(-abs(c2 - 0.5) * 16.0);
          let c_net = max(exp(-abs(c2 - 0.5) * 30.0) * 0.65, ridge * 1.6);
          emi += fr.sun_col.rgb * under_light(i.wpos) * (c_net * cfade * 0.26);
        }
      }
    }
  }
  var alpha = base.a;
  if (!ext_surface(i, &d, &alpha)) { return vec4<f32>(0.0); }

  var c: vec3<f32>;
  if (mat.photo.z > 0.5) { c = base.rgb * glow_gain(); }
  else {
    let recv = !mflag(0u);
    let use_spec = mmode() < 0.5 && (mat.pbr.x > 0.0 || (pf & 2u) != 0u || wet > 0.05);
    if (!use_spec && (pf & 4u) == 0u) {
      c = sunlit_r(d, n, i.wpos, recv) + emi;
    } else {
      let Ls = fr.sun_dir.xyz;
      let ndl = max(dot(n, Ls), 0.0);
      let sh = select(1.0, shadow_at(i.wpos, n), recv && ndl > 0.0);
      let day = under_light(i.wpos);
      let sun = fr.sun_col.rgb * day;
      let hemi = mix(fr.hemi_gnd.rgb, fr.hemi_sky.rgb, n.z * 0.5 + 0.5) * ao * day;
      if (!use_spec) {
        c = d * (sun * ndl * sh + hemi + dyn_lights_r(n, i.wpos, recv)) * 0.31830988618 + emi;
      } else {
        let r0 = clamp(rough, 0.04, 1.0);
        let a = r0 * r0;
        let a2 = spec_aa_a2(n, a * a);
        let r = clamp(sqrt(sqrt(a2)), r0, 1.0);
        let V = normalize(fr.cam.xyz - i.wpos);
        let ndv = max(dot(n, V), 1e-4);
        let F0 = mix(vec3<f32>(0.04), base.rgb, metal);
        let dl = dyn_lights_pbr(n, V, i.wpos, F0, a2, ndv, recv);
        c = d * (sun * ndl * sh + hemi + dl.diff) * 0.31830988618 + dl.spec + emi;
        if (ndl > 0.0) { c += sun * (ndl * sh) * ggx_brdf(n, V, Ls, F0, a2, ndv, ndl); }
        let R = reflect(-V, n);
        let F_env = F0 + (max(vec3<f32>(1.0 - r), F0) - F0) * pow(1.0 - ndv, 5.0);
        if (fr.maps.y > 0.5) {
          let prefiltered = probe_refl(i.wpos, R, r, refl_ground(i.wpos, R, r, textureSampleLevel(t_env, s_lin, R, r * 4.0).rgb));
          let brdf = textureSampleLevel(t_brdf, s_lin, vec2<f32>(ndv, r), 0.0).rg;
          c += prefiltered * (F_env * brdf.x + brdf.y) * ao * day;
        } else {
          let env_s = mix(fr.hemi_gnd.rgb, mix(fr.horizon.rgb, fr.zenith.rgb, pow(clamp(R.z, 0.0, 1.0), 0.5)), smoothstep(-0.1, 0.15, R.z));
          c += probe_refl(i.wpos, R, r, refl_ground(i.wpos, R, r, env_s * (1.0 - r * 0.5) * 0.31830988618)) * F_env * ao * day;
        }
      }
    }
  }
  return vec4<f32>(fog_mix(c, i.wpos), alpha);
}

// Sky: full-screen triangle at the far plane (reverse-Z depth 0). View direction from the inverse camera matrix
struct SkyOut { @builtin(position) clip: vec4<f32>, @location(0) ndc: vec2<f32> };
@vertex
fn vs_sky(@builtin(vertex_index) k: u32) -> SkyOut {
  let p = vec2<f32>(f32((k << 1u) & 2u) * 2.0 - 1.0, f32(k & 2u) * 2.0 - 1.0);
  var o: SkyOut; o.clip = vec4<f32>(p, 0.0, 1.0); o.ndc = p; return o;
}
@fragment
fn fs_sky(i: SkyOut) -> @location(0) vec4<f32> {
  // inv_vp = inverse of view-projection without camera position (camera = origin): a point on the near plane is the direction
  let a = fr.inv_vp * vec4<f32>(i.ndc, 1.0, 1.0);
  let d = normalize(a.xyz / a.w);
  var c = sky_color(d);
  // Pixel angle (derivatives in uniform control flow, before the night branch)
  let px = max(length(fwidth(d)), 1e-5);
  if (fr.night[0].y > 0.001) { c += night_stars(d, px); }
  if (fr.night[7].w > 0.0) { c = night_moon(c, d, px); }
  // Below the water: endless water downward. Upward the surface covers the sky, which it takes from the scene copy
  if (under() && d.z <= 0.0) { c = under_mix(vec3<f32>(0.0), fr.cam.xyz + d * 1e4); }
  // exponential fog (light haze) turns the background into the horizon color (the sky layer has no fog)
  return vec4<f32>(c, 1.0);
}

// Shadow map: depth only, from the sun direction
struct ShOut { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32> };
@group(0) @binding(20) var<uniform> spot_cam: mat4x4<f32>;
@vertex
fn vs_spot_shadow(v: VIn) -> ShOut {
  var o: ShOut; o.clip = spot_cam * place(v, spot_cam, vec4<f32>(0.0)).w; o.uv = v.uv;
  if (faded_out(v)) { o.clip = vec4<f32>(0.0, 0.0, -2.0, 1.0); }
  return o;
}
// Instances faded below half alpha stop casting shadows (a shadow map has no partial cover)
fn faded_out(v: VIn) -> bool { return mmode() < 0.5 && v.icol.a < 0.5; }
@vertex
fn vs_shadow(v0: VIn) -> ShOut {
  let v = thinned(v0);
  var o: ShOut; o.clip = fr.shadow_vp * place(v, fr.shadow_vp, vec4<f32>(0.0)).w; o.uv = v.uv;
  if (faded_out(v)) { o.clip = vec4<f32>(0.0, 0.0, -2.0, 1.0); }
  return o;
}
@fragment
fn fs_shadow(i: ShOut) {
  if (mat.dith.x > 0.0 || mat.dith.y < 1.0) { if (dithered(i.clip.xy)) { discard; } }
  if (mat.flags.w > 0.0 && mat.flags.x > 0.5 && mat.flags.x < 1.5) {
    if (mat.base.a * textureSample(t_base, s_rep, i.uv).a < mat.flags.w) { discard; }
  }
}

// ---------- Water. Vertex color = (depth m, flow x, flow y [m/s, ENU], foam) ----------
// Lake: four wave layers at the wind direction and +35°, −25°, +70° (wavelengths 1.7, 0.9, 0.37, 0.13 m, deep-water phase speed); layers finer than one screen cell are removed and their variance goes into roughness (Toksvig).
// River: flow map (two samples half a period out of phase, period 1.6 s), foam and current streaks. Sea: see sea_waves.
// Common: sun glint GGX (roughness 0.07), sky reflection x Fresnel (F0 0.02), shallower water is more transparent and brighter. Seen from below: water_below.
var<private> w_lost: f32;
fn lake_g(p: vec2<f32>) -> vec2<f32> {
  w_lost = 0.0;
  // fr.water.yz is already normalized on the CPU (render.rs)
  let d0 = fr.water.yz;
  // Precomputed per-octave (kw, cos_ang, sin_ang, amp) and (omega, phase0) — avoids per-pixel trig/sqrt in loop
  const K0: vec4<f32> = vec4<f32>(3.69599135, 1.0,       0.0,       0.40);
  const K1: vec4<f32> = vec4<f32>(6.98131700, 0.8191520, 0.5735764, 0.28);
  const K2: vec4<f32> = vec4<f32>(16.9815820, 0.9063078, -0.4226183, 0.20);
  const K3: vec4<f32> = vec4<f32>(48.3321947, 0.3420201, 0.9396926, 0.12);
  let ls = array<vec4<f32>, 4>(K0, K1, K2, K3);
  let op = array<vec2<f32>, 4>(
    vec2<f32>(6.0214343, 0.0),
    vec2<f32>(8.2756704, 1.7),
    vec2<f32>(12.906948, 3.4),
    vec2<f32>(21.774730, 5.1),
  );
  let s = fr.water.w;
  let t = fr.water.x;
  // Two-scale domain warp + wind-gust envelopes break up straight parallel wave stripes into short-crested groups
  let wuv1 = p * 0.11 + vec2<f32>(t * 0.035, -t * 0.025);
  let wuv2 = p * 0.27 + vec2<f32>(-t * 0.06, t * 0.045) + vec2<f32>(5.2, 13.7);
  let wx = (vnoise(wuv1) - 0.5) * 2.4 + (vnoise(wuv2) - 0.5) * 0.9;
  let wy = (vnoise(wuv1 + vec2<f32>(17.3, 9.2)) - 0.5) * 2.4 + (vnoise(wuv2 + vec2<f32>(3.1, 21.4)) - 0.5) * 0.9;
  let gust = vnoise(p * 0.065 - d0 * (t * 0.22));
  let pw = p + vec2<f32>(wx, wy);
  var g = vec2<f32>(0.0);
  for (var k = 0; k < 4; k++) {
    let l = ls[k];
    let d = vec2<f32>(d0.x * l.y - d0.y * l.z, d0.x * l.z + d0.y * l.y);
    let pk = pw + vec2<f32>(wy, -wx) * (0.35 * f32(k));
    let ph = l.x * dot(d, pk);
    let aa = clamp(1.0 - fwidth(ph) / 1.2, 0.0, 1.0);
    let env_uv = p * (0.16 + 0.10 * f32(k)) - d * (t * (0.18 + 0.06 * f32(k))) + vec2<f32>(f32(k) * 11.7, f32(k) * 5.3);
    let env = mix(0.30, 1.45, vnoise(env_uv)) * mix(0.70, 1.30, gust);
    g += aa * l.w * s * env * cos(ph - op[k].x * t + op[k].y) * d;
    w_lost += l.w * l.w * 0.5 * s * s * (1.0 - aa * aa);
  }
  // Subtle non-periodic scrolling noise gradient so even grazing angles show organic broken ripples
  let nuv = p * 0.55 - d0 * (t * 0.28);
  let nuv2 = p * 1.15 + vec2<f32>(d0.y, -d0.x) * (t * 0.22) + vec2<f32>(7.4, 2.9);
  let aa_n = clamp(1.0 - fwidth(nuv.x) / 0.45, 0.0, 1.0);
  let aa_n2 = clamp(1.0 - fwidth(nuv2.x) / 0.45, 0.0, 1.0);
  let eps = 0.08;
  let ng1 = vec2<f32>(vnoise(nuv + vec2<f32>(eps, 0.0)) - vnoise(nuv - vec2<f32>(eps, 0.0)),
                      vnoise(nuv + vec2<f32>(0.0, eps)) - vnoise(nuv - vec2<f32>(0.0, eps))) * (0.5 / eps);
  let ng2 = vec2<f32>(vnoise(nuv2 + vec2<f32>(eps, 0.0)) - vnoise(nuv2 - vec2<f32>(eps, 0.0)),
                      vnoise(nuv2 + vec2<f32>(0.0, eps)) - vnoise(nuv2 - vec2<f32>(0.0, eps))) * (0.5 / eps);
  g += (ng1 * (0.28 * aa_n) + ng2 * (0.16 * aa_n2)) * s * mix(0.65, 1.35, gust);
  return g;
}
// ---------- Open sea (Renderer::set_sea): sum of waves on a mesh that follows the camera ----------
fn sea_mean(q: vec2<f32>) -> f32 {
  return fr.sea.mean.x + dot(fr.sea.mean.yz, q) - (fr.sea.curv.x * q.x * q.x + fr.sea.curv.y * q.x * q.y + fr.sea.curv.z * q.y * q.y);
}
// Surface height at offset q from the anchor on a mesh whose vertices are `cell` apart: waves with fewer than 5 vertices per length
// fade out down to 2.5 (the shading still has them), so they do not crawl as the mesh moves along
fn sea_height(q: vec2<f32>, cell: f32) -> f32 {
  var h = sea_mean(q);
  for (var i = 0u; i < u32(fr.sea.mean.w); i++) {
    let kx = fr.sea.waves[i][0]; let ky = fr.sea.waves[i][1];
    let f = 1.0 - smoothstep(vec4<f32>(1.257), vec4<f32>(2.513), sqrt(kx * kx + ky * ky) * cell);
    h += dot(f * fr.sea.waves[i][2], cos(kx * q.x + ky * q.y + fr.sea.waves[i][3]));
  }
  return h;
}
// Slope of the surface for shading. Waves shorter than about two pixels fade out and leave their slope variance in w_lost (rougher
// water). Written out group by group: a loop would cost a third more (bounds checks, loop guard)
fn sea_wave4(w: array<vec4<f32>, 4>, q: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>, reach: f32) -> vec2<f32> {
  let kx = w[0]; let ky = w[1];
  var a = w[2];
  let k2 = kx * kx + ky * ky;
  // `reach` bounds the phase step to the next pixels, so near water needs no fading
  if (max(max(k2.x, k2.y), max(k2.z, k2.w)) * reach * reach > 0.25) {
    let aa = clamp(1.25 - 0.5 * (abs(kx * dx.x + ky * dx.y) + abs(kx * dy.x + ky * dy.y)), vec4<f32>(0.0), vec4<f32>(1.0));
    w_lost += 0.5 * dot(a * a * (1.0 - aa * aa), k2);
    if (all(aa <= vec4<f32>(0.0))) { return vec2<f32>(0.0); }
    a *= aa;
  }
  let sn = a * sin(kx * q.x + ky * q.y + w[3]);
  return vec2<f32>(dot(sn, kx), dot(sn, ky));
}
fn sea_waves(q: vec2<f32>) -> vec2<f32> {
  let dx = dpdx(q); let dy = dpdy(q);
  let reach = length(dx) + length(dy);
  let n = fr.sea.mean.w;
  var s = vec2<f32>(0.0);
  if (n > 0.5) { s -= sea_wave4(fr.sea.waves[0], q, dx, dy, reach); }
  if (n > 1.5) { s -= sea_wave4(fr.sea.waves[1], q, dx, dy, reach); }
  if (n > 2.5) { s -= sea_wave4(fr.sea.waves[2], q, dx, dy, reach); }
  if (n > 3.5) { s -= sea_wave4(fr.sea.waves[3], q, dx, dy, reach); }
  if (n > 4.5) { s -= sea_wave4(fr.sea.waves[4], q, dx, dy, reach); }
  if (n > 5.5) { s -= sea_wave4(fr.sea.waves[5], q, dx, dy, reach); }
  if (n > 6.5) { s -= sea_wave4(fr.sea.waves[6], q, dx, dy, reach); }
  if (n > 7.5) { s -= sea_wave4(fr.sea.waves[7], q, dx, dy, reach); }
  return s;
}
// Short wind ripples: three layers of a tile of slopes (sea.rs ripples) that turn and drift against each other, with the slope variance `v`
// the wind leaves to them. What a pixel cannot show goes to w_lost. sea_soft = soft noise (fine, broad) for foam
var<private> sea_soft: vec2<f32>;
fn ripple_layer(uv: vec2<f32>) -> vec4<f32> {
  let t = textureSample(t_nrm, s_rep, uv);
  let g = (t.xy - 0.5) * 8.0;
  return vec4<f32>(g, max(t.z * 12.0 - dot(g, g), 0.0), t.w);
}
fn sea_ripples(p0: vec2<f32>, v: f32, dist: f32) -> vec2<f32> {
  let t = fr.water.x;
  // Broad samples (blurred by their mip level, long waves only) give gusts and push the tiles about by some decimetres: the spacing of the ripples changes from place to
  // place, and neither the repeat of a tile nor a grid shows
  let bs = textureSampleLevel(t_nrm, s_rep, p0 / 61.0 + vec2<f32>(0.011, 0.007) * t, 3.5);
  let bs2 = textureSampleLevel(t_nrm, s_rep, p0.yx / 23.0 - vec2<f32>(0.017, 0.013) * t, 3.5);
  let broad = bs.a;
  let p = p0 + (bs.xy - 0.5) * 1.5 + (bs2.xy - 0.5) * 0.5;
  let a = ripple_layer(p / 13.7 + vec2<f32>(0.081, 0.043) * t);
  let b = ripple_layer(vec2<f32>(0.7986 * p.x + 0.6018 * p.y, -0.6018 * p.x + 0.7986 * p.y) / 5.9 + vec2<f32>(-0.05, 0.16) * t);
  // The finest layer is gone long before its waves are (at 200 m they are a pixel or two wide)
  var c = vec4<f32>(0.0, 0.0, 1.0, 0.0);
  let near = 1.0 - smoothstep(80.0, 200.0, dist);
  if (near > 0.0) {
    c = ripple_layer(vec2<f32>(-0.4161 * p.x + 0.9093 * p.y, -0.9093 * p.x - 0.4161 * p.y) / 2.3 + vec2<f32>(0.21, -0.19) * t);
    c = vec4<f32>(c.xy * near, mix(1.0, c.z, near), 0.0);
  }
  sea_soft = vec2<f32>(b.a, (broad - 0.5) * 1.6 + 0.5);
  let gust = 0.25 + 0.9 * broad + 0.6 * bs2.a;
  w_lost = v / 3.0 * gust * gust * (a.z + b.z + c.z);
  // slopes back from the turned frames
  let g = a.xy + vec2<f32>(0.7986 * b.x - 0.6018 * b.y, 0.6018 * b.x + 0.7986 * b.y) + vec2<f32>(-0.4161 * c.x - 0.9093 * c.y, 0.9093 * c.x - 0.4161 * c.y);
  return g * sqrt(v / 3.0) * gust;
}
// Foam of waves washing up a shore at p0, whose pixel spans dx, dy: threads that close up into sheets as `thick` goes 0 to 1.
// b = sea_foam_broad, the soft broad layer. Three layers of the ripple tile, each turned and of its own size and pushed about by the broad one, so no grid
// and no repeat shows. A pixel wider than the threads gets their mean
fn sea_foam_broad(p: vec2<f32>) -> vec4<f32> {
  return textureSampleLevel(t_nrm, s_rep, vec2<f32>(0.9211 * p.x + 0.3894 * p.y, -0.3894 * p.x + 0.9211 * p.y) / 97.0 + vec2<f32>(0.004, -0.003) * fr.water.x, 2.0);
}
fn sea_foam(p0: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>, b: vec4<f32>, thick: f32) -> f32 {
  let t = fr.water.x;
  let p = p0 + (b.xy - 0.5) * 6.0;
  let r1 = mat2x2<f32>(0.8253, -0.5646, 0.5646, 0.8253); let r2 = mat2x2<f32>(-0.2675, 0.9636, -0.9636, -0.2675);
  let n1 = textureSampleGrad(t_nrm, s_rep, r1 * p / 8.9 + vec2<f32>(0.013, -0.009) * t, r1 * dx / 8.9, r1 * dy / 8.9).a;
  let n2 = textureSampleGrad(t_nrm, s_rep, r2 * p / 3.7 - vec2<f32>(0.021, 0.017) * t, r2 * dx / 3.7, r2 * dy / 3.7).a;
  let web = max(1.0 - smoothstep(0.02, 0.11, abs(n1 - 0.5)), 0.8 - 0.8 * smoothstep(0.02, 0.13, abs(n2 - 0.5)));
  let n = 0.6 * n1 + 0.4 * n2;
  let sheet = smoothstep(0.72 - 0.5 * thick, 0.9 - 0.5 * thick, n);
  let f = max(web * smoothstep(0.0, 0.5, thick) * 0.75, sheet);
  let wide = smoothstep(0.25, 1.0, max(length(dx), length(dy)));
  return mix(f, 0.15 + 0.6 * thick, wide);
}
// Holes in the sea (hulls, docks): x = 1 inside one, y = foam around them
fn sea_holes(q: vec2<f32>) -> vec2<f32> {
  var o = vec2<f32>(0.0);
  for (var i = 0u; i < u32(fr.sea.curv.w); i++) {
    let a = fr.sea.holes[i][0]; let b = fr.sea.holes[i][1];
    let d = q - a.xy;
    let e = abs(vec2<f32>(dot(d, a.zw), dot(d, vec2<f32>(-a.w, a.z)))) - b.xy;
    let sd = length(max(e, vec2<f32>(0.0))) + min(max(e.x, e.y), 0.0);
    if (sd < 0.0) { o.x = 1.0; }
    o.y = max(o.y, b.z * (1.0 - smoothstep(0.0, b.w, sd)));
  }
  return o;
}
// Whitecaps: patchy foam on the crests above the height that the given share of the surface exceeds; far away their mean
fn sea_caps(eta: f32, dist: f32) -> f32 {
  let share = fr.sea.anchor.z;
  if (share < 1e-4) { return 0.0; }
  let soft = smoothstep(vec2<f32>(0.1), vec2<f32>(0.9), sea_soft);
  let n = soft.y * (0.55 + 0.9 * soft.x);
  let z = fr.sea.anchor.w;
  let crest = smoothstep(z - 0.5, z + 0.4, eta * fr.sea.sigma.x + 1.2 * (n - 0.5));
  return clamp(mix(crest * smoothstep(0.25, 0.6, n) * 1.6, share * 1.5, smoothstep(250.0, 1100.0, dist)), 0.0, 1.0);
}
fn rip(p: vec2<f32>) -> vec2<f32> {
  // Pre-normalized ripple directions (dx, dy, freq) — avoids per-pixel normalize() in loop
  const W = array<vec3<f32>, 4>(
    vec3<f32>( 0.9701425,  0.2425356, 3.1),
    vec3<f32>( 0.3713907,  0.9284767, 4.7),
    vec3<f32>(-0.6585046,  0.7525767, 8.3),
    vec3<f32>( 0.8741573, -0.4856429, 13.0),
  );
  var g = vec2<f32>(0.0);
  for (var k = 0; k < 4; k++) {
    let d = W[k].xy;
    let ph = W[k].z * dot(d, p) + f32(k) * 1.7;
    let aa = clamp(1.0 - fwidth(ph) / 1.5, 0.0, 1.0);
    g += aa * cos(ph) * d * (0.55 / (1.0 + f32(k)));
  }
  return g;
}
fn fnoise(p: vec2<f32>) -> f32 { return 0.5 + 0.5 * sin(p.x * 2.3 + sin(p.y * 1.7)) * sin(p.y * 2.9 + sin(p.x * 1.3)); }
fn rh(c: vec2<f32>) -> f32 { return fract(sin(dot(c, vec2<f32>(127.1, 311.7))) * 43758.5453); }
// Welded wire mesh (Material::wire): coverage of the wires at world point p on a face with normal n (1 = wire, 0 = gap).
// Vertical wires run along the face's horizontal tangent, horizontal wires up world z. Past the pixel size the coverage
// blends to the mesh's average (1.6 x wire / pitch, a little denser than geometric to read like the web build's film)
fn wire_cover(p: vec3<f32>, nrm: vec3<f32>) -> f32 {
  if (mmode() > 0.5 || mat.wire.x <= 0.0) { return 1.0; }
  let n = normalize(nrm);
  let t = normalize(vec3<f32>(-n.y, n.x, 0.0) + vec3<f32>(1e-5, 0.0, 0.0));
  let u = dot(p, t);
  let v = p.z;
  let au = fwidth(u);
  let av = fwidth(v);
  let pu = mat.wire.x;
  let pv = mat.wire.y;
  let hw = mat.wire.z * 0.5;
  let lu = 1.0 - smoothstep(hw, hw + au, abs(fract(u / pu + 0.5) - 0.5) * pu);
  let lv = 1.0 - smoothstep(hw, hw + av, abs(fract(v / pv + 0.5) - 0.5) * pv);
  let a = max(mix(lu, min(1.0, mat.wire.z / pu * 1.6), smoothstep(pu * 0.3, pu * 0.9, au)),
              mix(lv, min(1.0, mat.wire.z / pv * 1.6), smoothstep(pv * 0.3, pv * 0.9, av)));
  return select(clamp(a, 0.0, 1.0), 0.0, abs(n.z) > 0.9);
}

// Curtain-wall panes (Material::panes): the normal of each pane tilts by a random angle up to `tilt` about both pane axes and
// bows by `bow` toward the pane edges (convex). Panes are laid out in world space on the surface: u along the wall (horizontal),
// v up it; near-horizontal surfaces use world X for u. Fades out where a pane spans less than about two pixels, so distant
// facades do not shimmer
fn pane_normal(n: vec3<f32>, p: vec3<f32>, size: vec2<f32>, tilt: f32, bow: f32) -> vec3<f32> {
  let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, -1.0, 0.0), abs(n.z) > 0.9);
  let t = normalize(cross(up, n));
  let b = cross(n, t);
  let q = vec2<f32>(dot(p, t), dot(p, b)) / max(size, vec2<f32>(1e-3));
  let k = 1.0 - smoothstep(0.25, 0.5, max(fwidth(q.x), fwidth(q.y)));
  let c = floor(q);
  let f = fract(q) * 2.0 - 1.0;
  let h = vec3<f32>(rh(c), rh(c + vec2<f32>(17.3, 5.1)), rh(c + vec2<f32>(3.7, 29.9))) * 2.0 - 1.0;
  let d = h.xy * tilt + f * bow * (0.8 + 0.2 * h.z);
  return normalize(n + (t * d.x + b * d.y) * k);
}
fn vnoise(p: vec2<f32>) -> f32 {
  let i = floor(p); var f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(rh(i), rh(i + vec2<f32>(1.0, 0.0)), f.x), mix(rh(i + vec2<f32>(0.0, 1.0)), rh(i + vec2<f32>(1.0, 1.0)), f.x), f.y);
}
// Screen-space reflection of the opaque scene copy (group 2) for a ray from p along unit R (upwards): rgb = scene colour at the
// hit or at the end of the ray (ssr_end), a = how much to trust it (0 = unknown). Steps are even in screen space, so a far shore costs the same as a near one;
// the step that goes behind the scene is refined by bisection, and rejected when the ray passed behind something nearer instead
// of meeting it (a vehicle between the camera and the shore)
// Reflection smear per screen height of ray length, and its largest half height (screen heights)
const SSR_SMEAR: f32 = 0.1;
const SSR_SMEAR_MAX: f32 = 0.035;
// Scene copy around uv, averaged over an ellipse of half height `rad` (screen heights): ripples smear a mirror image mostly
// up and down, and the average keeps leaf gaps and tree lines from flipping between leaf and sky every frame. Taps on objects
// much nearer than the reflected point (depth > dmax) are left out
fn ssr_smear(uv: vec2<f32>, rad: f32, dmax: f32, dim: vec2<f32>) -> vec3<f32> {
  var c = textureSampleLevel(t_scene, s_lin, uv, 0.0).rgb;
  var n = 1.0;
  let ax = vec2<f32>(0.35 * dim.y / dim.x, 1.0) * rad;
  for (var k = 0; k < 8; k++) {
    let f = f32(k) + 0.5;
    let u = uv + vec2<f32>(cos(f * 2.3999632), sin(f * 2.3999632)) * sqrt(f * 0.125) * ax;
    if (any(u < vec2<f32>(0.0)) || any(u > vec2<f32>(1.0))) { continue; }
    if (textureLoad(t_sdepth, min(vec2<i32>(u * dim), vec2<i32>(dim) - 1), 0) > dmax) { continue; }
    c += textureSampleLevel(t_scene, s_lin, u, 0.0).rgb;
    n += 1.0;
  }
  return c / n;
}
// Colour for a ray that met nothing on screen, from the picture at its end (a = start, b = way to the end, depth buffer space):
// open sky there is what the water mirrors; past the screen edge the edge colour carries on (forest stays forest) for
// as long as the ray points nearly the way the edge pixel looks. a = 0 when unknown, as for a ray going up from water at height z that ends
// on something below that height (the bed, as the picture holds no water)
fn ssr_end(z: f32, a: vec3<f32>, b: vec3<f32>, R: vec3<f32>, za: f32, dim: vec2<f32>) -> vec4<f32> {
  let q = a + b;
  let uv = clamp(q.xy * vec2<f32>(0.5, -0.5) + 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
  let dirh = fr.inv_vp * vec4<f32>(q.xy, 1.0, 1.0);
  let k = smoothstep(0.96, 0.995, dot(normalize(dirh.xyz / dirh.w), R));
  // something much nearer than the ray covers its end
  let dmax = za + 2.0 * (q.z - za) + 1e-5;
  let ds = textureLoad(t_sdepth, min(vec2<i32>(uv * dim), vec2<i32>(dim) - 1), 0);
  if (k <= 0.0 || ds > dmax) { return vec4<f32>(0.0); }
  if (R.z > 0.0 && ds > 0.0) {
    let v = dirh.xyz / dirh.w;
    let m = transpose(fr.view_proj);
    let w = (m[2].w - za * m[3].w) / max(ds - za, 1e-9);
    if (fr.cam.z + v.z * w / dot(v, fr.cam_fwd.xyz) < z - 0.05) { return vec4<f32>(0.0); }
  }
  return vec4<f32>(ssr_smear(uv, min(0.5 * length(b.xy) * SSR_SMEAR, SSR_SMEAR_MAX), dmax, dim), k);
}
// Result of ssr_march: state 0 = no ray, 1 = missed (ends at a + b), 2 = hit at q, whose depth in the picture is dh; za as in the depth formula
struct SsrHit { state: u32, a: vec3<f32>, b: vec3<f32>, q: vec3<f32>, dh: f32, za: f32 };
// Follows the ray from p along R through the depth picture (group 2) taken with camera `vp`. n = normal of the surface the ray starts on when that
// surface is in the picture itself (else 0): the ray then never hits it, and may start behind something that has moved away since
fn ssr_march(p: vec3<f32>, R: vec3<f32>, steps: u32, vp: mat4x4<f32>, n: vec3<f32>) -> SsrHit {
  var o: SsrHit;
  let c0 = vp * vec4<f32>(p, 1.0);
  let d = vp * vec4<f32>(R, 0.0);
  var t = 4000.0;
  if (d.w < 0.0) { t = min(t, (c0.w - 0.1) / -d.w); }
  if (t <= 0.0 || c0.w <= 0.1) { return o; }
  let c1 = c0 + d * t;
  let a = c0.xyz / c0.w;
  var b = c1.xyz / c1.w - a;
  // stop at the screen edge
  let e = (sign(b.xy) - a.xy) / select(b.xy, vec2<f32>(1e-6), abs(b.xy) < vec2<f32>(1e-6));
  b *= clamp(min(select(1.0, e.x, abs(b.x) > 1e-6), select(1.0, e.y, abs(b.y) > 1e-6)), 0.0, 1.0);
  // view distance from depth: w = zb / (depth - za), from the projection's own rows
  let m = transpose(vp);
  let za = dot(m[2].xyz, m[3].xyz);
  let zb = m[2].w - za * m[3].w;
  let dim = vec2<f32>(textureDimensions(t_sdepth));
  let hi_px = vec2<i32>(dim) - vec2<i32>(1);
  o.state = 1u; o.a = a; o.b = b; o.za = za;
  let inv = 1.0 / f32(steps);
  var s0 = 0.0;
  var front = true;
  // Depth of the start surface over the screen (a plane is linear there), raised by what a pixel and a half and rounding make: only
  // things nearer than that are something else
  let own = dot(n, n) > 0.5;
  var g = vec2<f32>(0.0);
  var lift = 0.0;
  if (own) {
    let l = 0.02 * c0.w;
    let t1 = normalize(cross(n, select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) > 0.9)));
    let u1 = c0 + vp * vec4<f32>(t1 * l, 0.0);
    let u2 = c0 + vp * vec4<f32>(cross(n, t1) * l, 0.0);
    let e1 = u1.xyz / u1.w - a;
    let e2 = u2.xyz / u2.w - a;
    let det = e1.x * e2.y - e1.y * e2.x;
    if (abs(det) < 1e-12) { o.state = 0u; return o; }
    g = vec2<f32>(e1.z * e2.y - e2.z * e1.y, e2.z * e1.x - e1.z * e2.x) / det;
    lift = 3.0 * (abs(g.x) / dim.x + abs(g.y) / dim.y) + 0.003 * a.z;
    let ds = textureLoad(t_sdepth, clamp(vec2<i32>((a.xy * vec2<f32>(0.5, -0.5) + 0.5) * dim), vec2<i32>(0), hi_px), 0);
    front = ds <= a.z + 2.0 * lift + 0.02 * a.z;
  }
  for (var k = 1u; k <= steps; k++) {
    let s1 = f32(k) * inv;
    let q = a + b * s1;
    let ds = textureLoad(t_sdepth, clamp(vec2<i32>((q.xy * vec2<f32>(0.5, -0.5) + 0.5) * dim), vec2<i32>(0), hi_px), 0);
    let behind = ds > q.z && (!own || ds > a.z + dot(g, q.xy - a.xy) + lift);
    if (behind) {
      var lo = s0;
      var hi = s1;
      var dh = ds;
      // Already behind at the last step (it was hidden by something nearer): no crossing to refine, only test how far behind
      for (var j = 0; j < 5 && front; j++) {
        let mid = 0.5 * (lo + hi);
        let qm = a + b * mid;
        let dm = textureLoad(t_sdepth, clamp(vec2<i32>((qm.xy * vec2<f32>(0.5, -0.5) + 0.5) * dim), vec2<i32>(0), hi_px), 0);
        if (dm > qm.z && (!own || dm > a.z + dot(g, qm.xy - a.xy) + lift)) { hi = mid; dh = dm; } else { lo = mid; }
      }
      let qh = a + b * hi;
      let wr = zb / max(qh.z - za, 1e-9);
      let wl = zb / max(a.z + b.z * lo - za, 1e-9);
      let ws = zb / max(dh - za, 1e-9);
      if (wr - ws < 0.3 + select(0.1, 0.01, front) * wr + select(1.5 * abs(wr - wl), min(1.5 * abs(wr - wl), 0.03 * wr) * f32(front), own)) {
        o.state = 2u; o.q = qh; o.dh = dh;
        return o;
      }
    }
    front = !behind;
    s0 = s1;
  }
  return o;
}
// Fade for rays coming back at the camera (it sees the far side of what they hit)
fn ssr_back(R: vec3<f32>) -> f32 { return 1.0 - smoothstep(0.3, 0.8, -dot(R, fr.cam_fwd.xyz)); }
fn water_ssr(p: vec3<f32>, R: vec3<f32>, steps: u32) -> vec4<f32> {
  let h = ssr_march(p, R, steps, fr.view_proj, vec3<f32>(0.0));
  if (h.state == 0u) { return vec4<f32>(0.0); }
  let dim = vec2<f32>(textureDimensions(t_sdepth));
  if (h.state == 1u) { return ssr_end(p.z, h.a, h.b, R, h.za, dim); }
  let rad = min(0.5 * length(h.q.xy - h.a.xy) * SSR_SMEAR, SSR_SMEAR_MAX);
  return vec4<f32>(ssr_smear(h.q.xy * vec2<f32>(0.5, -0.5) + 0.5, rad, h.za + 2.0 * (h.dh - h.za), dim), ssr_back(R));
}
// Roughness up to which glossy surfaces follow rays on screen, and from which they no longer do (blurrier than the picture can be smeared)
const SSR_ROUGH: vec2<f32> = vec2<f32>(0.3, 0.5);
// Glossy opaque surfaces (wet or polished floors, glass): the scene copy still holds the previous frame while opaque parts are drawn, so the
// ray is followed with that frame's camera. rgb = its colour there, a = trust; a misses, fading toward the screen edge, goes to the probes
fn glossy_ssr(p: vec3<f32>, R: vec3<f32>, rough: f32) -> vec4<f32> {
  if (fr.hist.x < 0.5 || rough >= SSR_ROUGH.y) { return vec4<f32>(0.0); }
  let back = ssr_back(R);
  if (back <= 0.0) { return vec4<f32>(0.0); }
  // the normal that mirrors the view into R
  let n = normalize(R + normalize(fr.cam.xyz - p));
  let h = ssr_march(p, R, u32(fr.hist.x), fr.hist_vp, n);
  if (h.state != 2u) { return vec4<f32>(0.0); }
  let dim = vec2<f32>(textureDimensions(t_sdepth));
  let e = 1.0 - abs(h.q.xy);
  let edge = smoothstep(0.0, 0.12, min(e.x, e.y));
  let rad = min(0.5 * length(h.q.xy - h.a.xy) * rough * rough, 0.04);
  let c = ssr_smear(h.q.xy * vec2<f32>(0.5, -0.5) + 0.5, rad, h.za + 2.0 * (h.dh - h.za), dim);
  return vec4<f32>(c, back * edge * (1.0 - smoothstep(SSR_ROUGH.x, SSR_ROUGH.y, rough)));
}
// Light mirrored by the surface from below (water to air, unpolarized), c = cosine of the angle to the normal; 1 beyond the critical angle
fn fresnel_below(c: f32) -> f32 {
  let s2 = 1.777 * (1.0 - c * c);
  if (s2 >= 1.0) { return 1.0; }
  let ct = sqrt(1.0 - s2);
  let rs = (1.333 * c - ct) / (1.333 * c + ct);
  let rp = (c - 1.333 * ct) / (c + 1.333 * ct);
  return 0.5 * (rs * rs + rp * rp);
}
// The surface from below: the world above bent into Snell's window (97 degrees wide), the mirrored deep around it.
// n = its normal (up), v = slope variance of the waves too small to see
fn water_below(p: vec3<f32>, n: vec3<f32>, v: f32, foam: f32) -> vec3<f32> {
  let I = normalize(p - fr.cam.xyz);
  let c = max(dot(I, n), 0.01);
  // Unseen waves blur the rim of the window
  let w = 0.8 * sqrt(v);
  let F = 0.5 * (fresnel_below(max(c - w, 0.0)) + fresnel_below(min(c + w, 1.0)));
  let steps = u32(fr.shadow_px2.w);
  let has_copy = textureDimensions(t_sdepth).x > 1u;
  var o = vec3<f32>(0.0);
  if (F < 0.999) {
    let ct = sqrt(max(1.0 - 1.777 * (1.0 - c * c), 0.0));
    var t = normalize(I * 1.333 + n * (ct - 1.333 * c));
    t = normalize(vec3<f32>(t.xy, max(t.z, 0.01)));
    var sky = sky_at(t, 0.0);
    // The sun, spread over the slopes of the waves too small to see (a slope turns the bent ray by a third of it)
    let sv = 0.111 * v + 2e-4;
    let a = max(1.0 - dot(t, fr.sun_dir.xyz), 0.0);
    sky += fr.sun_col.rgb * fr.sun_disc.w * min(exp(-a / sv) / (6.2832 * sv), 40.0);
    if (steps > 0u && has_copy) { let h = water_ssr(p, t, steps); sky = mix(sky, h.rgb, h.a); }
    o = sky * (1.0 - F);
  }
  let r = reflect(I, n);
  var deep = under_glow(normalize(vec3<f32>(r.xy, min(r.z, -0.02))), 0.0, 1e4);
  if (steps > 0u && has_copy) { let h = water_ssr(p, r, steps); deep = mix(deep, h.rgb, h.a); }
  o += deep * F;
  // Foam from below: a bright veil that lets some light through
  let lit = (fr.sun_col.rgb * max(fr.sun_dir.z, 0.0) + fr.hemi_sky.rgb) * 0.31830988618;
  o = mix(o, lit * 0.45, 0.7 * clamp(foam, 0.0, 1.0));
  return under_mix(o, p);
}
fn water(i: VOut, ff: bool) -> vec4<f32> {
  let kind = mat.extra.z;
  let p = i.wpos.xy;
  let depth = i.col.x;
  let flow = i.col.yz;
  let sp = length(flow);
  var nW: vec3<f32>;
  var cap = 0.0;
  let dist = distance(fr.cam.xyz, i.wpos);
  var foam = 0.0; // of the open sea
  if (is_sea()) {
    let q = p - fr.sea.anchor.xy;
    let h = sea_holes(q);
    let r = sea_ripples(p, fr.sea.sigma.y, dist); // starts w_lost
    let s = sea_waves(q);
    if (h.x > 0.5) { discard; }
    nW = normalize(vec3<f32>(-s - r, 1.0));
    cap = fr.sea.sigma.z;
    foam = max(sea_caps(i.wpos.z - sea_mean(q), dist), h.y * (0.35 + 0.65 * smoothstep(0.35, 0.65, sea_soft.x)));
  } else if (kind > 1.5 && kind < 2.5) {
    let T = 1.6; let t = fr.water2.y;
    let p0 = fract(t / T); let p1 = fract(t / T + 0.5);
    let g = mix(rip(p - flow * p0 * T), rip(p - flow * p1 * T + 0.37), abs(1.0 - 2.0 * p0));
    let slope = 0.04 + 0.06 * min(sp, 3.0) + 0.08 * (1.0 - smoothstep(0.1, 0.8, depth));
    nW = normalize(vec3<f32>(-g.x * slope, -g.y * slope, 1.0));
    w_lost = 0.0;
  } else {
    let g = lake_g(p);
    nW = normalize(vec3<f32>(-g.x, -g.y, 1.0));
    cap = fr.water2.x * smoothstep(100.0, 600.0, dist);
  }
  if (!ff && under()) { return vec4<f32>(water_below(i.wpos, nW, w_lost + cap, foam), 1.0); }
  let V = normalize(fr.cam.xyz - i.wpos);
  let ndv = max(dot(nW, V), 1e-4);
  var fres = 0.02 + 0.98 * pow(1.0 - ndv, 5.0);
  if (is_sea()) {
    // Mean reflectance of the waves too small to see (Bruneton et al. 2010): seen at a grazing angle, rough water turns its near faces up
    let sv = sqrt(w_lost + cap);
    fres = 0.02 + 0.98 * pow(1.0 - ndv, 5.0 * exp(-2.69 * sv)) / (1.0 + 22.7 * pow(sv, 1.5));
  }
  // Depth-delta contact foam, soft edge & Beer-Lambert underwater absorption when scene_copy is active
  let uv_sc = clamp(i.clip.xy * fr.water2.zw, vec2<f32>(0.0), vec2<f32>(1.0));
  let sdim = textureDimensions(t_sdepth);
  let has_copy = sdim.x > 1u && sdim.y > 1u && ff;
  var contact_h = depth;
  var dz_view = depth;
  var bg_col = vec3<f32>(0.0);
  var has_bg = false;
  var bed = 1.0; // how level the ground behind the surface lies
  var bed_slope = 0.05; // its rise over run
  if (has_copy) {
    let px = clamp(vec2<i32>(uv_sc * vec2<f32>(sdim)), vec2<i32>(0), vec2<i32>(sdim) - vec2<i32>(1));
    let d_bg = textureLoad(t_sdepth, px, 0);
    if (d_bg > 1e-6) {
      let ndc_bg = vec2<f32>(uv_sc.x * 2.0 - 1.0, 1.0 - uv_sc.y * 2.0);
      let bg_q = fr.inv_vp * vec4<f32>(ndc_bg, d_bg, 1.0);
      let bg_rel = bg_q.xyz / max(bg_q.w, 1e-6);
      if (is_sea()) { let bn = cross(dpdx(bg_rel), dpdy(bg_rel)); bed = smoothstep(0.55, 0.85, abs(bn.z) / max(length(bn), 1e-9)); bed_slope = length(bn.xy) / max(abs(bn.z), 1e-9); }
      let w_rel = i.wpos - fr.cam.xyz;
      dz_view = max(length(bg_rel) - length(w_rel), 0.0);
      let dh_vert = max(w_rel.z - bg_rel.z, 0.0);
      contact_h = min(depth, dh_vert);
    }
    let refr_scale = 0.016 * smoothstep(0.0, 0.35, contact_h);
    let uv_refr = clamp(uv_sc + nW.xy * refr_scale, vec2<f32>(0.001), vec2<f32>(0.999));
    let px_refr = clamp(vec2<i32>(uv_refr * vec2<f32>(sdim)), vec2<i32>(0), vec2<i32>(sdim) - vec2<i32>(1));
    let d_refr = textureLoad(t_sdepth, px_refr, 0);
    let uv_use = select(uv_sc, uv_refr, d_refr < i.clip.z);
    bg_col = textureSampleLevel(t_scene, s_lin, uv_use, 0.0).rgb;
    has_bg = true;
  }
  // base: shallow water color where shallow (light from underwater soil and sand)
  let base = mix(mat.imp.rgb, mat.base.rgb, select(smoothstep(0.0, 2.0, contact_h), 1.0 - bed * (1.0 - smoothstep(0.0, 8.0, contact_h)), is_sea()));
  let Ls = fr.sun_dir.xyz;
  let H = normalize(Ls + V);
  let ndl = max(dot(nW, Ls), 0.0);
  let a2 = spec_aa_a2(nW, 0.07 * 0.07 * 0.07 * 0.07 + w_lost + cap);
  let sh = select(1.0, shadow_at(i.wpos, vec3<f32>(0.0, 0.0, 1.0)), ndl > 0.0);
  let hemi = mix(fr.hemi_gnd.rgb, fr.hemi_sky.rgb, nW.z * 0.5 + 0.5);
  // Single cluster lookup + single shadow tap for both diffuse and GGX specular dynamic lights
  let dl = dyn_lights_core(nW, V, i.wpos, vec3<f32>(0.02), a2, ndv, true, ff);
  var c = base * (fr.sun_col.rgb * ndl * sh + hemi + dl.diff) * 0.31830988618;
  // Beer-Lambert shallow underwater transmission (reveals seabed, rocks & submerged pier pilings)
  if (has_bg) {
    let sigma = vec3<f32>(1.35, 0.72, 0.55) * (0.75 + 1.5 * mat.imp.w);
    let trans = exp(-sigma * min(dz_view, 6.0));
    c = bg_col * trans + c * (vec3<f32>(1.0) - trans);
  }
  // sun glint GGX (same formula as standard PBR: α² = 0.07⁴ + removed wave variance + far capillary ripple variance)
  if (ndl > 0.0 && ff) { c += fr.sun_col.rgb * (ndl * sh) * ggx_brdf(nW, V, Ls, vec3<f32>(0.02), a2, ndv, ndl); }
  if (ff) { c += dl.spec; }
  // Reflection: the planar picture where this water lies in its plane (the farther the camera from the water, the less a height error
  // shows), else screen-space, else the sky colour
  let rW = reflect(-V, nW);
  var refl_col = mix(fr.horizon.rgb, fr.zenith.rgb, pow(clamp(rW.z, 0.0, 1.0), 0.5));
  let w_off = abs(dot(i.wpos, fr.water_plane.xyz) - fr.water_plane.w);
  let w_tol = clamp(0.15 * (dot(fr.cam.xyz, fr.water_plane.xyz) - fr.water_plane.w), 0.05, 1.0);
  let mirror = select(0.0, 1.0 - smoothstep(0.6, 1.0, w_off / w_tol), ff && !is_sea() && textureDimensions(t_refl).x > 1u);
  let ssr = u32(fr.shadow_px2.w);
  if (ssr > 0u && has_copy && mirror < 1.0) {
    let k = smoothstep(0.022, 0.05, fres); // looking down, the reflection is too weak to see: skip the trace
    if (k > 0.0) {
      // A fifth of the ripple slope: one ray per pixel cannot blur over the ripples, and the full slope tears the image apart
      let r = reflect(-V, normalize(vec3<f32>(nW.xy * 0.2, nW.z)));
      let h = water_ssr(i.wpos, normalize(vec3<f32>(r.xy, max(r.z, 0.02))), ssr);
      refl_col = mix(refl_col, h.rgb, h.a * k);
    }
  }
  if (mirror > 0.0) {
    let r_fade = smoothstep(0.0, 0.35, contact_h);
    let dist_k = mix(1.0, 0.55, smoothstep(15.0, 120.0, dist));
    let w_uv = nW.xy * (0.24 * r_fade * dist_k);
    // Where this point of the water lies in the mirrored picture (which may be one frame old)
    let rq = fr.refl_vp * vec4<f32>(i.wpos, 1.0);
    let base_uv = rq.xy / rq.w * vec2<f32>(0.5, -0.5) + 0.5 + w_uv;
    // Subtle 3-tap shimmer blur along the world's up on screen, so reflections read as rippling water instead of a flat mirror
    let up_s = fr.refl_vp[2].xy * vec2<f32>(1.0, -1.0);
    let blur = up_s / max(length(up_s), 1e-3) * ((0.0022 + 0.06 * length(nW.xy)) * r_fade);
    let r0 = textureSampleLevel(t_refl, s_lin, clamp(base_uv, vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).rgb;
    let r1 = textureSampleLevel(t_refl, s_lin, clamp(base_uv + blur, vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).rgb;
    let r2 = textureSampleLevel(t_refl, s_lin, clamp(base_uv - blur, vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).rgb;
    refl_col = mix(refl_col, r0 * 0.5 + (r1 + r2) * 0.25, mirror);
  }
  c = mix(c, refl_col, fres);
  var a: f32;
  if (kind > 1.5 && kind < 2.5) {
    let t = fr.water2.y;
    var f = i.col.w * smoothstep(0.2, 0.6, fnoise((p - flow * t) * 1.6) * 0.6 + fnoise((p - flow * t * 1.3) * 3.7) * 0.5);
    f = max(f, i.col.w * i.col.w * 0.75);
    var fd = vec2<f32>(1.0, 0.0);
    if (sp > 1e-3) { fd = flow / sp; }
    let fp = vec2<f32>(dot(p, fd), dot(p, vec2<f32>(-fd.y, fd.x)));
    let streak = smoothstep(0.6, 0.92, vnoise(vec2<f32>(fp.y * 1.8, (fp.x - sp * t) * 0.07)) * 0.75 + vnoise(vec2<f32>(fp.y * 5.0, (fp.x - sp * t) * 0.2)) * 0.25) * smoothstep(0.4, 1.5, sp) * (0.3 + 0.7 * i.col.w);
    f = clamp(max(f, streak * 0.45), 0.0, 1.0);
    c = mix(c, vec3<f32>(0.93) * (fr.sun_col.rgb * max(Ls.z, 0.0) + fr.hemi_sky.rgb + dyn_lights_r(vec3<f32>(0.0, 0.0, 1.0), i.wpos, true)) * 0.31830988618 * 1.4, f);
    let body = 1.0 - exp(-max(contact_h, 0.0) * (0.4 + 2.5 * mat.imp.w));
    a = smoothstep(0.0, 0.08, contact_h) * max(max(body, fres), f);
  } else {
    // capillary ripple sparkle on near water (points flickering per screen cell, within the sun glint distribution)
    let fade = smoothstep(120.0, 400.0, dist) * (1.0 - smoothstep(5000.0, 10000.0, dist));
    let sv = w_lost + fr.water2.x;
    if (fade > 0.0 && Ls.z > 0.0 && sv > 1e-6 && ff) {
      let sh_h = H.xy / max(H.z, 0.05);
      let pf_s = exp(-0.5 * dot(sh_h, sh_h) / sv);
      let cs = exp2(ceil(log2(max(length(fwidth(p)) * 0.75, 0.25))));
      let cid = floor(p / cs);
      let h0 = fract(sin(dot(cid, vec2<f32>(12.9898, 78.233))) * 43758.5453);
      let tk = floor(fr.water.x * 6.0 + h0 * 17.0);
      let h1 = fract(sin(dot(cid + tk * vec2<f32>(3.17, 1.93), vec2<f32>(39.346, 11.135))) * 43758.5453);
      // From high above a cell holds so many facets that they average out, and the smooth glint above already has their mean
      let few = 1.0 - smoothstep(200.0, 1000.0, fr.cam.z - i.wpos.z);
      // Cells of the open sea reach the horizon, where they are long streaks
      let steep = select(1.0, smoothstep(0.04, 0.2, V.z) * 0.5, is_sea());
      c += fr.sun_col.rgb * 2.5 * step(1.0 - 0.25 * pf_s, h1) * fade * few * steep;
    }
    var contact_foam = 0.0;
    let foam_dx = dpdx(p); let foam_dy = dpdy(p);
    if (has_bg && contact_h < select(0.42, 1.2, is_sea())) {
      let ft = fr.water.x;
      let fp = p * 3.4 + nW.xy * 1.6;
      let fn0 = vnoise(fp + vec2<f32>(ft * 0.32, -ft * 0.24));
      let fn1 = vnoise(fp * 2.5 - vec2<f32>(ft * 0.48, ft * 0.30));
      let fmask = fn0 * 0.62 + fn1 * 0.38;
      let lacy = smoothstep(0.26, 0.74, fmask);
      // Delicate lacy foam collar right at water-piling/rock/shore contact (< 0.06 m) + soft lapping ripples (< 0.36 m)
      let rim = (1.0 - smoothstep(0.005, 0.065, contact_h)) * (0.28 + 0.72 * lacy);
      let lap = (1.0 - smoothstep(0.03, 0.36, contact_h)) * smoothstep(0.46, 0.78, fmask + 0.18 * sin(contact_h * 18.0 - ft * 2.1));
      contact_foam = clamp(max(rim * 0.80, lap * 0.65) * smoothstep(0.0, 0.008, contact_h), 0.0, 0.72);
      if (is_sea()) {
        // Waves washing up: a wider band whose edge follows the noise and runs in and out
        // The band is as deep as the bed falls in 25 m, so on a tidal flat it stays at the water's edge
        var shore = 0.0;
        let edge = 1.0 - contact_h / clamp(bed_slope * 25.0, 0.12, 1.2);
        if (edge > 0.0) {
          let broad = sea_foam_broad(p);
          let run = 0.5 + 0.5 * sin(edge * 5.0 + ft * 1.3 + 9.0 * broad.a);
          let f = sea_foam(p, foam_dx, foam_dy, broad, clamp(edge * (0.55 + 0.6 * run), 0.0, 1.0));
          shore = 0.85 * bed * f * smoothstep(0.0, 0.25, edge) * smoothstep(0.0, 0.03, contact_h);
        }
        // The thin collar stays on hulls and piles; its noise lies on a grid that would show on a wide shallow
        contact_foam = max(contact_foam * 0.8 * (1.0 - bed), shore);
      }
      let foam_col = vec3<f32>(0.86, 0.89, 0.92) * (fr.sun_col.rgb * max(Ls.z, 0.0) * sh + fr.hemi_sky.rgb + dl.diff) * 0.31830988618 * 0.95;
      c = mix(c, foam_col, contact_foam);
    }
    if (foam > 0.0) {
      let k = 0.8 * clamp(foam, 0.0, 1.0) * smoothstep(0.0, 0.3, contact_h);
      c = mix(c, vec3<f32>(0.86, 0.89, 0.92) * (fr.sun_col.rgb * max(Ls.z, 0.0) * sh + fr.hemi_sky.rgb + dl.diff) * 0.31830988618 * 0.95, k);
    }
    let body = 1.0 - exp(-max(contact_h, 0.0) * (0.5 + 2.5 * mat.imp.w));
    if (has_bg) {
      a = max(smoothstep(0.0, 0.08, contact_h), contact_foam * 0.85);
    } else {
      a = smoothstep(0.0, 0.15, depth) * max(body, fres);
    }
  }
  if (!ff) { c = vec3<f32>(0.05, 0.12, 0.10) * 0.55; a = smoothstep(0.0, 0.15, depth); }
  return vec4<f32>(fog_mix(c, i.wpos), a);
}
