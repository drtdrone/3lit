// Post-processing shaders:
// 1. MSAA 4x depth resolve (reverse-Z max depth) so set_scene_copy(true) works with MSAA enabled.
// 2. HDR bloom extract + separable Gaussian blur (quarter-res ping-pong).
// 3. Final composite: bloom add, exposure, tone mapping (None / Reinhard / ACES / AgX), and optional FXAA.

struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_full(@builtin(vertex_index) k: u32) -> VOut {
  let q = vec2<f32>(f32((k << 1u) & 2u), f32(k & 2u));
  var o: VOut;
  o.pos = vec4<f32>(q * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2<f32>(q.x, 1.0 - q.y);
  return o;
}

// --- MSAA 4x depth resolve (group 0 binding 0 = texture_depth_multisampled_2d) ---
@group(0) @binding(0) var t_ms_depth: texture_depth_multisampled_2d;

@fragment
fn fs_depth_resolve(i: VOut) -> @builtin(frag_depth) f32 {
  let px = vec2<i32>(i.pos.xy);
  let d0 = textureLoad(t_ms_depth, px, 0);
  let d1 = textureLoad(t_ms_depth, px, 1);
  let d2 = textureLoad(t_ms_depth, px, 2);
  let d3 = textureLoad(t_ms_depth, px, 3);
  // Reverse-Z: larger depth is nearer; max preserves the nearest opaque surface without background bleed.
  return max(max(d0, d1), max(d2, d3));
}

// --- Half-resolution scene copy downsample (color + reverse-Z depth in one pass) ---
@group(0) @binding(0) var t_hc_col: texture_2d<f32>;
@group(0) @binding(1) var s_hc_lin: sampler;
@group(0) @binding(2) var t_hc_dep: texture_depth_2d;

struct HalfCopyOut {
  @location(0) col: vec4<f32>,
  @builtin(frag_depth) dep: f32,
};

@fragment
fn fs_half_copy(i: VOut) -> HalfCopyOut {
  let col = textureSampleLevel(t_hc_col, s_hc_lin, i.uv, 0.0);
  let dim = vec2<i32>(textureDimensions(t_hc_dep));
  let p = min(vec2<i32>(i.pos.xy) * 2, dim - vec2<i32>(1));
  let p1 = min(p + vec2<i32>(1, 0), dim - vec2<i32>(1));
  let p2 = min(p + vec2<i32>(0, 1), dim - vec2<i32>(1));
  let p3 = min(p + vec2<i32>(1, 1), dim - vec2<i32>(1));
  let d = max(
    max(textureLoad(t_hc_dep, p, 0), textureLoad(t_hc_dep, p1, 0)),
    max(textureLoad(t_hc_dep, p2, 0), textureLoad(t_hc_dep, p3, 0)),
  );
  return HalfCopyOut(col, d);
}

// --- Post-processing uniforms & textures ---
struct PostU {
  p0: vec4<f32>, // (exposure, bloom_strength, bloom_threshold, tone_map: 0 none, 1 reinhard, 2 aces, 3 agx)
  p1: vec4<f32>, // (fxaa_on, inv_w, inv_h, blur_dir_x)
  p2: vec4<f32>, // (blur_dir_y, 0, 0, 0)
};

@group(0) @binding(0) var t_src: texture_2d<f32>;
@group(0) @binding(1) var s_lin: sampler;
@group(0) @binding(2) var t_bloom: texture_2d<f32>;
@group(0) @binding(3) var<uniform> pu: PostU;

fn luma(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn bloom_tap(uv: vec2<f32>, thresh: f32) -> vec3<f32> {
  let c = max(textureSampleLevel(t_src, s_lin, uv, 0.0).rgb, vec3<f32>(0.0));
  let br = max(c.r, max(c.g, c.b));
  let soft = clamp((br - thresh + 0.25) / 0.5, 0.0, 1.0);
  let contrib = max(br - thresh, 0.0) + soft * soft * 0.125;
  return c * (contrib / max(br, 1e-4));
}

fn karis_group(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
  let avg = (a + b + c + d) * 0.25;
  return avg / (1.0 + luma(avg));
}

@fragment
fn fs_bloom_extract(i: VOut) -> @location(0) vec4<f32> {
  // 13-tap overlapping CoD:AW (Jimenez 2014) tent downsample with Karis luminance weighting:
  // overlaps neighboring quarter-res footprints so small/thin lights never pulse across 4x4 boundaries.
  let tx = vec2<f32>(1.0) / vec2<f32>(textureDimensions(t_src));
  let thresh = pu.p0.z;
  let uv = i.uv;
  let a = bloom_tap(uv + vec2<f32>(-2.0 * tx.x, -2.0 * tx.y), thresh);
  let b = bloom_tap(uv + vec2<f32>(       0.0,  -2.0 * tx.y), thresh);
  let c = bloom_tap(uv + vec2<f32>( 2.0 * tx.x, -2.0 * tx.y), thresh);
  let d = bloom_tap(uv + vec2<f32>(-2.0 * tx.x,         0.0), thresh);
  let e = bloom_tap(uv,                                       thresh);
  let f = bloom_tap(uv + vec2<f32>( 2.0 * tx.x,         0.0), thresh);
  let g = bloom_tap(uv + vec2<f32>(-2.0 * tx.x,  2.0 * tx.y), thresh);
  let h = bloom_tap(uv + vec2<f32>(       0.0,   2.0 * tx.y), thresh);
  let k = bloom_tap(uv + vec2<f32>( 2.0 * tx.x,  2.0 * tx.y), thresh);
  let j = bloom_tap(uv + vec2<f32>(-tx.x, -tx.y), thresh);
  let l = bloom_tap(uv + vec2<f32>( tx.x, -tx.y), thresh);
  let m = bloom_tap(uv + vec2<f32>(-tx.x,  tx.y), thresh);
  let n = bloom_tap(uv + vec2<f32>( tx.x,  tx.y), thresh);

  let g0 = karis_group(j, l, m, n);
  let g1 = karis_group(a, b, d, e);
  let g2 = karis_group(b, c, e, f);
  let g3 = karis_group(d, e, g, h);
  let g4 = karis_group(e, f, h, k);
  let out_c = g0 * 0.5 + (g1 + g2 + g3 + g4) * 0.125;
  return vec4<f32>(out_c, 1.0);
}

@fragment
fn fs_bloom_blur(i: VOut) -> @location(0) vec4<f32> {
  let dir = vec2<f32>(pu.p1.w, pu.p2.x) * vec2<f32>(pu.p1.y, pu.p1.z);
  var acc = textureSampleLevel(t_src, s_lin, i.uv, 0.0).rgb * 0.227027;
  acc += (textureSampleLevel(t_src, s_lin, i.uv + dir * 1.384615, 0.0).rgb + textureSampleLevel(t_src, s_lin, i.uv - dir * 1.384615, 0.0).rgb) * 0.316216;
  acc += (textureSampleLevel(t_src, s_lin, i.uv + dir * 3.230769, 0.0).rgb + textureSampleLevel(t_src, s_lin, i.uv - dir * 3.230769, 0.0).rgb) * 0.070270;
  return vec4<f32>(acc, 1.0);
}

fn tonemap(x: vec3<f32>, mode: f32) -> vec3<f32> {
  let c = max(x, vec3<f32>(0.0));
  if (mode < 0.5) { return c; }
  if (mode < 1.5) {
    // Reinhard
    return c / (vec3<f32>(1.0) + c);
  }
  if (mode < 2.5) {
    // ACES Filmic (Narkowicz)
    return clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
  }
  // AgX-inspired neutral filmic curve (preserves hue under bright saturation)
  let inset = mat3x3<f32>(
    vec3<f32>(0.842479, 0.042328, 0.042376),
    vec3<f32>(0.078434, 0.878469, 0.078434),
    vec3<f32>(0.079224, 0.079166, 0.879143),
  );
  let outset = mat3x3<f32>(
    vec3<f32>(1.196879, -0.052897, -0.052972),
    vec3<f32>(-0.098021, 1.151903, -0.098043),
    vec3<f32>(-0.099030, -0.098961, 1.151074),
  );
  var v = max(inset * c, vec3<f32>(1e-6));
  v = clamp((log2(v) + 12.47393) / 16.5, vec3<f32>(0.0), vec3<f32>(1.0));
  let v2 = v * v;
  let v4 = v2 * v2;
  v = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232;
  return clamp(outset * v, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn grade_at(uv: vec2<f32>) -> vec3<f32> {
  var c = textureSampleLevel(t_src, s_lin, uv, 0.0).rgb;
  if (pu.p0.y > 0.0) {
    c += textureSampleLevel(t_bloom, s_lin, uv, 0.0).rgb * pu.p0.y;
  }
  return tonemap(c * pu.p0.x, pu.p0.w);
}

@fragment
fn fs_composite(i: VOut) -> @location(0) vec4<f32> {
  return vec4<f32>(grade_at(i.uv), 1.0);
}

// Standalone FXAA 3.11 pass reading an already bloom-composited & tone-mapped image
// (evaluates bloom & tonemap once per pixel instead of 9 times).
@fragment
fn fs_fxaa(i: VOut) -> @location(0) vec4<f32> {
  let center = textureSampleLevel(t_src, s_lin, i.uv, 0.0).rgb;
  let d = vec2<f32>(pu.p1.y, pu.p1.z);
  let nw = textureSampleLevel(t_src, s_lin, i.uv + vec2<f32>(-d.x, -d.y), 0.0).rgb;
  let ne = textureSampleLevel(t_src, s_lin, i.uv + vec2<f32>( d.x, -d.y), 0.0).rgb;
  let sw = textureSampleLevel(t_src, s_lin, i.uv + vec2<f32>(-d.x,  d.y), 0.0).rgb;
  let se = textureSampleLevel(t_src, s_lin, i.uv + vec2<f32>( d.x,  d.y), 0.0).rgb;
  let l_m  = luma(center);
  let l_nw = luma(nw);
  let l_ne = luma(ne);
  let l_sw = luma(sw);
  let l_se = luma(se);
  let l_min = min(l_m, min(min(l_nw, l_ne), min(l_sw, l_se)));
  let l_max = max(l_m, max(max(l_nw, l_ne), max(l_sw, l_se)));
  if (l_max - l_min < max(0.0312, l_max * 0.125)) {
    return vec4<f32>(center, 1.0);
  }
  var dir = vec2<f32>(-((l_nw + l_ne) - (l_sw + l_se)), (l_nw + l_sw) - (l_ne + l_se));
  let dir_reduce = max((l_nw + l_ne + l_sw + l_se) * 0.03125, 1.0 / 128.0);
  let rcp = 1.0 / (min(abs(dir.x), abs(dir.y)) + dir_reduce);
  dir = clamp(dir * rcp, vec2<f32>(-8.0), vec2<f32>(8.0)) * d;

  let rgb_a = 0.5 * (textureSampleLevel(t_src, s_lin, i.uv + dir * (1.0 / 3.0 - 0.5), 0.0).rgb + textureSampleLevel(t_src, s_lin, i.uv + dir * (2.0 / 3.0 - 0.5), 0.0).rgb);
  let rgb_b = rgb_a * 0.5 + 0.25 * (textureSampleLevel(t_src, s_lin, i.uv + dir * -0.5, 0.0).rgb + textureSampleLevel(t_src, s_lin, i.uv + dir * 0.5, 0.0).rgb);
  let l_b = luma(rgb_b);
  let out_c = select(rgb_b, rgb_a, l_b < l_min || l_b > l_max);
  return vec4<f32>(out_c, 1.0);
}
