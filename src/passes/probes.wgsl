// Reflection probe prefilter: reads the six captured faces (rendered with the camera bases of passes/probes.rs FACES) and
// writes one probe's cube: mip m = the capture blurred with a GGX lobe of roughness (m / (mips - 1))², mip 0 a plain copy
// (shader.wgsl probe_refl reads mip = sqrt(roughness) × (mips - 1)).

const PI: f32 = 3.14159265359;
struct PrefU { params: vec4<f32> }; // (roughness of the written mip, 0, 0, 0)
@group(0) @binding(0) var<uniform> pu: PrefU;
@group(0) @binding(1) var src: texture_2d_array<f32>;
@group(0) @binding(2) var smp: sampler;
@group(0) @binding(3) var dst: texture_storage_2d_array<rgba16float, write>;

fn cube_dir(face: u32, uv: vec2<f32>) -> vec3<f32> {
  let u = uv.x * 2.0 - 1.0;
  let v = uv.y * 2.0 - 1.0;
  var d = vec3<f32>(0.0, 0.0, 1.0);
  switch face {
    case 0u: { d = vec3<f32>( 1.0,   -v,   -u); }
    case 1u: { d = vec3<f32>(-1.0,   -v,    u); }
    case 2u: { d = vec3<f32>(   u,  1.0,    v); }
    case 3u: { d = vec3<f32>(   u, -1.0,   -v); }
    case 4u: { d = vec3<f32>(   u,   -v,  1.0); }
    default: { d = vec3<f32>(  -u,   -v, -1.0); }
  }
  return normalize(d);
}
// Capture camera of each face: forward and up (right = forward × up), as FACES in passes/probes.rs
fn cap_sample(L: vec3<f32>) -> vec3<f32> {
  var fw = array<vec3<f32>, 6>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, -1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, -1.0));
  var up = array<vec3<f32>, 6>(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0));
  let a = abs(L);
  var f = select(5u, 4u, L.z > 0.0);
  if (a.x >= a.y && a.x >= a.z) { f = select(1u, 0u, L.x > 0.0); } else if (a.y >= a.z) { f = select(3u, 2u, L.y > 0.0); }
  let F = fw[f];
  let U = up[f];
  let k = 1.0 / dot(L, F);
  let uv = vec2<f32>(dot(L, cross(F, U)) * k * 0.5 + 0.5, 0.5 - dot(L, U) * k * 0.5);
  return textureSampleLevel(src, smp, uv, i32(f), 0.0).rgb;
}
fn radical_inverse(b0: u32) -> f32 {
  var b = (b0 << 16u) | (b0 >> 16u);
  b = ((b & 0x55555555u) << 1u) | ((b & 0xAAAAAAAAu) >> 1u);
  b = ((b & 0x33333333u) << 2u) | ((b & 0xCCCCCCCCu) >> 2u);
  b = ((b & 0x0F0F0F0Fu) << 4u) | ((b & 0xF0F0F0F0u) >> 4u);
  b = ((b & 0x00FF00FFu) << 8u) | ((b & 0xFF00FF00u) >> 8u);
  return f32(b) * 2.3283064365386963e-10;
}
fn ggx_dir(xi: vec2<f32>, N: vec3<f32>, a: f32) -> vec3<f32> {
  let phi = 2.0 * PI * xi.x;
  let ct = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
  let st = sqrt(1.0 - ct * ct);
  let H = vec3<f32>(cos(phi) * st, sin(phi) * st, ct);
  let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(N.z) < 0.999);
  let tx = normalize(cross(up, N));
  let ty = cross(N, tx);
  return normalize(tx * H.x + ty * H.y + N * H.z);
}

@compute @workgroup_size(8, 8, 1)
fn prefilter(@builtin(global_invocation_id) gid: vec3<u32>) {
  let size = textureDimensions(dst).x;
  if (gid.x >= size || gid.y >= size || gid.z >= 6u) { return; }
  let N = cube_dir(gid.z, (vec2<f32>(gid.xy) + 0.5) / f32(size));
  let r = pu.params.x;
  if (r <= 0.0) { textureStore(dst, vec2<i32>(gid.xy), i32(gid.z), vec4<f32>(cap_sample(N), 1.0)); return; }
  let a = r * r;
  var acc = vec3<f32>(0.0);
  var w = 0.0;
  const SAMPLES: u32 = 64u;
  for (var i = 0u; i < SAMPLES; i++) {
    let H = ggx_dir(vec2<f32>(f32(i) / f32(SAMPLES), radical_inverse(i)), N, a);
    let L = normalize(2.0 * dot(N, H) * H - N);
    let ndl = dot(N, L);
    if (ndl > 0.0) { acc += cap_sample(L) * ndl; w += ndl; }
  }
  textureStore(dst, vec2<i32>(gid.xy), i32(gid.z), vec4<f32>(acc / max(w, 1e-4), 1.0));
}
