// Procedural Sky IBL precomputation:
// 1. bake_brdf: 128x128 Split-Sum GGX BRDF integration LUT (Rg16Float), run once at startup.
// 2. bake_env:  64x64x6 cubemap (5 roughness mips, Rgba16Float) convolving procedural sky + ground,
//               run on scene load and whenever Env lighting changes.

const PI: f32 = 3.14159265359;

struct IblEnvU {
  sun_dir: vec4<f32>,
  zenith: vec4<f32>,
  horizon: vec4<f32>,
  sun_disc: vec4<f32>,
  cloud: vec4<f32>,
  hemi_gnd: vec4<f32>,
  params: vec4<f32>, // (roughness, face_size, 0, 0)
};

@group(0) @binding(0) var<uniform> env_u: IblEnvU;
@group(0) @binding(1) var out_cube: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(2) var out_brdf: texture_storage_2d<rgba16float, write>;

fn radical_inverse_vdc(bits_in: u32) -> f32 {
  var bits = bits_in;
  bits = (bits << 16u) | (bits >> 16u);
  bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
  bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
  bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
  bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
  return f32(bits) * 2.3283064365386963e-10;
}

fn hammersley(i: u32, n: u32) -> vec2<f32> {
  return vec2<f32>(f32(i) / f32(n), radical_inverse_vdc(i));
}

fn importance_sample_ggx(xi: vec2<f32>, N: vec3<f32>, roughness: f32) -> vec3<f32> {
  let a = roughness * roughness;
  let phi = 2.0 * PI * xi.x;
  let cos_theta = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
  let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
  let H = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
  let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(N.z) < 0.999);
  let tangent = normalize(cross(up, N));
  let bitangent = cross(N, tangent);
  return normalize(tangent * H.x + bitangent * H.y + N * H.z);
}

fn geom_schlick_ggx_ibl(ndv: f32, roughness: f32) -> f32 {
  let a = roughness;
  let k = (a * a) * 0.5;
  return ndv / (ndv * (1.0 - k) + k);
}

fn geom_smith_ibl(ndv: f32, ndl: f32, roughness: f32) -> f32 {
  return geom_schlick_ggx_ibl(ndv, roughness) * geom_schlick_ggx_ibl(ndl, roughness);
}

@compute @workgroup_size(8, 8, 1)
fn bake_brdf(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dim = textureDimensions(out_brdf);
  if (gid.x >= dim.x || gid.y >= dim.y) { return; }
  let ndv = max((f32(gid.x) + 0.5) / f32(dim.x), 1e-4);
  let rough = max((f32(gid.y) + 0.5) / f32(dim.y), 0.04);
  let V = vec3<f32>(sqrt(max(1.0 - ndv * ndv, 0.0)), 0.0, ndv);
  let N = vec3<f32>(0.0, 0.0, 1.0);
  var a = 0.0;
  var b = 0.0;
  const SAMPLES: u32 = 64u;
  for (var i = 0u; i < SAMPLES; i++) {
    let xi = hammersley(i, SAMPLES);
    let H = importance_sample_ggx(xi, N, rough);
    let L = normalize(2.0 * dot(V, H) * H - V);
    let ndl = max(L.z, 0.0);
    let ndh = max(H.z, 0.0);
    let vdh = max(dot(V, H), 0.0);
    if (ndl > 0.0) {
      let G = geom_smith_ibl(ndv, ndl, rough);
      let g_vis = (G * vdh) / max(ndh * ndv, 1e-5);
      let fc = pow(1.0 - vdh, 5.0);
      a += (1.0 - fc) * g_vis;
      b += fc * g_vis;
    }
  }
  textureStore(out_brdf, vec2<i32>(gid.xy), vec4<f32>(a / f32(SAMPLES), b / f32(SAMPLES), 0.0, 1.0));
}

// Standard WebGPU/Metal cubemap face direction mapping (+X, -X, +Y, -Y, +Z, -Z)
fn cube_dir(face: u32, uv: vec2<f32>) -> vec3<f32> {
  let u = uv.x * 2.0 - 1.0;
  let v = uv.y * 2.0 - 1.0;
  var d = vec3<f32>(0.0, 0.0, 1.0);
  switch face {
    case 0u: { d = vec3<f32>( 1.0,   -v,   -u); } // +X
    case 1u: { d = vec3<f32>(-1.0,   -v,    u); } // -X
    case 2u: { d = vec3<f32>(   u,  1.0,    v); } // +Y
    case 3u: { d = vec3<f32>(   u, -1.0,   -v); } // -Y
    case 4u: { d = vec3<f32>(   u,   -v,  1.0); } // +Z
    default: { d = vec3<f32>(  -u,   -v, -1.0); } // -Z
  }
  return normalize(d);
}

// Procedural sky + ground radiance in ENU (z up), matching shader.wgsl::sky_color
fn eval_env(d: vec3<f32>) -> vec3<f32> {
  let sd = env_u.sun_dir.xyz;
  let s = max(dot(d, sd), 0.0);
  var sky = mix(env_u.horizon.rgb, env_u.zenith.rgb, pow(max(d.z, 0.0), 0.55));
  sky += env_u.sun_disc.rgb * (pow(s, 48.0) * 0.32 + pow(s, 6.0) * 0.07) * env_u.sun_disc.w;
  sky = mix(sky, env_u.cloud.rgb * mix(0.85, 1.0, max(d.z, 0.0)), env_u.cloud.w * 0.6 * smoothstep(0.0, 0.2, d.z));
  let disc = smoothstep(0.9990, 0.9997, s);
  sky = mix(sky, env_u.sun_disc.rgb * 0.8, disc * sqrt(env_u.sun_disc.w) * (1.0 - 0.6 * env_u.cloud.w));
  let gnd = mix(env_u.horizon.rgb * 0.5, env_u.hemi_gnd.rgb, smoothstep(0.0, 0.35, max(-d.z, 0.0)));
  return mix(gnd, sky, smoothstep(-0.08, 0.04, d.z));
}

@compute @workgroup_size(8, 8, 1)
fn bake_env(@builtin(global_invocation_id) gid: vec3<u32>) {
  let size = u32(env_u.params.y);
  if (gid.x >= size || gid.y >= size || gid.z >= 6u) { return; }
  let uv = (vec2<f32>(gid.xy) + 0.5) / f32(size);
  let N = cube_dir(gid.z, uv);
  let rough = env_u.params.x;
  if (rough < 0.02) {
    textureStore(out_cube, vec2<i32>(gid.xy), i32(gid.z), vec4<f32>(eval_env(N), 1.0));
    return;
  }
  var acc = vec3<f32>(0.0);
  var wsum = 0.0;
  const SAMPLES: u32 = 64u;
  for (var i = 0u; i < SAMPLES; i++) {
    let xi = hammersley(i, SAMPLES);
    let H = importance_sample_ggx(xi, N, rough);
    let L = normalize(2.0 * dot(N, H) * H - N);
    let ndl = max(dot(N, L), 0.0);
    if (ndl > 0.0) {
      acc += eval_env(L) * ndl;
      wsum += ndl;
    }
  }
  let col = acc / max(wsum, 1e-4);
  textureStore(out_cube, vec2<i32>(gid.xy), i32(gid.z), vec4<f32>(col, 1.0));
}
