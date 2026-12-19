// Clustered Forward+ light culling compute shader.
// Divides the view frustum into a 16x9x24 3D cluster grid (logarithmic depth slices)
// and assigns each active dynamic light (up to 128) to the clusters whose world-space
// camera-relative AABB intersects the light's bounding sphere (and spotlight front half-space).

const CLUSTER_X: u32 = 16u;
const CLUSTER_Y: u32 = 9u;
const CLUSTER_Z: u32 = 24u;
const MAX_PER_CLUSTER: u32 = 128u;

struct LightU {
  pos: vec4<f32>,
  dir: vec4<f32>,
  col: vec4<f32>,
  sh: vec4<f32>,
};

struct Frame {
  view_proj: mat4x4<f32>,
  floor0: vec4<f32>,
  vol0: vec4<f32>,
  vols: vec4<f32>,
  lamp: vec4<f32>,
  detr: vec4<f32>,
  dets: vec4<f32>,
  sun_dir: vec4<f32>,
  sun_col: vec4<f32>,
  hemi_sky: vec4<f32>,
  hemi_gnd: vec4<f32>,
  fog: vec4<f32>,
  fog_col: vec4<f32>,
  cam: vec4<f32>,
  cam_fwd: vec4<f32>,
  zenith: vec4<f32>,
  horizon: vec4<f32>,
  sun_disc: vec4<f32>,
  cloud: vec4<f32>,
  macro_lo: vec4<f32>,
  macro_hi: vec4<f32>,
  shadow_vp: mat4x4<f32>,
  inv_vp: mat4x4<f32>,
  shadow_px: vec4<f32>,
  water: vec4<f32>,
  water2: vec4<f32>,
  shadow_vp2: mat4x4<f32>,
  shadow_px2: vec4<f32>,
  shadow_vp3: mat4x4<f32>,
  shadow_px3: vec4<f32>,
  lights: array<LightU, 128>,
  nlight: vec4<f32>,
  spot_vp: array<mat4x4<f32>, 4>,
  atlas: vec4<f32>,
  atlas2: vec4<f32>,
};

@group(0) @binding(0) var<uniform> fr: Frame;
@group(0) @binding(1) var<storage, read_write> cluster_counts: array<u32>;
@group(0) @binding(2) var<storage, read_write> cluster_indices: array<u32>;

// Unproject NDC (nx, ny) using camera-relative inv_vp and scale so dot(ray, cam_fwd) == 1.
fn unit_depth_ray(nx: f32, ny: f32, fwd: vec3<f32>) -> vec3<f32> {
  let q = fr.inv_vp * vec4<f32>(nx, ny, 0.5, 1.0);
  let d = dot(q.xyz, fwd);
  let denom = select(min(d, -1e-6), max(d, 1e-6), d >= 0.0);
  return q.xyz / denom;
}

@compute @workgroup_size(4, 4, 4)
fn cull(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= CLUSTER_X || gid.y >= CLUSTER_Y || gid.z >= CLUSTER_Z) { return; }

  let cid = gid.x + gid.y * CLUSTER_X + gid.z * (CLUSTER_X * CLUSTER_Y);
  let nlight = min(u32(fr.nlight.x), 128u);
  if (nlight == 0u) {
    cluster_counts[cid] = 0u;
    return;
  }

  let nx0 = -1.0 + 2.0 * f32(gid.x) / f32(CLUSTER_X);
  let nx1 = -1.0 + 2.0 * f32(gid.x + 1u) / f32(CLUSTER_X);
  let ny0 = -1.0 + 2.0 * f32(gid.y) / f32(CLUSTER_Y);
  let ny1 = -1.0 + 2.0 * f32(gid.y + 1u) / f32(CLUSTER_Y);

  let z_near = fr.nlight.y;
  let log_ratio = 1.0 / max(fr.nlight.z, 1e-6);
  let d0 = select(z_near * exp((f32(gid.z) / f32(CLUSTER_Z)) * log_ratio), 0.0, gid.z == 0u);
  let d1_raw = z_near * exp((f32(gid.z + 1u) / f32(CLUSTER_Z)) * log_ratio);
  let d1 = select(d1_raw, d1_raw * 1.05, gid.z == CLUSTER_Z - 1u);

  let fwd = fr.cam_fwd.xyz;
  let r00 = unit_depth_ray(nx0, ny0, fwd);
  let r10 = unit_depth_ray(nx1, ny0, fwd);
  let r01 = unit_depth_ray(nx0, ny1, fwd);
  let r11 = unit_depth_ray(nx1, ny1, fwd);

  let p000 = r00 * d0;
  let p100 = r10 * d0;
  let p010 = r01 * d0;
  let p110 = r11 * d0;
  let p001 = r00 * d1;
  let p101 = r10 * d1;
  let p011 = r01 * d1;
  let p111 = r11 * d1;

  // Conservative 2 cm pad prevents seam misses at cluster boundaries from f32 rounding.
  let eps = vec3<f32>(0.02);
  let aabb_min = min(min(min(p000, p100), min(p010, p110)), min(min(p001, p101), min(p011, p111))) - eps;
  let aabb_max = max(max(max(p000, p100), max(p010, p110)), max(max(p001, p101), max(p011, p111))) + eps;
  let aabb_ctr = (aabb_min + aabb_max) * 0.5;
  let aabb_rad = length(aabb_max - aabb_ctr);

  let base = cid * MAX_PER_CLUSTER;
  var count = 0u;
  for (var j = 0u; j < nlight; j++) {
    let l = fr.lights[j];
    let c = l.pos.xyz - fr.cam.xyz;
    let r = l.pos.w;
    let cl = clamp(c, aabb_min, aabb_max);
    let diff = c - cl;
    if (dot(diff, diff) > r * r) { continue; }
    // For narrow spotlights (outer < 90°, cos(outer) > 0), skip clusters strictly behind the emitter plane.
    if (l.dir.w > 0.0 && dot(aabb_ctr - c, l.dir.xyz) + aabb_rad < 0.0) { continue; }
    if (count < MAX_PER_CLUSTER) {
      cluster_indices[base + count] = j;
      count += 1u;
    }
  }
  cluster_counts[cid] = count;
}
