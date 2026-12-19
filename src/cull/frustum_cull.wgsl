// GPU frustum culling compute shader.
// Tests each instance's world-space bounding sphere against 6 view-frustum planes (Gribb-Hartmann).
// Compacts visible 80-byte instance records into `out_instances` and increments `args.instance_count`
// atomically for direct use with `draw_indexed_indirect` / `multi_draw_indexed_indirect`.

struct Instance {
    m0: vec4<f32>,
    m1: vec4<f32>,
    m2: vec4<f32>,
    m3: vec4<f32>,
    col: vec4<f32>,
};

struct CullUniform {
    // 6 normalized frustum planes (nx, ny, nz, d) pointing inward
    planes: array<vec4<f32>, 6>,
    // x = instance count, y = local bounding radius, z = index count, w = unused
    cfg: vec4<f32>,
};

struct IndirectArgs {
    index_count: u32,
    instance_count: atomic<u32>,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> u: CullUniform;
@group(0) @binding(1) var<storage, read> in_instances: array<Instance>;
@group(0) @binding(2) var<storage, read_write> out_instances: array<Instance>;
@group(0) @binding(3) var<storage, read_write> args: IndirectArgs;

fn max_scale(inst: Instance) -> f32 {
    let sx = length(inst.m0.xyz);
    let sy = length(inst.m1.xyz);
    let sz = length(inst.m2.xyz);
    return max(sx, max(sy, sz));
}

@compute @workgroup_size(64)
fn cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let count = u32(u.cfg.x);
    if (i >= count) { return; }

    let inst = in_instances[i];
    let center = inst.m3.xyz;
    let radius = u.cfg.y * max_scale(inst);

    for (var p = 0u; p < 6u; p = p + 1u) {
        let pl = u.planes[p];
        if (dot(pl.xyz, center) + pl.w < -radius) {
            return;
        }
    }

    let dst = atomicAdd(&args.instance_count, 1u);
    out_instances[dst] = inst;
}
