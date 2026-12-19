// Depth-aware bilateral upsample for half-resolution soft/mist particles.
// Uses reverse-Z depth (1.0 = near, 0.0 = far) to prevent mist bleeding across silhouettes.

struct Params {
    // x = depth sensitivity, y = 1/half_w, z = 1/half_h, w = unused
    cfg: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var t_half_col: texture_2d<f32>;
@group(0) @binding(2) var t_half_dep: texture_depth_2d;
@group(0) @binding(3) var t_full_dep: texture_depth_2d;
@group(0) @binding(4) var s_lin: sampler;

struct VO {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VO {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: VO;
    o.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2<f32>(p.x, 1.0 - p.y);
    return o;
}

@fragment
fn fs_bilateral(i: VO) -> @location(0) vec4<f32> {
    let full_dim = vec2<i32>(textureDimensions(t_full_dep, 0));
    let half_dim = vec2<i32>(textureDimensions(t_half_col, 0));
    let full_px = clamp(vec2<i32>(i.pos.xy), vec2<i32>(0), full_dim - vec2<i32>(1));
    let d_full = textureLoad(t_full_dep, full_px, 0);

    // Coordinate in half-res texel space
    let hc = i.uv * vec2<f32>(half_dim) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(hc));
    let f = fract(hc);

    let sigma = max(params.cfg.x, 1.0);
    var acc = vec4<f32>(0.0);
    var wsum = 0.0;

    // 2x2 bilateral taps weighted by bilinear proximity * depth similarity
    for (var dy = 0; dy <= 1; dy = dy + 1) {
        for (var dx = 0; dx <= 1; dx = dx + 1) {
            let p = clamp(base + vec2<i32>(dx, dy), vec2<i32>(0), half_dim - vec2<i32>(1));
            let c = textureLoad(t_half_col, p, 0);
            let d_half = textureLoad(t_half_dep, p, 0);
            let bx = select(1.0 - f.x, f.x, dx == 1);
            let by = select(1.0 - f.y, f.y, dy == 1);
            let dw = exp(-abs(d_full - d_half) * sigma);
            let w = max(bx * by * dw, 1e-4);
            acc += c * w;
            wsum += w;
        }
    }

    let out = acc / max(wsum, 1e-5);
    if (out.a < 0.002 && dot(out.rgb, vec3<f32>(1.0)) < 0.002) { discard; }
    return out;
}
