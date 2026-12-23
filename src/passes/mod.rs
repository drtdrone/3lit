//! Renderer passes. graph = pass order and GPU timing, shadow and scene = frame passes, impostor = tree impostor baking (once at scene upload), mip = GPU mipmaps
pub mod graph;
pub(crate) mod impostor;
pub(crate) mod mip;
pub(crate) mod bundle;
pub(crate) mod fixed_shadow;
pub(crate) mod half_res;
pub(crate) mod ibl;
pub(crate) mod lights;
pub(crate) mod post;
pub mod probes;
pub(crate) mod scene;
pub(crate) mod shadow;
pub(crate) mod water_refl;

/// Per draw and LOD level: map this frame's selected instances (k = 0 main view, 1 shadow, 2 far shadow) to a range of the vis buffer or the original buffer
pub(crate) fn draw_part(rp: &mut wgpu::RenderPass, parts: &[crate::render::PartGpu], vis_buf: &wgpu::Buffer, d: &crate::render::Draw, k: usize) {
    let p = &parts[d.inst];
    // Binding costs about as much as a draw, and most parts of a large scene lie outside a shadow map
    if p.vis.iter().all(|v| v[k].1 == 0) { return; }
    rp.set_bind_group(1, &d.mat.bg, &[]);
    rp.set_vertex_buffer(0, d.vb.slice(..));
    for (l, (ib, ni)) in d.lods.iter().enumerate() {
        let (off, n, full) = p.vis[l][k];
        if n == 0 || *ni == 0 { continue; }
        rp.set_vertex_buffer(1, if full { p.buf.slice(..) } else { vis_buf.slice(off as u64 * 80..(off + n) as u64 * 80) });
        rp.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
        rp.draw_indexed(0..*ni, 0, 0..n);
    }
}

/// Draws `ni` indices for the instances whose bounding spheres reach into `planes`, straight from the part's own instance buffer
/// (one draw per run of neighbours). For passes with a camera of their own, outside the per-view selection of `cull::visibility`
pub(crate) fn draw_inside(rp: &mut wgpu::RenderPass, p: &crate::render::PartGpu, planes: &[glam::Vec4; 6], ni: u32) {
    let n = p.sph.len();
    let mut j = 0;
    while j < n {
        if !crate::cull::visibility::inside(planes, &p.sph[j]) { j += 1; continue; }
        let a = j;
        while j < n && crate::cull::visibility::inside(planes, &p.sph[j]) { j += 1; }
        rp.draw_indexed(0..ni, 0, a as u32..j as u32);
    }
}
