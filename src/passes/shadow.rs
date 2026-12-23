//! Shadow passes: only shadow-casting draws, into depth maps. One pass per map (sun cascade, spot light, detail map), which clears and writes
//! that layer alone; maps not redrawn this frame are not touched and keep their depth. Opaque non-dithered draws use a fragment-free
//! depth-only pipeline for hardware Early-Z / fast depth rasterization; only alpha-cut (`P_CUT`) or dithered draws switch to the
//! fragment-discard shadow pipeline.
use crate::render::{SceneGpu, DETAIL_TILE, P_CUT};

/// sun = (cascade count 1..=3, update bitmask) when sun shadows are on.
/// `sun_pipes` = (opaque depth-only, alpha-cut/dithered); `spot` = (opaque depth-only, alpha-cut/dithered, bind group, update bitmask), where
/// bit `DETAIL_TILE` is the detail map (`Renderer::set_shadow_detail`). `clear_all` = empty the spot maps that are not drawn too (first frame of a scene).
pub(crate) fn record(
    enc: &mut wgpu::CommandEncoder,
    sc: &SceneGpu,
    sun: Option<(u32, u8)>,
    sun_pipes: (&wgpu::RenderPipeline, &wgpu::RenderPipeline),
    spot: (&wgpu::RenderPipeline, &wgpu::RenderPipeline, &wgpu::BindGroup, u32),
    clear_all: bool,
    ts: Option<wgpu::RenderPassTimestampWrites>,
) {
    let (nc, mask) = sun.unwrap_or((0, 0));
    let sun_due = |c: u32| c < nc && mask & (1u8 << c) != 0;
    let spot_due = |k: u32| (k < sc.spots || k == DETAIL_TILE as u32) && spot.3 & (1u32 << k) != 0;
    let spots = DETAIL_TILE as u32 + 1;
    let total = (0..nc).filter(|c| sun_due(*c)).count() + (0..spots).filter(|k| clear_all || spot_due(*k)).count();
    let mut done = 0;
    // The time covers the first pass to the last
    let mut begin = |view: &wgpu::TextureView| {
        let ts = ts.as_ref().map(|t| wgpu::RenderPassTimestampWrites { query_set: t.query_set,
            beginning_of_pass_write_index: t.beginning_of_pass_write_index.filter(|_| done == 0),
            end_of_pass_write_index: t.end_of_pass_write_index.filter(|_| done + 1 == total) });
        done += 1;
        enc.begin_render_pass(&wgpu::RenderPassDescriptor { multiview_mask: None, label: Some("shadow"), color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
            timestamp_writes: ts.filter(|t| t.beginning_of_pass_write_index.is_some() || t.end_of_pass_write_index.is_some()), occlusion_query_set: None }).forget_lifetime()
    };
    for c in (0..nc).filter(|c| sun_due(*c)) {
        let mut rp = begin(&sc.sun_maps[c as usize]);
        if let Some(b) = sc.bundles.as_ref().and_then(|b| b.shadow.get(c as usize)) { rp.execute_bundles(std::iter::once(b)); continue; }
        let bg = match c { 0 => &sc.shadow_bg, 1 => &sc.shadow_bg2, _ => &sc.shadow_bg3 };
        rp.set_bind_group(0, bg, &[]);
        // Ultra-far cascade 2 (c == 2) skips expensive alpha-cut fragment discard (trunks/opaque geometry still cast shadows)
        casters(&mut rp, sc, sun_pipes, 1 + c as usize, c < 2);
    }
    for k in 0..spots {
        let due = spot_due(k);
        if !due && !clear_all { continue; }
        let mut rp = begin(&sc.spot_maps[k as usize]);
        if !due { continue; }
        rp.set_bind_group(0, spot.2, &[256 * k]);
        casters(&mut rp, sc, (spot.0, spot.1), 4 + k as usize, true);
    }
}

fn casters(rp: &mut wgpu::RenderPass, sc: &SceneGpu, pipes: (&wgpu::RenderPipeline, &wgpu::RenderPipeline), view: usize, cut: bool) {
    // Pieces the sun rays test stay out of the sun's own maps
    let sun = view <= 3 || view == 4 + DETAIL_TILE;
    rp.set_pipeline(pipes.0);
    for d in sc.draws.iter().filter(|d| d.cast && d.pipe != P_CUT && !d.dith && !(sun && d.ray && sc.parts[d.inst].rayed)) { super::draw_part(rp, &sc.parts, &sc.vis_buf, d, view); }
    if !cut { return; }
    let mut cut_bound = false;
    for d in sc.draws.iter().filter(|d| d.cast && (d.pipe == P_CUT || d.dith)) {
        if !cut_bound { rp.set_pipeline(pipes.1); cut_bound = true; }
        super::draw_part(rp, &sc.parts, &sc.vis_buf, d, view);
    }
}
