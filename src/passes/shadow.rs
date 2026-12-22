//! Shadow pass: only shadow-casting draws, into the sun-side depth texture. The near cascade goes to the left half (second vis entry); far cascades
//! follow to the right. Opaque non-dithered draws use a fragment-free depth-only pipeline for hardware Early-Z / fast depth rasterization;
//! only alpha-cut (`P_CUT`) or dithered draws switch to the fragment-discard shadow pipeline.
//! Supports per-cascade time-slicing via `update_mask` (bit `c` = redraw cascade `c`; untouched tiles keep their cached depth via `LoadOp::Load`).
use crate::render::{SceneGpu, P_CUT};

/// sun = (cascade size, cascade count 1..=3, update bitmask) when sun shadows are on; spot tiles follow in the row below (sc.spots of them), then the detail map
/// (`Renderer::set_shadow_detail`), which is drawn like a spot tile when its bit is set.
/// `sun_pipes` = (opaque depth-only, alpha-cut/dithered, tile depth-clear); `spot` = (opaque depth-only, alpha-cut/dithered, bind group, update bitmask).
pub(crate) fn record(
    enc: &mut wgpu::CommandEncoder,
    sc: &SceneGpu,
    sun: Option<(u32, u32, u8)>,
    sun_pipes: (&wgpu::RenderPipeline, &wgpu::RenderPipeline, &wgpu::RenderPipeline),
    spot: (&wgpu::RenderPipeline, &wgpu::RenderPipeline, &wgpu::BindGroup, u32),
    clear_all: bool,
    ts: Option<wgpu::RenderPassTimestampWrites>,
) {
    let load = if clear_all { wgpu::LoadOp::Clear(1.0) } else { wgpu::LoadOp::Load };
    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor { multiview_mask: None, label: Some("shadow"), color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &sc.atlas, depth_ops: Some(wgpu::Operations { load, store: wgpu::StoreOp::Store }), stencil_ops: None }),
        timestamp_writes: ts, occlusion_query_set: None });
    let (size, nc, mask) = sun.unwrap_or((0, 0, 0));
    let s = size as f32;
    for c in 0..nc {
        if (mask & (1u8 << c)) == 0 { continue; }
        rp.set_viewport(s * c as f32, 0.0, s, s, 0.0, 1.0);
        rp.set_scissor_rect(size * c, 0, size, size);
        if !clear_all {
            rp.set_pipeline(sun_pipes.2);
            rp.draw(0..3, 0..1);
        }
        if let Some(b) = sc.bundles.as_ref().and_then(|b| b.shadow.get(c as usize)) { rp.execute_bundles(std::iter::once(b)); continue; }
        let bg = match c { 0 => &sc.shadow_bg, 1 => &sc.shadow_bg2, _ => &sc.shadow_bg3 };
        rp.set_bind_group(0, bg, &[]);
        rp.set_pipeline(sun_pipes.0);
        for d in sc.draws.iter().filter(|d| d.cast && d.pipe != P_CUT && !d.dith) { super::draw_part(&mut rp, &sc.parts, &sc.vis_buf, d, 1 + c as usize); }
        // Ultra-far cascade 2 (c == 2) skips expensive alpha-cut fragment discard (trunks/opaque geometry still cast shadows)
        if c < 2 {
            let mut cut_bound = false;
            for d in sc.draws.iter().filter(|d| d.cast && (d.pipe == P_CUT || d.dith)) {
                if !cut_bound { rp.set_pipeline(sun_pipes.1); cut_bound = true; }
                super::draw_part(&mut rp, &sc.parts, &sc.vis_buf, d, 1 + c as usize);
            }
        }
    }
    // Spot tiles: row below the sun cascades (at y = sun cascade size; 1 when sun shadows are off)
    let (t, y0) = (sc.spot_t, sc.spot_y);
    for k in (0..sc.spots).chain(std::iter::once(crate::render::DETAIL_TILE as u32)) {
        if (spot.3 & (1u32 << k)) == 0 { continue; }
        rp.set_viewport((t * k) as f32, y0 as f32, t as f32, t as f32, 0.0, 1.0);
        rp.set_scissor_rect(t * k, y0, t, t);
        if !clear_all {
            rp.set_pipeline(sun_pipes.2);
            rp.draw(0..3, 0..1);
        }
        rp.set_bind_group(0, spot.2, &[256 * k]);
        rp.set_pipeline(spot.0);
        for d in sc.draws.iter().filter(|d| d.cast && d.pipe != P_CUT && !d.dith) { super::draw_part(&mut rp, &sc.parts, &sc.vis_buf, d, 4 + k as usize); }
        let mut cut_bound = false;
        for d in sc.draws.iter().filter(|d| d.cast && (d.pipe == P_CUT || d.dith)) {
            if !cut_bound { rp.set_pipeline(spot.1); cut_bound = true; }
            super::draw_part(&mut rp, &sc.parts, &sc.vis_buf, d, 4 + k as usize);
        }
    }
}
