//! Shadow pass: only shadow-casting draws, into the sun-side depth texture. The near cascade goes to the left half (second vis entry); a far cascade, if any,
//! goes to the right half at the same size (third vis entry, a copy of the scene values with only shadow_vp changed).
use crate::render::SceneGpu;

pub(crate) fn record(enc: &mut wgpu::CommandEncoder, sc: &SceneGpu, depth: &wgpu::TextureView, size: u32, far: bool, pipe: &wgpu::RenderPipeline, ts: Option<wgpu::RenderPassTimestampWrites>) {
    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor { multiview_mask: None, label: Some("shadow"), color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
        timestamp_writes: ts, occlusion_query_set: None });
    let s = size as f32;
    for c in 0..if far { 2 } else { 1 } {
        rp.set_viewport(s * c as f32, 0.0, s, s, 0.0, 1.0);
        rp.set_scissor_rect(size * c, 0, size, size);
        if let Some(b) = sc.bundles.as_ref().and_then(|b| b.shadow.get(c as usize)) { rp.execute_bundles(std::iter::once(b)); continue; }
        rp.set_pipeline(pipe);
        rp.set_bind_group(0, if c == 0 { &sc.shadow_bg } else { &sc.shadow_bg2 }, &[]);
        for d in sc.draws.iter().filter(|d| d.cast) { super::draw_part(&mut rp, &sc.parts, &sc.vis_buf, d, 1 + c as usize); }
    }
}
