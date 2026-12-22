//! Cached shadow maps for fixed lights (`Renderer::set_fixed_lights`): one depth layer per light, drawn from the parts that
//! do not move and reused every frame. Layers are drawn a few per frame (`PER_FRAME`) after the lights are set and again
//! whenever the scene changes (parts added or removed, a part starting to move).
use crate::render::{PartGpu, SceneGpu, DEPTH};

/// Layers drawn per frame while the cache fills: one layer draws every shadow-casting part once
pub(crate) const PER_FRAME: usize = 8;

pub(crate) struct FixedShadows {
    /// Depth array (one layer per fixed light) and its sampling view, one attachment view per layer
    pub(crate) tex: wgpu::Texture, pub(crate) view: wgpu::TextureView, pub(crate) layers: Vec<wgpu::TextureView>,
    /// Light cameras: storage array read by shading (frame binding 27) and 256-byte uniform slots for the depth pass
    pub(crate) vp_buf: wgpu::Buffer, pub(crate) cam_buf: wgpu::Buffer, pub(crate) cam_bg: wgpu::BindGroup,
    /// Tile size, lights in use, layers still to draw, scene revision the cache was drawn for
    pub(crate) size: u32, pub(crate) n: u32, pub(crate) pending: Vec<u32>, pub(crate) rev: u64,
}

impl FixedShadows {
    /// `cap` layers of `size`² (a 1×1×1 placeholder when cap = 0)
    pub(crate) fn new(device: &wgpu::Device, spot_bgl: &wgpu::BindGroupLayout, joint_buf: &wgpu::Buffer, cap: u32, size: u32) -> Self {
        let (cap, size) = if cap == 0 { (1, 1) } else { (cap, size) };
        let tex = device.create_texture(&wgpu::TextureDescriptor { label: Some("fixed-shadows"), size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: cap },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: DEPTH, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[], texture_binding_view_dimension: None });
        let view = tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let layers = (0..cap).map(|k| tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), base_array_layer: k, array_layer_count: Some(1), ..Default::default() })).collect();
        let vp_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("fixed-shadow-vp"), size: 64 * cap as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let cam_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("fixed-shadow-cam"), size: 256 * cap as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: spot_bgl, entries: &[
            wgpu::BindGroupEntry { binding: 20, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &cam_buf, offset: 0, size: wgpu::BufferSize::new(64) }) },
            wgpu::BindGroupEntry { binding: 23, resource: joint_buf.as_entire_binding() },
        ] });
        Self { tex, view, layers, vp_buf, cam_buf, cam_bg, size, n: 0, pending: Vec::new(), rev: u64::MAX }
    }
    pub(crate) fn cap(&self) -> u32 { if self.size <= 1 { 0 } else { self.tex.depth_or_array_layers() } }
}

/// Draws up to PER_FRAME pending layers: every shadow-casting draw of a part that does not move, all instances, finest level
pub(crate) fn record(enc: &mut wgpu::CommandEncoder, sc: &SceneGpu, fx: &mut FixedShadows, pipe: &wgpu::RenderPipeline) {
    let take = fx.pending.len().min(PER_FRAME);
    for layer in fx.pending.drain(..take) {
        draw_map(enc, sc, &fx.layers[layer as usize], &fx.cam_bg, 256 * layer, pipe, None);
    }
}

/// One shadow map of everything that does not move, seen by the camera at `off` in the camera group (`planes` = its view, to skip
/// instances outside)
pub(crate) fn draw_map(enc: &mut wgpu::CommandEncoder, sc: &SceneGpu, view: &wgpu::TextureView, cam_bg: &wgpu::BindGroup, off: u32, pipe: &wgpu::RenderPipeline, planes: Option<&[glam::Vec4; 6]>) {
    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor { multiview_mask: None, label: Some("fixed-shadow"), color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
        timestamp_writes: None, occlusion_query_set: None });
    rp.set_pipeline(pipe);
    rp.set_bind_group(0, cam_bg, &[off]);
    for d in sc.draws.iter().filter(|d| d.cast) { draw_all(&mut rp, &sc.parts, d, planes); }
}

fn draw_all(rp: &mut wgpu::RenderPass, parts: &[PartGpu], d: &crate::render::Draw, planes: Option<&[glam::Vec4; 6]>) {
    let p = &parts[d.inst];
    let n = p.data.len() as u32;
    if p.moving || p.skin.is_some() || n == 0 || p.gen == 0 { return; }
    let Some((ib, ni)) = d.lods.first() else { return };
    if *ni == 0 { return; }
    rp.set_bind_group(1, &d.mat.bg, &[]);
    rp.set_vertex_buffer(0, d.vb.slice(..));
    rp.set_vertex_buffer(1, p.buf.slice(..));
    rp.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
    match planes { Some(pl) => super::draw_inside(rp, p, pl, *ni), None => rp.draw_indexed(0..*ni, 0, 0..n) }
}
