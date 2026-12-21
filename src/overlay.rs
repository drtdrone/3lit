//! 2D overlay: draws screen-space triangles over the scene (menus, text, HUD). The renderer does not build UI.
//! The caller passes the output of its own UI library (or its own drawing code) as triangles and textures.
//!
//! Contract
//! - Position: logical coordinates, origin at top left. Multiply by `Frame::scale` to get pixels.
//! - Color: sRGB gamma, 8 bits, premultiplied alpha. Textures (RGBA8) use the same format.
//! - Output is vertex color x texture color. To fill with color only, use a texture that contains a white pixel and that pixel's uv.
//! - The caller chooses texture ids (`TexId`) and creates and updates textures with `TexWrite`. `free` deletes textures after drawing.
//! - No allocation inside a frame: vertex and index buffers grow only when they are too small.
use bytemuck::{Pod, Zeroable};
use std::collections::HashMap;
use std::ops::Range;

/// Vertex: position (logical coordinates), texture coordinates, color (sRGB, premultiplied alpha)
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug, Default)]
pub struct Vertex { pub pos: [f32; 2], pub uv: [f32; 2], pub color: [u8; 4] }

/// Texture id (chosen by the caller)
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TexId(pub u64);

/// One draw: one texture, one clip rectangle
#[derive(Clone, Debug)]
pub struct Draw {
    pub tex: TexId,
    /// Clip rectangle \[left, top, right, bottom\] (logical coordinates)
    pub clip: [f32; 4],
    /// Range in `Frame::indices`
    pub indices: Range<u32>,
    /// Vertex offset added to the indices
    pub base_vertex: i32,
}

/// Texture create/update
pub struct TexWrite<'a> {
    pub id: TexId,
    /// Some(size) = create a new texture of this size and fill (pos, size). None = update only (pos, size) of the existing texture
    pub full: Option<[u32; 2]>,
    pub pos: [u32; 2],
    pub size: [u32; 2],
    /// RGBA8, no padding between rows (size.0 x size.1 x 4)
    pub rgba: &'a [u8],
    /// Linear filtering when scaling (false = nearest pixel)
    pub linear: bool,
}

/// Overlay content for one frame
pub struct Frame<'a> {
    pub verts: &'a [Vertex],
    pub indices: &'a [u32],
    pub draws: &'a [Draw],
    pub writes: &'a [TexWrite<'a>],
    pub free: &'a [TexId],
    /// Logical coordinates -> pixels scale (usually the window's device scale factor)
    pub scale: f32,
}

const WGSL: &str = r#"
struct Locals { size: vec2<f32>, scale: f32, _pad: f32 };
@group(0) @binding(0) var<uniform> L: Locals;
@group(1) @binding(0) var t: texture_2d<f32>;
@group(1) @binding(1) var s: sampler;
struct VO { @builtin(position) p: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) c: vec4<f32> };
@vertex fn vs(@location(0) pos: vec2<f32>, @location(1) uv: vec2<f32>, @location(2) c: vec4<f32>) -> VO {
    let px = pos * L.scale;
    var o: VO;
    o.p = vec4<f32>(2.0 * px.x / L.size.x - 1.0, 1.0 - 2.0 * px.y / L.size.y, 0.0, 1.0);
    o.uv = uv; o.c = c;
    return o;
}
fn lin(c: vec3<f32>) -> vec3<f32> { return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c < vec3<f32>(0.04045)); }
// Multiply and blend in gamma space (UI colors appear exactly as designed)
@fragment fn fs_gamma(i: VO) -> @location(0) vec4<f32> { return i.c * textureSample(t, s, i.uv); }
// sRGB surface: multiply in gamma, then output as linear (the surface converts back to gamma)
@fragment fn fs_srgb(i: VO) -> @location(0) vec4<f32> { let g = i.c * textureSample(t, s, i.uv); return vec4<f32>(lin(g.rgb), g.a); }
"#;

struct Tex { tex: wgpu::Texture, bg: wgpu::BindGroup, size: [u32; 2], linear: bool }

/// Overlay GPU side (shared by the loading screen and the renderer, so textures are not uploaded again)
pub(crate) struct Painter {
    pipe: wgpu::RenderPipeline,
    locals: wgpu::Buffer,
    locals_bg: wgpu::BindGroup,
    tex_bgl: wgpu::BindGroupLayout,
    smp: [wgpu::Sampler; 2],
    texs: HashMap<TexId, Tex>,
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
}

fn buf(device: &wgpu::Device, bytes: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some("overlay"), size: bytes.max(256), usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
}

impl Painter {
    pub(crate) fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let m = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("overlay"), source: wgpu::ShaderSource::Wgsl(WGSL.into()) });
        let lbgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("overlay locals"), entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None }] });
        let tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("overlay tex"), entries: &[
            wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
        ] });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("overlay"), bind_group_layouts: &[Some(&lbgl), Some(&tex_bgl)], immediate_size: 0 });
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: Some("overlay"), layout: Some(&layout),
            vertex: wgpu::VertexState { module: &m, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Vertex>() as u64, step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2, 2 => Unorm8x4] })] },
            fragment: Some(wgpu::FragmentState { module: &m, entry_point: Some(if format.has_srgb_suffix() { "fs_srgb" } else { "fs_gamma" }), compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, write_mask: wgpu::ColorWrites::ALL, blend: Some(wgpu::BlendState {
                    color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
                    alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::OneMinusDstAlpha, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add } }) })] }),
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() }, depth_stencil: None, multisample: Default::default(), multiview_mask: None, cache: None });
        let locals = buf(device, 16, wgpu::BufferUsages::UNIFORM);
        let locals_bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("overlay locals"), layout: &lbgl, entries: &[wgpu::BindGroupEntry { binding: 0, resource: locals.as_entire_binding() }] });
        let smp = [false, true].map(|lin| { let f = if lin { wgpu::FilterMode::Linear } else { wgpu::FilterMode::Nearest }; device.create_sampler(&wgpu::SamplerDescriptor { label: Some("overlay"), mag_filter: f, min_filter: f, ..Default::default() }) });
        Self { pipe, locals, locals_bg, tex_bgl, smp, texs: HashMap::new(), vbuf: buf(device, 1 << 16, wgpu::BufferUsages::VERTEX), ibuf: buf(device, 1 << 16, wgpu::BufferUsages::INDEX) }
    }

    /// Texture create/update (also called on frames that fail to acquire the surface: the caller sends only the changed parts, so updates must not be dropped)
    pub(crate) fn write_textures(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, f: &Frame) {
        for w in f.writes {
            if let Some(size) = w.full {
                let cur = self.texs.get(&w.id).map(|t| (t.size, t.linear));
                if cur != Some((size, w.linear)) {
                    let tex = device.create_texture(&wgpu::TextureDescriptor { texture_binding_view_dimension: None, label: Some("overlay"), size: wgpu::Extent3d { width: size[0].max(1), height: size[1].max(1), depth_or_array_layers: 1 },
                        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[] });
                    let view = tex.create_view(&Default::default());
                    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("overlay tex"), layout: &self.tex_bgl, entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.smp[w.linear as usize]) } ] });
                    self.texs.insert(w.id, Tex { tex, bg, size, linear: w.linear });
                }
            }
            let Some(t) = self.texs.get(&w.id) else { continue };
            if w.size[0] == 0 || w.size[1] == 0 || w.pos[0] + w.size[0] > t.size[0] || w.pos[1] + w.size[1] > t.size[1] || w.rgba.len() < (w.size[0] * w.size[1] * 4) as usize { continue; }
            queue.write_texture(wgpu::TexelCopyTextureInfo { texture: &t.tex, mip_level: 0, origin: wgpu::Origin3d { x: w.pos[0], y: w.pos[1], z: 0 }, aspect: wgpu::TextureAspect::All },
                w.rgba, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w.size[0] * 4), rows_per_image: Some(w.size[1]) },
                wgpu::Extent3d { width: w.size[0], height: w.size[1], depth_or_array_layers: 1 });
        }
    }

    /// Vertices and indices to the GPU (before drawing, in the same frame)
    pub(crate) fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, f: &Frame, size: (u32, u32)) {
        queue.write_buffer(&self.locals, 0, bytemuck::cast_slice(&[size.0 as f32, size.1 as f32, f.scale, 0.0]));
        let vb: &[u8] = bytemuck::cast_slice(f.verts);
        let ib: &[u8] = bytemuck::cast_slice(f.indices);
        if vb.len() as u64 > self.vbuf.size() { self.vbuf = buf(device, (vb.len() as u64).next_power_of_two(), wgpu::BufferUsages::VERTEX); }
        if ib.len() as u64 > self.ibuf.size() { self.ibuf = buf(device, (ib.len() as u64).next_power_of_two(), wgpu::BufferUsages::INDEX); }
        if !vb.is_empty() { queue.write_buffer(&self.vbuf, 0, vb); }
        if !ib.is_empty() { queue.write_buffer(&self.ibuf, 0, ib); }
    }

    /// Draw the overlay (surface size = size in pixels)
    pub(crate) fn draw(&self, rp: &mut wgpu::RenderPass<'_>, f: &Frame, size: (u32, u32)) {
        if f.draws.is_empty() || f.indices.is_empty() { return; }
        rp.set_pipeline(&self.pipe);
        rp.set_bind_group(0, &self.locals_bg, &[]);
        rp.set_vertex_buffer(0, self.vbuf.slice(..(std::mem::size_of_val(f.verts) as u64).max(4)));
        rp.set_index_buffer(self.ibuf.slice(..(std::mem::size_of_val(f.indices) as u64).max(4)), wgpu::IndexFormat::Uint32);
        let (sw, sh) = (size.0 as f32, size.1 as f32);
        for d in f.draws {
            let Some(t) = self.texs.get(&d.tex) else { continue };
            if d.indices.end as usize > f.indices.len() || d.indices.is_empty() { continue; }
            let x0 = (d.clip[0] * f.scale).round().clamp(0.0, sw); let y0 = (d.clip[1] * f.scale).round().clamp(0.0, sh);
            let x1 = (d.clip[2] * f.scale).round().clamp(x0, sw); let y1 = (d.clip[3] * f.scale).round().clamp(y0, sh);
            if x1 - x0 < 1.0 || y1 - y0 < 1.0 { continue; }
            rp.set_scissor_rect(x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32);
            rp.set_bind_group(1, &t.bg, &[]);
            rp.draw_indexed(d.indices.clone(), d.base_vertex, 0..1);
        }
        rp.set_scissor_rect(0, 0, size.0, size.1);
    }

    /// Show an existing texture under `id` (a live screen, through a non-sRGB view so it reads display values like the overlay's own textures)
    pub(crate) fn put_view(&mut self, device: &wgpu::Device, id: TexId, tex: &wgpu::Texture, view: &wgpu::TextureView) {
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("overlay screen"), layout: &self.tex_bgl, entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.smp[1]) } ] });
        self.texs.insert(id, Tex { tex: tex.clone(), bg, size: [tex.width(), tex.height()], linear: true });
    }

    /// Delete textures after drawing
    pub(crate) fn free(&mut self, f: &Frame) { for id in f.free { self.texs.remove(id); } }

    /// One overlay pass (load = clear color for the background; None = draw over existing content)
    pub(crate) fn pass(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, size: (u32, u32), f: &Frame, clear: Option<[f32; 3]>) {
        self.write_textures(device, queue, f);
        self.upload(device, queue, f, size);
        {
            let load = match clear { Some(c) => wgpu::LoadOp::Clear(wgpu::Color { r: c[0] as f64, g: c[1] as f64, b: c[2] as f64, a: 1.0 }), None => wgpu::LoadOp::Load };
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor { multiview_mask: None, label: Some("overlay"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None, view, resolve_target: None, ops: wgpu::Operations { load, store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None });
            self.draw(&mut rp, f, size);
        }
        self.free(f);
    }
}
