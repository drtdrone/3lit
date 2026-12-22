//! Tree impostor baking: per species, four variants drawn into one square image as hemi-octahedral 8 x 8 directions, 64 or 96 pixels each by quality tier
//! (`Quality::imp_cell`; 1024² = 5.6 MB or 1536² = 12.6 MB with mipmaps).
//! A second image of half that side (a quarter of the memory) holds the average leaf normal in tree body coordinates, xyz * 0.5 + 0.5 with
//! coverage in alpha: shorter vectors where the leaves under a pixel face different ways. It gives far crowns their light and dark clumps.
//! Drawn directly on the renderer's device and used as a material texture as is (no CPU readback). Mipmaps are also built on the GPU:
//! the previous level is filtered with a \[1, 3, 3, 1\] / 8 triangle filter on values without sRGB decoding (same formula as the image crate Triangle half-size; at the edges, outside cells are dropped and the weights renormalized).
//! If an output folder is given (Diag::impostor_dump), baked images are saved as `<folder>/imp_<species>.png` (CPU readback only then).
use crate::scene::{ImpBake, Vertex};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

/// Impostor layout: 8 x 8 directions; image side = 2 x 8 x cell size (the shader reads it from the image)
pub(crate) const IMP_F: u32 = 8;

const BAKE_WGSL: &str = r#"
struct U { vp: mat4x4<f32> };
@group(0) @binding(0) var<uniform> u: U;
struct M { mode: vec4<f32> };
@group(1) @binding(0) var<uniform> m: M;
@group(1) @binding(1) var t: texture_2d<f32>;
@group(1) @binding(2) var s: sampler;
struct O { @builtin(position) p: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) ao: f32, @location(2) z: f32, @location(3) n: vec3<f32> };
@vertex fn vs(@location(0) pos: vec3<f32>, @location(1) nrm: vec3<f32>, @location(2) uv: vec2<f32>, @location(7) col: vec4<f32>) -> O {
  var o: O; o.p = u.vp * vec4<f32>(pos, 1.0); o.uv = uv; o.ao = col.a; o.z = pos.z; o.n = nrm; return o;
}
// Unlit: base color x baked shading, alpha 1 (mip average = color x coverage). Leaves raise alpha per mip level for the cut 
// Below ground (roots under the trunk base) is not baked: impostors have no depth, so it would show as a black blob above the ground
fn cut(i: O) -> vec4<f32> {
  let c = textureSample(t, s, i.uv);
  let sz = vec2<f32>(textureDimensions(t));
  let mip = max(0.0, log2(max(length(dpdx(i.uv * sz)), length(dpdy(i.uv * sz)))));
  if (i.z < 0.0 || (m.mode.x > 0.5 && c.a * (1.0 + mip * 0.35) < 0.45)) { discard; }
  return c;
}
@fragment fn fs(i: O) -> @location(0) vec4<f32> {
  let c = cut(i);
  if (m.mode.x > 0.5) {
    return vec4<f32>(c.rgb * (0.62 + 0.38 * i.ao) * 1.15, 1.0);
  }
  return vec4<f32>(c.rgb * (0.62 + 0.38 * i.ao), 1.0);
}
// Normals: toward the viewer on both sides of a leaf, as the leaf mesh is lit
@fragment fn fs_n(i: O, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
  _ = cut(i);
  return vec4<f32>(normalize(i.n) * select(-0.5, 0.5, ff) + 0.5, 1.0);
}
"#;



pub(crate) struct ImpostorBaker { pipe: wgpu::RenderPipeline, pipe_n: wgpu::RenderPipeline, bgl0: wgpu::BindGroupLayout, bgl1: wgpu::BindGroupLayout, smp: wgpu::Sampler, mip: super::mip::MipGen }

impl ImpostorBaker {
    pub fn new(device: &wgpu::Device) -> Self {
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("bake"), source: wgpu::ShaderSource::Wgsl(BAKE_WGSL.into()) });
        let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: None }, count: None }] });
        let bgl1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[
            wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None }] });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl0), Some(&bgl1)], immediate_size: 0 });
        let mk = |entry: &str, format: wgpu::TextureFormat| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: Some("bake"), layout: Some(&pl),
            vertex: wgpu::VertexState { module: &sm, entry_point: Some("vs"), compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<Vertex>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 7 => Float32x4] })] },
            fragment: Some(wgpu::FragmentState { module: &sm, entry_point: Some(entry), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState { format: wgpu::TextureFormat::Depth32Float, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Less), stencil: Default::default(), bias: Default::default() }),
            multisample: Default::default(), multiview_mask: None, cache: None });
        let (pipe, pipe_n) = (mk("fs", wgpu::TextureFormat::Rgba8UnormSrgb), mk("fs_n", wgpu::TextureFormat::Rgba8Unorm));
        let smp = device.create_sampler(&wgpu::SamplerDescriptor { address_mode_u: wgpu::AddressMode::Repeat, address_mode_v: wgpu::AddressMode::Repeat, mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, mipmap_filter: wgpu::MipmapFilterMode::Linear, anisotropy_clamp: 8, ..Default::default() });
        let mip = super::mip::MipGen::new(device);
        ImpostorBaker { pipe, pipe_n, bgl0, bgl1, smp, mip }
    }

    /// One impostor: color image and normal image (with mipmaps). bark, leaf = bark and leaf material textures uploaded with the scene, cell = pixels per direction
    #[allow(clippy::too_many_arguments)]
    pub fn bake(&self, device: &wgpu::Device, queue: &wgpu::Queue, b: &ImpBake, bark: &wgpu::TextureView, leaf: &wgpu::TextureView, cell: u32, dump: Option<&std::path::Path>) -> (wgpu::TextureView, wgpu::TextureView) {
        let size = 2 * IMP_F * cell;
        let ext = wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 };
        let target = |label: &'static str, side: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages| device.create_texture(&wgpu::TextureDescriptor { texture_binding_view_dimension: None, label: Some(label),
            size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 }, mip_level_count: if format == wgpu::TextureFormat::Depth32Float { 1 } else { 32 - side.leading_zeros() }, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format, usage: usage | wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: if format == wgpu::TextureFormat::Rgba8UnormSrgb { &[wgpu::TextureFormat::Rgba8Unorm] } else { &[] } });
        let color = target("impostor", size, wgpu::TextureFormat::Rgba8UnormSrgb, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC);
        let normal = target("impostor-normal", size / 2, wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureUsages::TEXTURE_BINDING);
        // A camera per cell (256-byte entries)
        let n = b.vars.len() * (IMP_F * IMP_F) as usize;
        let mut ub = vec![0u8; n * 256];
        for (v, var) in b.vars.iter().enumerate() {
            let (half, cy) = (var.half, var.cy);
            for j in 0..IMP_F { for i in 0..IMP_F {
                let (u, w) = ((i as f32 + 0.5) / IMP_F as f32 * 2.0 - 1.0, (j as f32 + 0.5) / IMP_F as f32 * 2.0 - 1.0);
                let (x3, z3) = ((u + w) * 0.5, (u - w) * 0.5);
                let y3 = 1.0 - x3.abs() - z3.abs();
                let d = Vec3::new(x3, -z3, y3).normalize(); // Y-up body coordinates -> ENU
                let up = if d.z > 0.999 { Vec3::Y } else { Vec3::Z };
                let c = Vec3::new(0.0, 0.0, cy);
                let vp = Mat4::orthographic_rh(-half, half, -half, half, 0.1, 200.0) * Mat4::look_at_rh(c + d * 100.0, c, up);
                let k = (v * (IMP_F * IMP_F) as usize + (j * IMP_F + i) as usize) * 256;
                ub[k..k + 64].copy_from_slice(bytemuck::cast_slice(&vp.to_cols_array()));
            } }
        }
        let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &ub, usage: wgpu::BufferUsages::UNIFORM });
        let bg0 = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.bgl0, entries: &[wgpu::BindGroupEntry { binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &ubuf, offset: 0, size: std::num::NonZeroU64::new(64) }) }] });
                let mat = |mode: f32, tv: &wgpu::TextureView| {
            let mb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&[mode, 0.0, 0.0, 0.0f32]), usage: wgpu::BufferUsages::UNIFORM });
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.bgl1, entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: mb.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(tv) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.smp) }] })
        };
        let (mw, ml) = (mat(0.0, bark), mat(1.0, leaf));
        let bufs: Vec<_> = b.vars.iter().map(|var| [&var.wood, &var.leaf].map(|(vs, ix)| (
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(vs), usage: wgpu::BufferUsages::VERTEX }),
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(ix), usage: wgpu::BufferUsages::INDEX }), ix.len() as u32))).collect();
        let mut enc = device.create_command_encoder(&Default::default());
        for (tex, pipe, cell) in [(&color, &self.pipe, cell), (&normal, &self.pipe_n, cell / 2)] {
            let cv = tex.create_view(&wgpu::TextureViewDescriptor { mip_level_count: Some(1), ..Default::default() });
            let dv = target("impostor-depth", tex.width(), wgpu::TextureFormat::Depth32Float, wgpu::TextureUsages::empty()).create_view(&Default::default());
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor { multiview_mask: None, label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None, view: &cv, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &dv, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }), stencil_ops: None }),
                timestamp_writes: None, occlusion_query_set: None });
            rp.set_pipeline(pipe);
            for (v, b) in bufs.iter().enumerate() {
                for j in 0..IMP_F { for i in 0..IMP_F {
                    let (x, y) = ((v as u32 % 2) * IMP_F * cell + i * cell, (v as u32 / 2) * IMP_F * cell + j * cell);
                    rp.set_viewport(x as f32, y as f32, cell as f32, cell as f32, 0.0, 1.0);
                    rp.set_scissor_rect(x, y, cell, cell);
                    rp.set_bind_group(0, &bg0, &[((v as u32 * IMP_F * IMP_F) + j * IMP_F + i) * 256]);
                    for (k, (vb, ib, ni)) in b.iter().enumerate() {
                        if *ni == 0 { continue; }
                        rp.set_bind_group(1, if k == 0 { &mw } else { &ml }, &[]);
                        rp.set_vertex_buffer(0, vb.slice(..)); rp.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                        rp.draw_indexed(0..*ni, 0, 0..1);
                    }
                } }
            }
        }
        // Mipmaps: read the previous level and halve it (view without sRGB decoding)
        self.mip.record(device, &mut enc, &color, color.mip_level_count());
        self.mip.record(device, &mut enc, &normal, normal.mip_level_count());
        let dump_dir = dump;
        let dump = dump_dir.map(|_| {
            let rb = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (size * size * 4) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
            enc.copy_texture_to_buffer(wgpu::TexelCopyTextureInfo { texture: &color, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                wgpu::TexelCopyBufferInfo { buffer: &rb, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(size * 4), rows_per_image: Some(size) } }, ext);
            rb
        });
        queue.submit([enc.finish()]);
        if let Some(rb) = dump {
            rb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            let px = rb.slice(..).get_mapped_range().expect("map readback buffer").to_vec();
            if let Some(d) = dump_dir { let _ = image::save_buffer(d.join(format!("imp_{}.png", b.name)), &px, size, size, image::ExtendedColorType::Rgba8); }
        }
        (color.create_view(&Default::default()), normal.create_view(&Default::default()))
    }
}
