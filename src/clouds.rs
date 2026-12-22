// Volumetric clouds layer (shader src/clouds.wgsl). The caller passes the 3D noise texture (scene::CloudNoise).
// Quality tiers: none on low, medium 1/4 resolution 32 steps (2 toward the sun), high 1/2 · 48 (4), native 1/2 · 64 (6).
// Limits: no frame splitting (ray march every cell each frame, temporal accumulation exists), ground occlusion uses a depth test instead of the heightmap, no cloud shadows on the ground.

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CloudU {
    pub inv_vp: [[f32; 4]; 4], pub view_proj: [[f32; 4]; 4], pub prev_vp: [[f32; 4]; 4], pub cam: [f32; 4], pub sun_dir: [f32; 4], pub sun_col: [f32; 4],
    pub amb_top: [f32; 4], pub amb_bot: [f32; 4], pub layer: [f32; 4], pub wind: [f32; 4], pub cfg: [f32; 4], pub cfg2: [f32; 4], pub size: [f32; 4],
}

struct Tier { div: u32, steps: f32, lsteps: f32 }
fn tier(q: &str) -> Option<Tier> {
    match q { "medium" => Some(Tier { div: 4, steps: 32.0, lsteps: 2.0 }), "high" => Some(Tier { div: 2, steps: 28.0, lsteps: 3.0 }), "native" => Some(Tier { div: 2, steps: 64.0, lsteps: 6.0 }), _ => None }
}
const BASE: f32 = 1000.0;
const THICK: f32 = 550.0;
const SIGMA: f32 = 0.06;
const MAX_DIST: f32 = 30000.0;
const LIGHT: f32 = 0.55;
/// Weight of the previous frame in the blend
const TAA: f32 = 0.85;

pub struct Clouds {
    tier: Tier,
    pub u: CloudU,
    buf: wgpu::Buffer,
    march: wgpu::RenderPipeline,
    comp: wgpu::RenderPipeline,
    march_bgl: wgpu::BindGroupLayout,
    comp_bgl: wgpu::BindGroupLayout,
    w_view: wgpu::TextureView,
    s_view: wgpu::TextureView,
    s_rep: wgpu::Sampler,
    s_lin: wgpu::Sampler,
    /// Cloud texture size, (color, distance) textures, ray march and composite groups
    size: (u32, u32),
    /// Two sets (alternating current and previous frame): (color, distance, ray march group = reads the other set as the previous frame, composite group)
    tg: Vec<(wgpu::TextureView, wgpu::TextureView, wgpu::BindGroup, wgpu::BindGroup)>,
    frame: u32,
    hist: bool,
    /// Set ray-marched this frame (read by composite)
    cur: usize,
    /// Temporal accumulation on
    taa: bool,
}

impl Clouds {
    /// None if coverage is 0, quality tier is low, or there is no noise texture
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, noise: &crate::scene::CloudNoise, quality: &str, format: wgpu::TextureFormat, msaa: u32, depth: wgpu::TextureFormat, taa: bool) -> Option<Self> {
        let tier = tier(quality)?;
        let (w8, s8, thr) = (&noise.weather, &noise.shape, noise.threshold);
        if w8.len() != 512 * 512 || s8.len() != 64 * 64 * 64 { return None; }
        use wgpu::util::DeviceExt;
        let mk = |w: u32, h: u32, d: u32, dim, data: &[u8]| device.create_texture_with_data(queue, &wgpu::TextureDescriptor { texture_binding_view_dimension: None, label: Some("cloud-noise"), size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: d },
            mip_level_count: 1, sample_count: 1, dimension: dim, format: wgpu::TextureFormat::R8Unorm, usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[] },
            wgpu::util::TextureDataOrder::LayerMajor, data).create_view(&Default::default());
        let w_view = mk(512, 512, 1, wgpu::TextureDimension::D2, w8);
        let s_view = mk(64, 64, 64, wgpu::TextureDimension::D3, s8);
        let rep = wgpu::AddressMode::Repeat;
        let s_rep = device.create_sampler(&wgpu::SamplerDescriptor { address_mode_u: rep, address_mode_v: rep, address_mode_w: rep, mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        let s_lin = device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        let fs = wgpu::ShaderStages::FRAGMENT;
        let ub = wgpu::BindGroupLayoutEntry { binding: 0, visibility: fs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let tex = |b, dim, filt| wgpu::BindGroupLayoutEntry { binding: b, visibility: fs, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: filt }, view_dimension: dim, multisampled: false }, count: None };
        let smp = wgpu::BindGroupLayoutEntry { binding: 3, visibility: fs, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None };
        let d2 = wgpu::TextureViewDimension::D2;
        let smp8 = wgpu::BindGroupLayoutEntry { binding: 8, ..smp };
        let march_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("cloud-march"), entries: &[ub, tex(1, d2, true), tex(2, wgpu::TextureViewDimension::D3, true), smp, tex(6, d2, true), tex(7, d2, false), smp8] });
        let comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("cloud-comp"), entries: &[ub, smp, tex(4, d2, true), tex(5, d2, false)] });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("clouds"), source: wgpu::ShaderSource::Wgsl(include_str!("clouds.wgsl").into()) });
        let layout = |bgl: &wgpu::BindGroupLayout| device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(bgl)], immediate_size: 0 });
        let vs = wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] };
        let march = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: Some("cloud-march"), layout: Some(&layout(&march_bgl)), vertex: vs.clone(),
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_march"), compilation_options: Default::default(), targets: &[
                Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: None, write_mask: wgpu::ColorWrites::ALL }),
                Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba32Float, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
            primitive: Default::default(), depth_stencil: None, multisample: Default::default(), multiview_mask: None, cache: None });
        // Composite: color = S + scene x T (premultiplied blend), alpha unchanged. Depth = distance to cloud front (reverse-Z, passes if closer), no depth write
        let blend = wgpu::BlendState { color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::SrcAlpha, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add } };
        let comp = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: Some("cloud-comp"), layout: Some(&layout(&comp_bgl)), vertex: vs,
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_comp"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format, blend: Some(blend), write_mask: wgpu::ColorWrites::ALL })] }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState { format: depth, depth_write_enabled: Some(false), depth_compare: Some(wgpu::CompareFunction::GreaterEqual), stencil: Default::default(), bias: Default::default() }),
            multisample: wgpu::MultisampleState { count: msaa, ..Default::default() }, multiview_mask: None, cache: None });
        let mut u: CloudU = bytemuck::Zeroable::zeroed();
        u.layer = [BASE, BASE + THICK, thr, SIGMA];
        u.cfg = [tier.steps, tier.lsteps, MAX_DIST, 0.0];
        u.prev_vp = glam::Mat4::IDENTITY.to_cols_array_2d();
        let buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("cloud-u"), size: std::mem::size_of::<CloudU>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        Some(Self { tier, u, buf, march, comp, march_bgl, comp_bgl, w_view, s_view, s_rep, s_lin, size: (0, 0), tg: Vec::new(), frame: 0, hist: false, cur: 0, taa })
    }

    fn ensure(&mut self, device: &wgpu::Device, rs: (u32, u32)) {
        let sz = (rs.0.div_ceil(self.tier.div).max(1), rs.1.div_ceil(self.tier.div).max(1));
        if !self.tg.is_empty() && sz == self.size { return; }
        self.size = sz; self.hist = false;
        let mk = |format| device.create_texture(&wgpu::TextureDescriptor { texture_binding_view_dimension: None, label: Some("cloud"), size: wgpu::Extent3d { width: sz.0, height: sz.1, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[] }).create_view(&Default::default());
        let sets = [(mk(wgpu::TextureFormat::Rgba16Float), mk(wgpu::TextureFormat::Rgba32Float)), (mk(wgpu::TextureFormat::Rgba16Float), mk(wgpu::TextureFormat::Rgba32Float))];
        let tv = wgpu::BindingResource::TextureView;
        let e = |b, r| wgpu::BindGroupEntry { binding: b, resource: r };
        self.tg.clear();
        for k in 0..2 {
            let (col, dep) = &sets[k]; let (hc, hd) = &sets[1 - k];
            let mbg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.march_bgl, entries: &[e(0, self.buf.as_entire_binding()), e(1, tv(&self.w_view)), e(2, tv(&self.s_view)),
                e(3, wgpu::BindingResource::Sampler(&self.s_rep)), e(6, tv(hc)), e(7, tv(hd)), e(8, wgpu::BindingResource::Sampler(&self.s_lin))] });
            let cbg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.comp_bgl, entries: &[e(0, self.buf.as_entire_binding()), e(3, wgpu::BindingResource::Sampler(&self.s_lin)), e(4, tv(col)), e(5, tv(dep))] });
            self.tg.push((col.clone(), dep.clone(), mbg, cbg));
        }
    }

    /// Set frame values and ray march the clouds (before the scene pass). Sun, ambient and fog are the same as the scene frame values (frame).
    /// sun_col: sun color x intensity, hemi: hemisphere sky light (color x intensity), fog_sigma: exponential fog σ (0 if none), wind: drift \[m\]
    #[allow(clippy::too_many_arguments)]
    pub fn march(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, ts: Option<wgpu::RenderPassTimestampWrites>, rs: (u32, u32), view_proj: [[f32; 4]; 4], inv_vp: [[f32; 4]; 4], cam: [f32; 4],
                 sun_dir: [f32; 4], sun_col: [f32; 4], hemi: [f32; 4], fog_sigma: f32, wind: [f32; 2], checker: bool) {
        self.ensure(device, rs);
        let u = &mut self.u;
        if self.hist { u.prev_vp = u.view_proj; }
        // View direction comes from the inverse of the matrix with the camera position removed (f64): an inverse containing the absolute position loses precision in f32 and the direction jitters each frame (clouds shake and slide with the camera)
        let _ = inv_vp;
        let rel = glam::DMat4::from_cols_array_2d(&view_proj.map(|c| c.map(|x| x as f64))) * glam::DMat4::from_translation(glam::DVec3::new(cam[0] as f64, cam[1] as f64, cam[2] as f64));
        let inv_rel = rel.inverse().to_cols_array_2d().map(|c| c.map(|x| x as f32));
        u.inv_vp = inv_rel; u.view_proj = view_proj; u.cam = cam; u.sun_dir = sun_dir;
        u.sun_col = [sun_col[0] * LIGHT, sun_col[1] * LIGHT, sun_col[2] * LIGHT, 0.0];
        u.amb_top = [hemi[0] * 0.9, hemi[1] * 0.9, hemi[2] * 0.9, 0.0]; u.amb_bot = [hemi[0] * 0.4, hemi[1] * 0.4, hemi[2] * 0.4, 0.0];
        u.wind = [wind[0], wind[1], 0.0, 0.0]; u.cfg2 = [fog_sigma, if self.taa { TAA } else { 0.0 }, self.frame as f32, if self.hist { 1.0 } else { 0.0 }]; u.size = [self.size.0 as f32, self.size.1 as f32, if checker { 1.0 } else { 0.0 }, 0.0];
        queue.write_buffer(&self.buf, 0, bytemuck::bytes_of(&self.u));
        let (col, dep, mbg, _) = &self.tg[(self.frame & 1) as usize];
        let at = |v| Some(wgpu::RenderPassColorAttachment { depth_slice: None, view: v, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }), store: wgpu::StoreOp::Store } });
        let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor { multiview_mask: None, label: Some("cloud-march"), color_attachments: &[at(col), at(dep)], depth_stencil_attachment: None, timestamp_writes: ts, occlusion_query_set: None });
        rp.set_pipeline(&self.march); rp.set_bind_group(0, mbg, &[]); rp.draw(0..3, 0..1);
        drop(rp);
        self.cur = (self.frame & 1) as usize;
        self.hist = true; self.frame = self.frame.wrapping_add(1);
    }

    /// Composite inside the scene pass (changes group 0, so the caller must rebind the scene group)
    /// Height of the cloud base \[m\]: seen from above it the clouds lie in front of everything below
    pub const BASE: f32 = BASE;
    pub fn composite(&self, rp: &mut wgpu::RenderPass) {
        let Some((_, _, _, cbg)) = self.tg.get(self.cur) else { return };
        rp.set_pipeline(&self.comp); rp.set_bind_group(0, cbg, &[]); rp.draw(0..3, 0..1);
    }
}
