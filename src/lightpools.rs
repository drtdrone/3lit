//! Light pools: the soft patch of light a lamp throws on the ground or a wall below it (street lamps, apron and car park lights),
//! drawn as an additive square lying on the surface with a Gaussian falloff instead of a real light. Pools are depth-tested against
//! the scene and pulled slightly toward the camera so they do not fight with the surface they lie on; they fade with fog and
//! disappear beyond 2 km. A batch follows its glow channel (`Renderer::set_glow_gain`), and a batch whose channel gain is 0 is not
//! drawn at all (no cost by day). Per-pool brightness can change every frame (`Renderer::update_light_pool_intensity`).
//! They add light regardless of the surface colour (like a glow), and do not cast shadows: use `Renderer::set_lights` for the few
//! lamps that must light objects. Drawn after opaque materials, grass and clouds, before blended materials.
use bytemuck::{Pod, Zeroable};

/// One light pool
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightPool {
    /// Centre on the surface \[m\]
    pub pos: [f32; 3],
    /// Surface normal (unit; up = \[0, 0, 1\])
    pub normal: [f32; 3],
    /// Half width of the square \[m\]: the light falls to 0 at this distance from the centre
    pub radius: f32,
    /// Linear colour added at the centre (scene units)
    pub color: [f32; 3],
    /// Multiplies `color` (per-pool intensity starts here; `update_light_pool_intensity` multiplies it further)
    pub intensity: f32,
}

impl Default for LightPool {
    fn default() -> Self { Self { pos: [0.0; 3], normal: [0.0, 0.0, 1.0], radius: 6.0, color: [1.0, 0.8, 0.55], intensity: 0.08 } }
}

/// Batch handle (`Renderer::add_light_pools`)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LightPoolsId(pub(crate) u32);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Gpu { p: [f32; 4], n: [f32; 4], c: [f32; 4] }

struct Batch { id: u32, n: u32, ch: usize, ints: wgpu::Buffer, bg: wgpu::BindGroup, _pts: wgpu::Buffer, _u: wgpu::Buffer }

struct Kit { pipe: wgpu::RenderPipeline, bgl: wgpu::BindGroupLayout }

#[derive(Default)]
pub struct LightPools { kit: Option<Kit>, batches: Vec<Batch>, next: u32 }

impl LightPools {
    /// True when nothing would be drawn with these channel gains (no batch, or every batch on a channel turned to 0)
    pub fn is_dark(&self, glow: &[[f32; 4]; 4]) -> bool { self.batches.iter().all(|b| b.n == 0 || gain(glow, b.ch) <= 0.0) }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add(&mut self, device: &wgpu::Device, frame_bgl: &wgpu::BindGroupLayout, shader_src: &str, format: wgpu::TextureFormat, msaa: u32,
                      depth: wgpu::TextureFormat, pools: &[LightPool], ch: u8) -> LightPoolsId {
        use wgpu::util::DeviceExt;
        let kit = self.kit.get_or_insert_with(|| Kit::new(device, frame_bgl, shader_src, format, msaa, depth));
        let g: Vec<Gpu> = pools.iter().map(|q| {
            let l = (q.normal[0] * q.normal[0] + q.normal[1] * q.normal[1] + q.normal[2] * q.normal[2]).sqrt();
            let n = if l > 1e-6 { [q.normal[0] / l, q.normal[1] / l, q.normal[2] / l] } else { [0.0, 0.0, 1.0] };
            let k = q.intensity.max(0.0);
            Gpu { p: [q.pos[0], q.pos[1], q.pos[2], q.radius.max(0.0)], n: [n[0], n[1], n[2], 0.0], c: [q.color[0] * k, q.color[1] * k, q.color[2] * k, 0.0] }
        }).collect();
        let one = [Gpu::zeroed()];
        let pts = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("light-pools"), contents: bytemuck::cast_slice(if g.is_empty() { &one } else { &g }), usage: wgpu::BufferUsages::STORAGE });
        let ones = vec![1.0f32; pools.len().max(1)];
        let ints = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("light-pools-intensity"), contents: bytemuck::cast_slice(&ones), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST });
        let ch = ch.min(crate::render::GLOW_CHANNELS as u8 - 1);
        let u = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("light-pools-u"), contents: bytemuck::cast_slice(&[ch as f32, 0.0, 0.0, 0.0]), usage: wgpu::BufferUsages::UNIFORM });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("light-pools"), layout: &kit.bgl, entries: &[
            wgpu::BindGroupEntry { binding: 43, resource: pts.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 44, resource: ints.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 45, resource: u.as_entire_binding() }] });
        let id = self.next;
        self.next += 1;
        self.batches.push(Batch { id, n: pools.len() as u32, ch: ch as usize, ints, bg, _pts: pts, _u: u });
        LightPoolsId(id)
    }

    /// Sets the intensity of pools `offset..offset + v.len()` (1 = as given). Returns false for an unknown batch or a range past its end
    pub(crate) fn set_intensity(&self, queue: &wgpu::Queue, id: LightPoolsId, offset: u32, v: &[f32]) -> bool {
        let Some(b) = self.batches.iter().find(|b| b.id == id.0) else { return false };
        if offset as u64 + v.len() as u64 > b.n as u64 { return false; }
        if !v.is_empty() { queue.write_buffer(&b.ints, offset as u64 * 4, bytemuck::cast_slice(v)); }
        true
    }

    pub(crate) fn remove(&mut self, id: LightPoolsId) { self.batches.retain(|b| b.id != id.0); }

    /// Draws every batch whose channel gain is above 0 (frame values must be bound at group 0)
    pub(crate) fn draw(&self, rp: &mut wgpu::RenderPass, glow: &[[f32; 4]; 4]) {
        let Some(kit) = &self.kit else { return };
        let mut set = false;
        for b in self.batches.iter().filter(|b| b.n > 0 && gain(glow, b.ch) > 0.0) {
            if !set { rp.set_pipeline(&kit.pipe); set = true; }
            rp.set_bind_group(1, &b.bg, &[]);
            rp.draw(0..4, 0..b.n);
        }
    }
}

fn gain(glow: &[[f32; 4]; 4], ch: usize) -> f32 { if ch == 0 { 1.0 } else { glow[ch / 4][ch % 4] } }

impl Kit {
    fn new(device: &wgpu::Device, frame_bgl: &wgpu::BindGroupLayout, shader_src: &str, format: wgpu::TextureFormat, msaa: u32, depth: wgpu::TextureFormat) -> Self {
        let st = |n: u32| wgpu::BindGroupLayoutEntry { binding: n, visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("light-pools"), entries: &[st(43), st(44),
            wgpu::BindGroupLayoutEntry { binding: 45, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None }] });
        let src = format!("{shader_src}\n{}", include_str!("lightpools.wgsl"));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("light-pools"), source: wgpu::ShaderSource::Wgsl(src.into()) });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(frame_bgl), Some(&bgl)], immediate_size: 0 });
        let add = wgpu::BlendState { color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add } };
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: Some("light-pools"), layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_pool"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_pool"), compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: Some(add), write_mask: wgpu::ColorWrites::COLOR })] }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState { format: depth, depth_write_enabled: Some(false), depth_compare: Some(wgpu::CompareFunction::GreaterEqual), stencil: Default::default(), bias: Default::default() }),
            multisample: wgpu::MultisampleState { count: msaa, ..Default::default() }, multiview_mask: None, cache: None });
        Kit { pipe, bgl }
    }
}
