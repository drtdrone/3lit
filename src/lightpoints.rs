//! Light points: glow sprites for many small lamps seen from afar (street lamps, runway and approach lights, car head and
//! tail lights, beacons). Each point is a camera-facing disc added to the scene colour, depth-tested against the scene, dimmed by
//! fog, and never drawn smaller than `min_px` pixels, so distant lamps stay visible as in a night photograph. Directional points
//! (`dir` not zero) are dark behind their cone and brighter toward their axis. Brightness per point can change every frame
//! (`Renderer::update_light_point_intensity`, e.g. flasher sequences) and a whole batch follows its glow channel
//! (`Renderer::set_glow_gain`). They do not light the scene: use `Renderer::set_lights` for the few lamps that must.
//! Drawn after blended materials and particles, one instanced draw per batch; points behind the camera or fully dark are dropped
//! on the GPU (no CPU work per frame).
use bytemuck::{Pod, Zeroable};

/// One light point
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightPoint {
    /// World position \[m\]
    pub pos: [f32; 3],
    /// Linear colour (scene units, like `Light::color` × intensity); multiplied by the per-point intensity
    pub color: [f32; 3],
    /// Glow radius \[m\]: the disc covers `size_m` metres around the lamp when that is larger than `min_px`
    pub size_m: f32,
    /// Smallest glow radius on screen \[px\]
    pub min_px: f32,
    /// Axis of a directional light (unit or zero; zero = the same in all directions)
    pub dir: [f32; 3],
    /// Cone \[cos inner, cos outer\] of a directional light: full brightness inside the inner cosine, dark outside the outer one
    pub cone: [f32; 2],
    /// Directional gain toward the axis: `axis_min + (1 − axis_min) · f²` with f = cosine to the axis (1 = flat inside the cone)
    pub axis_min: f32,
    /// Smallest dimming of a point drawn larger than its true size (0..1): far points fade with their true size down to this
    pub far_min: f32,
    /// Flash star growth (0 = plain glow). Above 0 the per-point intensity, read as a flash level 0..1, also grows the glow by
    /// `1 + star · level` (capped at 300 px) and adds thin diffraction rays along the screen axes (long) and diagonals (short),
    /// the look of a strobe caught by a camera. Approach-light flashers use 11. The core keeps its size so the flash reads as rays, not a blob
    pub star: f32,
}

impl Default for LightPoint {
    fn default() -> Self { Self { pos: [0.0; 3], color: [1.0; 3], size_m: 0.5, min_px: 3.0, dir: [0.0; 3], cone: [0.2, 0.02], axis_min: 1.0, far_min: 0.35, star: 0.0 } }
}

/// Batch handle (`Renderer::add_light_points`)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LightPointsId(pub(crate) u32);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Gpu { p: [f32; 4], c: [f32; 4], d: [f32; 4], k: [f32; 4] }

struct Batch { id: u32, n: u32, ints: wgpu::Buffer, /** One per [`Side`] */ bg: [wgpu::BindGroup; 3] }

/// Which points of the batches to draw: all, or those below / above the cloud base (drawn before / after the clouds when seen from above)
#[derive(Clone, Copy)]
pub(crate) enum Side { All, Low, High }

struct Kit { pipe: wgpu::RenderPipeline, bgl: wgpu::BindGroupLayout }

#[derive(Default)]
pub struct LightPoints { kit: Option<Kit>, batches: Vec<Batch>, next: u32 }

impl LightPoints {
    pub fn is_empty(&self) -> bool { self.batches.iter().all(|b| b.n == 0) }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add(&mut self, device: &wgpu::Device, frame_bgl: &wgpu::BindGroupLayout, shader_src: &str, format: wgpu::TextureFormat, msaa: u32,
                      depth: wgpu::TextureFormat, points: &[LightPoint], ch: u8) -> LightPointsId {
        use wgpu::util::DeviceExt;
        let kit = self.kit.get_or_insert_with(|| Kit::new(device, frame_bgl, shader_src, format, msaa, depth));
        let g: Vec<Gpu> = points.iter().map(|q| Gpu {
            p: [q.pos[0], q.pos[1], q.pos[2], q.size_m.max(0.0)],
            c: [q.color[0], q.color[1], q.color[2], q.min_px.max(0.0)],
            d: [q.dir[0], q.dir[1], q.dir[2], q.axis_min.clamp(0.0, 1.0)],
            k: [q.cone[0], q.cone[1].min(q.cone[0] - 1e-4), q.far_min.clamp(0.0, 1.0), q.star.max(0.0)],
        }).collect();
        let one = [Gpu::zeroed()];
        let pts = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("light-points"), contents: bytemuck::cast_slice(if g.is_empty() { &one } else { &g }), usage: wgpu::BufferUsages::STORAGE });
        let ones = vec![1.0f32; points.len().max(1)];
        let ints = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("light-points-intensity"), contents: bytemuck::cast_slice(&ones), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST });
        let bg = [0.0f32, 1.0, 2.0].map(|side| {
            let u = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("light-points-u"), usage: wgpu::BufferUsages::UNIFORM,
                contents: bytemuck::cast_slice(&[ch.min(crate::render::GLOW_CHANNELS as u8 - 1) as f32, side, crate::clouds::Clouds::BASE, 0.0]) });
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("light-points"), layout: &kit.bgl, entries: &[
                wgpu::BindGroupEntry { binding: 40, resource: pts.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 41, resource: ints.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 42, resource: u.as_entire_binding() }] })
        });
        let id = self.next;
        self.next += 1;
        self.batches.push(Batch { id, n: points.len() as u32, ints, bg });
        LightPointsId(id)
    }

    /// Sets the intensity of points `offset..offset + v.len()` (1 = as given). Returns false for an unknown batch or a range past its end
    pub(crate) fn set_intensity(&self, queue: &wgpu::Queue, id: LightPointsId, offset: u32, v: &[f32]) -> bool {
        let Some(b) = self.batches.iter().find(|b| b.id == id.0) else { return false };
        if offset as u64 + v.len() as u64 > b.n as u64 { return false; }
        if !v.is_empty() { queue.write_buffer(&b.ints, offset as u64 * 4, bytemuck::cast_slice(v)); }
        true
    }

    pub(crate) fn remove(&mut self, id: LightPointsId) { self.batches.retain(|b| b.id != id.0); }

    /// Draws every batch (frame values must be bound at group 0)
    pub(crate) fn draw(&self, rp: &mut wgpu::RenderPass, side: Side) {
        let Some(kit) = &self.kit else { return };
        rp.set_pipeline(&kit.pipe);
        for b in self.batches.iter().filter(|b| b.n > 0) {
            rp.set_bind_group(1, &b.bg[side as usize], &[]);
            rp.draw(0..4, 0..b.n);
        }
    }
}

impl Kit {
    fn new(device: &wgpu::Device, frame_bgl: &wgpu::BindGroupLayout, shader_src: &str, format: wgpu::TextureFormat, msaa: u32, depth: wgpu::TextureFormat) -> Self {
        let st = |n: u32| wgpu::BindGroupLayoutEntry { binding: n, visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("light-points"), entries: &[st(40), st(41),
            wgpu::BindGroupLayoutEntry { binding: 42, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None }] });
        let src = format!("{shader_src}\n{}", include_str!("lightpoints.wgsl"));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("light-points"), source: wgpu::ShaderSource::Wgsl(src.into()) });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(frame_bgl), Some(&bgl)], immediate_size: 0 });
        let add = wgpu::BlendState { color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add } };
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: Some("light-points"), layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_point"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_point"), compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: Some(add), write_mask: wgpu::ColorWrites::COLOR })] }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState { format: depth, depth_write_enabled: Some(false), depth_compare: Some(wgpu::CompareFunction::GreaterEqual), stencil: Default::default(), bias: Default::default() }),
            multisample: wgpu::MultisampleState { count: msaa, ..Default::default() }, multiview_mask: None, cache: None });
        Kit { pipe, bgl }
    }
}
