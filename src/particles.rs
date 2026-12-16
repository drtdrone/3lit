//! GPU particles: each system is a fixed ring of particle slots in a storage buffer. The caller spawns particles
//! (where, how fast, how long they live: rules belong to the application), a compute pass moves them every frame
//! (acceleration, linear drag toward the wind, a floor plane), and the scene pass draws them as camera-facing quads
//! after blended materials. Drawing does not sort: alpha and additive blending of small soft quads look right in any order.

/// One particle to spawn (ENU metres, seconds)
#[derive(Clone, Copy, Debug)]
pub struct Spawn {
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    /// Lifetime \[s\]
    pub life: f32,
    /// Size multiplier on top of Look::size
    pub size: f32,
}

/// How a system looks. Size and colour go linearly from birth to death
#[derive(Clone, Copy, Debug)]
pub struct Look {
    /// Diameter at birth and at death \[m\]
    pub size: [f32; 2],
    /// Linear RGB and alpha at birth and at death
    pub color: [[f32; 4]; 2],
    /// Stretch along the on-screen velocity \[s\] (length added = speed x stretch); 0 = round
    pub stretch: f32,
    /// 0 = colour as given (glow), 1 = lit by sun and sky (drops, dust)
    pub lit: f32,
    /// Additive blending (sparks, glow) instead of alpha blending
    pub additive: bool,
}

impl Default for Look {
    fn default() -> Self { Look { size: [0.05, 0.1], color: [[1.0; 4], [1.0, 1.0, 1.0, 0.0]], stretch: 0.0, lit: 1.0, additive: false } }
}

/// Forces on a system (applied on the GPU each frame)
#[derive(Clone, Copy, Debug)]
pub struct Forces {
    /// Acceleration \[m/s²\] (gravity is \[0, 0, -9.81\])
    pub accel: [f32; 3],
    /// Air velocity \[m/s\] the particles relax toward
    pub wind: [f32; 3],
    /// Drag rate \[1/s\]: velocity relative to the wind decays as exp(-drag t)
    pub drag: f32,
    /// Floor plane: (height \[m\], bounce). Bounce 0 kills particles that reach it
    pub floor: Option<(f32, f32)>,
}

impl Default for Forces {
    fn default() -> Self { Forces { accel: [0.0, 0.0, -9.81], wind: [0.0; 3], drag: 0.0, floor: None } }
}

/// Handle of a particle system (Renderer::add_particles)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ParticlesId(pub(crate) u32);

/// GPU slot: (pos, age), (vel, life), (size, seed, 0, 0)
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Slot { p0: [f32; 4], p1: [f32; 4], p2: [f32; 4] }

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PartU { accel: [f32; 4], wind: [f32; 4], floor: [f32; 4], size: [f32; 4], c0: [f32; 4], c1: [f32; 4] }

pub(crate) struct System {
    id: u32,
    cap: u32,
    next: u32,
    look: Look,
    forces: Forces,
    buf: wgpu::Buffer,
    ubo: wgpu::Buffer,
    sim_bg: wgpu::BindGroup,
    draw_bg: wgpu::BindGroup,
    /// Spawn staging (kept to avoid allocating per emit)
    stage: Vec<Slot>,
    /// Time not yet simulated \[s\]
    dt: f32,
}

/// Pipelines shared by all systems (made on the first system)
pub(crate) struct Kit {
    sim: wgpu::ComputePipeline,
    sim_bgl: wgpu::BindGroupLayout,
    draw_bgl: wgpu::BindGroupLayout,
    alpha: wgpu::RenderPipeline,
    add: wgpu::RenderPipeline,
}

#[derive(Default)]
pub(crate) struct Particles {
    kit: Option<Kit>,
    sys: Vec<System>,
    next_id: u32,
}

/// Largest step the integrator takes; longer frames are split (fast jets stay on their arcs)
const MAX_STEP: f32 = 1.0 / 60.0;
/// Frames longer than this are treated as a pause, not simulated
const MAX_FRAME: f32 = 0.25;

impl Particles {
    pub fn is_empty(&self) -> bool { self.sys.is_empty() }

    #[allow(clippy::too_many_arguments)]
    pub fn add(&mut self, device: &wgpu::Device, frame_bgl: &wgpu::BindGroupLayout, shader_src: &str, format: wgpu::TextureFormat, msaa: u32, depth: wgpu::TextureFormat,
               capacity: u32, look: Look, forces: Forces) -> ParticlesId {
        let kit = self.kit.get_or_insert_with(|| Kit::new(device, frame_bgl, shader_src, format, msaa, depth));
        let cap = capacity.max(1);
        let buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("particles"), size: cap as u64 * std::mem::size_of::<Slot>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        // Fresh buffers are zeroed: age 0 >= life 0 means dead
        let ubo = device.create_buffer(&wgpu::BufferDescriptor { label: Some("particles-u"), size: std::mem::size_of::<PartU>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let sim_bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("particles-sim"), layout: &kit.sim_bgl, entries: &[wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: ubo.as_entire_binding() }] });
        let draw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("particles-draw"), layout: &kit.draw_bgl, entries: &[wgpu::BindGroupEntry { binding: 30, resource: buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 31, resource: ubo.as_entire_binding() }] });
        let id = self.next_id; self.next_id += 1;
        self.sys.push(System { id, cap, next: 0, look, forces, buf, ubo, sim_bg, draw_bg, stage: Vec::new(), dt: 0.0 });
        ParticlesId(id)
    }

    fn get(&mut self, id: ParticlesId) -> Option<&mut System> { self.sys.iter_mut().find(|s| s.id == id.0) }

    pub fn remove(&mut self, id: ParticlesId) { self.sys.retain(|s| s.id != id.0); }

    pub fn set_look(&mut self, id: ParticlesId, look: Look) { if let Some(s) = self.get(id) { s.look = look; } }
    pub fn set_forces(&mut self, id: ParticlesId, f: Forces) { if let Some(s) = self.get(id) { s.forces = f; } }

    /// Writes spawns into the ring (oldest slots are overwritten when full)
    pub fn emit(&mut self, queue: &wgpu::Queue, id: ParticlesId, spawns: &[Spawn]) {
        let Some(s) = self.get(id) else { return };
        // More spawns than slots: only the last cap survive anyway
        let spawns = &spawns[spawns.len().saturating_sub(s.cap as usize)..];
        if spawns.is_empty() { return; }
        s.stage.clear();
        let seed0 = s.next;
        s.stage.extend(spawns.iter().enumerate().map(|(k, p)| Slot {
            p0: [p.pos[0], p.pos[1], p.pos[2], 0.0], p1: [p.vel[0], p.vel[1], p.vel[2], p.life.max(1e-3)],
            p2: [p.size, ((seed0 as usize + k) as f32 * 0.618_034).fract(), 0.0, 0.0] }));
        let sz = std::mem::size_of::<Slot>() as u64;
        let first = (s.cap - s.next).min(s.stage.len() as u32) as usize;
        queue.write_buffer(&s.buf, s.next as u64 * sz, bytemuck::cast_slice(&s.stage[..first]));
        if first < s.stage.len() { queue.write_buffer(&s.buf, 0, bytemuck::cast_slice(&s.stage[first..])); }
        s.next = (s.next + s.stage.len() as u32) % s.cap;
    }

    /// Adds simulated time to every system (stepped in the next frame)
    pub fn advance(&mut self, dt: f32) {
        let dt = if dt > MAX_FRAME || !dt.is_finite() { 0.0 } else { dt.max(0.0) };
        for s in &mut self.sys { s.dt = (s.dt + dt).min(MAX_FRAME); }
    }

    fn uniform(s: &System, dt: f32) -> PartU {
        let (f, l) = (&s.forces, &s.look);
        let (fh, fb, fon) = match f.floor { Some((h, b)) => (h, b, 1.0), None => (0.0, 0.0, 0.0) };
        PartU { accel: [f.accel[0], f.accel[1], f.accel[2], dt], wind: [f.wind[0], f.wind[1], f.wind[2], f.drag], floor: [fh, fb, fon, s.cap as f32],
            size: [l.size[0], l.size[1], l.stretch, l.lit], c0: l.color[0], c1: l.color[1] }
    }

    /// Compute pass: steps every system by its pending time (in sub-steps of at most MAX_STEP)
    pub fn simulate(&mut self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, ts: Option<wgpu::ComputePassTimestampWrites>) {
        let Some(kit) = &self.kit else { return };
        if self.sys.iter().all(|s| s.dt <= 0.0) { return; }
        // The uniform holds one dt per system, so all sub-steps of a frame share it: n equal steps
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("particles"), timestamp_writes: ts });
        cp.set_pipeline(&kit.sim);
        for s in &mut self.sys {
            if s.dt <= 0.0 { continue; }
            let n = (s.dt / MAX_STEP).ceil().max(1.0);
            queue.write_buffer(&s.ubo, 0, bytemuck::bytes_of(&Self::uniform(s, s.dt / n)));
            cp.set_bind_group(0, &s.sim_bg, &[]);
            for _ in 0..n as u32 { cp.dispatch_workgroups(s.cap.div_ceil(64), 1, 1); }
            s.dt = 0.0;
        }
    }

    /// Writes the drawing uniform for systems with no pending time (look changes while paused). Call before simulate:
    /// uniform writes land before the frame's commands, so a later write would replace simulate's dt
    pub fn prepare_draw(&self, queue: &wgpu::Queue) {
        for s in &self.sys { if s.dt <= 0.0 { queue.write_buffer(&s.ubo, 0, bytemuck::bytes_of(&Self::uniform(s, 0.0))); } }
    }

    /// Draws every system (frame values must be bound at group 0)
    pub fn draw(&self, rp: &mut wgpu::RenderPass) {
        let Some(kit) = &self.kit else { return };
        for s in &self.sys {
            rp.set_pipeline(if s.look.additive { &kit.add } else { &kit.alpha });
            rp.set_bind_group(1, &s.draw_bg, &[]);
            rp.draw(0..4, 0..s.cap);
        }
    }

    pub fn slots(&self) -> u32 { self.sys.iter().map(|s| s.cap).sum() }
}

impl Kit {
    fn new(device: &wgpu::Device, frame_bgl: &wgpu::BindGroupLayout, shader_src: &str, format: wgpu::TextureFormat, msaa: u32, depth: wgpu::TextureFormat) -> Self {
        let buf_entry = |n: u32, vis: wgpu::ShaderStages, read_only: bool| wgpu::BindGroupLayoutEntry { binding: n, visibility: vis,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let ubo_entry = |n: u32, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry { binding: n, visibility: vis,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let sim_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("particles-sim"),
            entries: &[buf_entry(0, wgpu::ShaderStages::COMPUTE, false), ubo_entry(1, wgpu::ShaderStages::COMPUTE)] });
        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("particles-draw"),
            entries: &[buf_entry(30, wgpu::ShaderStages::VERTEX, true), ubo_entry(31, wgpu::ShaderStages::VERTEX_FRAGMENT)] });
        let sim_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("particles-sim"), source: wgpu::ShaderSource::Wgsl(include_str!("particles_sim.wgsl").into()) });
        let sim_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&sim_bgl)], immediate_size: 0 });
        let sim = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("particles-sim"), layout: Some(&sim_layout), module: &sim_mod,
            entry_point: Some("step"), compilation_options: Default::default(), cache: None });
        let src = format!("{shader_src}\n{}", include_str!("particles.wgsl"));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("particles"), source: wgpu::ShaderSource::Wgsl(src.into()) });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(frame_bgl), Some(&draw_bgl)], immediate_size: 0 });
        let pipe = |blend: wgpu::BlendState, label: &str| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: Some(label), layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_particle"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_particle"), compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: Some(blend), write_mask: wgpu::ColorWrites::COLOR })] }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState { format: depth, depth_write_enabled: Some(false), depth_compare: Some(wgpu::CompareFunction::GreaterEqual), stencil: Default::default(), bias: Default::default() }),
            multisample: wgpu::MultisampleState { count: msaa, ..Default::default() }, multiview_mask: None, cache: None });
        let add = wgpu::BlendState { color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::SrcAlpha, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add } };
        Kit { alpha: pipe(wgpu::BlendState::ALPHA_BLENDING, "particles-alpha"), add: pipe(add, "particles-add"), sim, sim_bgl, draw_bgl }
    }
}
