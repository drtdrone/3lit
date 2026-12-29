//! GPU particles: each system is a fixed ring of particle slots in a storage buffer. The caller spawns particles
//! (where, how fast, how long they live: rules belong to the application). Every frame a compute pass takes the
//! spawns in, moves the particles (acceleration, linear drag toward the wind, collision planes that bounce or kill and
//! may throw splash particles into other systems, optional quadratic air drag and jet breakup) and lists the live ones; the scene pass then draws only those, as
//! camera-facing quads after blended materials. Drawing does not sort: alpha and additive blending of small soft quads
//! look right in any order.

use crate::lightpoints::Side;
use wgpu::util::DeviceExt;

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
    /// Fade over this distance \[m\] in front of surfaces behind the particle (0 = off). Needs the scene copy
    /// (`Renderer::set_scene_copy`); without it particles are drawn hard
    pub soft: f32,
    /// Clear water: the scene behind is bent through each drop (strength ~0.5..1.5), with sky reflection and sun glint.
    /// Colour then tints what is seen through. Needs the scene copy; without it the plain colour is drawn. 0 = off
    pub refract: f32,
}

impl Default for Look {
    fn default() -> Self { Look { size: [0.05, 0.1], color: [[1.0; 4], [1.0, 1.0, 1.0, 0.0]], stretch: 0.0, lit: 1.0, additive: false, soft: 0.0, refract: 0.0 } }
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
    /// Floor plane: (height \[m\], bounce). Bounce 0 kills particles that reach it. Counts as one of the MAX_PLANES planes
    pub floor: Option<(f32, f32)>,
    /// Quadratic air drag \[1/m\]: acceleration −k |v_rel| v_rel (fast drops, broken-up jets); 0 = off
    pub drag_quad: f32,
    /// A coherent jet that breaks into drops after flying some distance (None = drops from the start)
    pub breakup: Option<Breakup>,
}

impl Default for Forces {
    fn default() -> Self { Forces { accel: [0.0, 0.0, -9.81], wind: [0.0; 3], drag: 0.0, floor: None, drag_quad: 0.0, breakup: None } }
}

/// Jet breakup: until a particle has flown `distance` it feels only `before` x the quadratic drag (a coherent stream);
/// when it passes that distance it gets a random sideways kick of `kick` x its speed (the stream falls apart into drops)
#[derive(Clone, Copy, Debug)]
pub struct Breakup {
    /// Distance flown before breakup \[m\]
    pub distance: f32,
    /// Share of the quadratic drag before breakup
    pub before: f32,
    /// Sideways velocity at breakup, as a share of the speed
    pub kick: f32,
}

/// A collision plane. Particles crossing it from the front (the side the normal points to) bounce or die
#[derive(Clone, Copy, Debug)]
pub struct Plane {
    pub point: [f32; 3],
    /// Unit normal, pointing to the side particles come from
    pub normal: [f32; 3],
    /// Share of the normal speed kept after the hit; 0 = the particle dies
    pub bounce: f32,
    /// Share of the speed along the plane lost on a bounce
    pub friction: f32,
    /// Finite rectangle centred on `point`: (unit axis u in the plane, half length along u, half length along v = normal x u).
    /// None = unbounded
    pub rect: Option<([f32; 3], f32, f32)>,
    /// Hits throw splash particles (`Splash`, set with `Renderer::set_particle_splash`)
    pub splash: bool,
}

/// Splash particles thrown into another system where particles hit a plane with `splash` set
#[derive(Clone, Copy, Debug)]
pub struct Splash {
    /// System that receives the splash (its own look and forces apply)
    pub into: ParticlesId,
    /// Particles per hit (a fractional part is thrown with that probability)
    pub count: f32,
    /// Speed range as a share of the incoming speed
    pub speed: [f32; 2],
    /// Half-angle of the cone around the reflected direction \[rad\]
    pub spread: f32,
    /// 0 = thrown around the reflected direction, 1 = thrown along the surface, outward from the hit (a crown)
    pub along: f32,
    /// Extra speed straight off the surface \[m/s\] (range)
    pub out: [f32; 2],
    /// Particles start on a disc of this radius around the hit, in the surface \[m\]
    pub radius: f32,
    /// Lifetime range \[s\]
    pub life: [f32; 2],
    /// Size multiplier range
    pub size: [f32; 2],
}

impl Splash {
    /// A splash into `into` with one particle per hit thrown around the reflected direction at half to full speed
    pub fn new(into: ParticlesId) -> Self {
        Splash { into, count: 1.0, speed: [0.5, 1.0], spread: 0.6, along: 0.0, out: [0.0; 2], radius: 0.0, life: [0.5, 1.0], size: [1.0, 1.0] }
    }
}

/// Most collision planes per system, the floor included
pub const MAX_PLANES: usize = 8;
/// Most splash targets per system
pub const MAX_SPLASH: usize = 3;

/// Handle of a particle system (Renderer::add_particles)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ParticlesId(pub(crate) u32);

/// GPU slot: (pos, age), (vel, life), (size, seed, distance flown, 0)
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Slot { p0: [f32; 4], p1: [f32; 4], p2: [f32; 4] }

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PartU {
    accel: [f32; 4], wind: [f32; 4], size: [f32; 4], c0: [f32; 4], c1: [f32; 4], look2: [f32; 4],
    cnt: [f32; 4], misc: [f32; 4], quad: [f32; 4], cam: [f32; 4], dcol: [f32; 4], prev_vp: [[f32; 4]; 4],
    splash: [[f32; 4]; MAX_SPLASH * 4], planes: [[f32; 4]; MAX_PLANES * 4],
}

/// Max power-of-two capacity supported by GPU bitonic sort (65536 = 16 stages, 136 compare-swap steps in 45 dispatches)
const MAX_SORT_CAP: u32 = 1 << 16;
/// Slots one workgroup sorts in its own memory (BLOCK in particles_sort.wgsl)
const SORT_BLOCK: u32 = 256;

/// One dispatch of the bitonic sort. Steps that compare slots less than a block apart run together in workgroup memory,
/// so the dispatches that wait for each other are few. The steps of a smaller sort are the first ones of a larger sort
#[derive(Clone, Copy, Debug, PartialEq)]
enum SortPass {
    /// Drops the dead slots and sorts every block (stages up to k = SORT_BLOCK)
    First,
    /// One step of stage k that compares slots j apart (j >= SORT_BLOCK)
    Far { j: u32, k: u32 },
    /// The rest of stage k, inside the blocks
    Block { k: u32 },
}

/// Dispatches that sort n slots (a power of two)
fn sort_passes(n: u32) -> impl Iterator<Item = SortPass> {
    let stages = (SORT_BLOCK.ilog2() + 1..=n.max(1).ilog2()).map(|b| 1u32 << b);
    std::iter::once(SortPass::First).chain(stages.flat_map(|k| {
        (SORT_BLOCK.ilog2()..k.ilog2()).rev().map(move |b| SortPass::Far { j: 1 << b, k }).chain(std::iter::once(SortPass::Block { k }))
    }))
}

/// ctl buffer: indirect draw arguments (vertex count 4, instance count, first vertex, first instance), spawn head, 3 spare
const CTL_INIT: [u32; 8] = [4, 0, 0, 0, 0, 0, 0, 0];

pub(crate) struct System {
    id: u32,
    cap: u32,
    look: Look,
    forces: Forces,
    sort: bool,
    half_res: bool,
    depth_collision: f32,
    planes: Vec<Plane>,
    splash: Vec<Splash>,
    buf: wgpu::Buffer,
    ubo: wgpu::Buffer,
    ctl: wgpu::Buffer,
    alive: wgpu::Buffer,
    /// CPU spawns waiting for the next frame, and the GPU inbox they are copied to (grows when needed)
    stage: Vec<Slot>,
    inbox: wgpu::Buffer,
    sim_bg: Option<SimBg>,
    /// One per `lightpoints::Side`
    draw_bg: [wgpu::BindGroup; 3],
    /// Time not yet simulated \[s\]
    dt: f32,
}

/// What each kernel of the simulation binds. They are apart so that no kernel names more than 8 storage buffers (the WebGPU
/// default) and the sort, many dispatches in a row, writes one buffer only
struct SimBg { feed: wgpu::BindGroup, step: wgpu::BindGroup, sort: wgpu::BindGroup }

/// Compute half of the kit
struct Sim {
    inject: wgpu::ComputePipeline,
    step: wgpu::ComputePipeline,
    compact: wgpu::ComputePipeline,
    sort_block: wgpu::ComputePipeline,
    sort_far: wgpu::ComputePipeline,
    feed_bgl: wgpu::BindGroupLayout,
    step_bgl: wgpu::BindGroupLayout,
    sort_bgl: wgpu::BindGroupLayout,
    /// The pass a dispatch runs (dynamic offset: 256 bytes per pass of `sort_passes`)
    pass_bg: wgpu::BindGroup,
    /// Bound in place of missing splash targets (one each: a buffer may not be bound for writing twice)
    no_child: [(wgpu::Buffer, wgpu::Buffer); MAX_SPLASH],
    /// 1x1 dummy depth texture when scene_copy is off
    dummy_depth: wgpu::TextureView,
}

/// Pipelines shared by all systems (made on the first system)
pub(crate) struct Kit {
    sim: Sim,
    draw_bgl: wgpu::BindGroupLayout,
    /// (side, cloud base z, 0, 0) for each `lightpoints::Side`
    sides: [wgpu::Buffer; 3],
    alpha: wgpu::RenderPipeline,
    add: wgpu::RenderPipeline,
    alpha_half: wgpu::RenderPipeline,
    add_half: wgpu::RenderPipeline,
}

#[derive(Default)]
pub(crate) struct Particles {
    kit: Option<Kit>,
    sys: Vec<System>,
    next_id: u32,
    frame: u32,
}

/// Largest step the integrator takes; longer frames are split (fast jets stay on their arcs)
const MAX_STEP: f32 = 1.0 / 60.0;
/// Frames longer than this are treated as a pause, not simulated
const MAX_FRAME: f32 = 0.25;

fn storage(device: &wgpu::Device, label: &str, size: u64, extra: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra, mapped_at_creation: false })
}

fn entry(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> { wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() } }

impl Particles {
    pub fn is_empty(&self) -> bool { self.sys.is_empty() }

    #[allow(clippy::too_many_arguments)]
    pub fn add(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frame_bgl: &wgpu::BindGroupLayout, grab_bgl: &wgpu::BindGroupLayout, shader_src: &str,
               format: wgpu::TextureFormat, msaa: u32, depth: wgpu::TextureFormat, capacity: u32, look: Look, forces: Forces) -> ParticlesId {
        let kit = self.kit.get_or_insert_with(|| Kit::new(device, frame_bgl, grab_bgl, shader_src, format, msaa, depth));
        let cap = capacity.max(1);
        let slot = std::mem::size_of::<Slot>() as u64;
        // Fresh buffers are zeroed: age 0 >= life 0 means dead
        let buf = storage(device, "particles", cap as u64 * slot, wgpu::BufferUsages::empty());
        let ubo = device.create_buffer(&wgpu::BufferDescriptor { label: Some("particles-u"), size: std::mem::size_of::<PartU>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let ctl = storage(device, "particles-ctl", 32, wgpu::BufferUsages::INDIRECT);
        queue.write_buffer(&ctl, 0, bytemuck::cast_slice(&CTL_INIT));
        let alive_cap = cap.next_power_of_two().min(MAX_SORT_CAP).max(cap);
        let alive = storage(device, "particles-alive", alive_cap as u64 * 4, wgpu::BufferUsages::empty());
        let inbox = storage(device, "particles-inbox", 256 * slot, wgpu::BufferUsages::empty());
        let draw_bg = [0, 1, 2].map(|side: usize| device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("particles-draw"), layout: &kit.draw_bgl, entries: &[
            wgpu::BindGroupEntry { binding: 30, resource: buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 31, resource: ubo.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 32, resource: alive.as_entire_binding() }, wgpu::BindGroupEntry { binding: 33, resource: kit.sides[side].as_entire_binding() }] }));
        let id = self.next_id; self.next_id += 1;
        self.sys.push(System { id, cap, look, forces, sort: false, half_res: false, depth_collision: 0.0, planes: Vec::new(), splash: Vec::new(), buf, ubo, ctl, alive, stage: Vec::new(), inbox, sim_bg: None, draw_bg, dt: 0.0 });
        ParticlesId(id)
    }

    fn get(&mut self, id: ParticlesId) -> Option<&mut System> { self.sys.iter_mut().find(|s| s.id == id.0) }

    pub fn remove(&mut self, id: ParticlesId) {
        self.sys.retain(|s| s.id != id.0);
        // Systems that splashed into it stop splashing
        for s in &mut self.sys { if s.splash.iter().any(|k| k.into == id) { s.splash.retain(|k| k.into != id); s.sim_bg = None; } }
    }

    pub fn set_look(&mut self, id: ParticlesId, look: Look) { if let Some(s) = self.get(id) { s.look = look; } }
    pub fn set_forces(&mut self, id: ParticlesId, f: Forces) { if let Some(s) = self.get(id) { s.forces = f; } }
    pub fn set_sort(&mut self, id: ParticlesId, sort: bool) { if let Some(s) = self.get(id) { s.sort = sort; } }
    /// Render this system's particles at half resolution and composite via depth-aware bilateral upsampling.
    pub fn set_half_res(&mut self, id: ParticlesId, half_res: bool) { if let Some(s) = self.get(id) { s.half_res = half_res; } }
    pub fn has_half_res(&self) -> bool { self.sys.iter().any(|s| s.half_res) }
    pub fn set_depth_collision(&mut self, id: ParticlesId, restitution: f32) { if let Some(s) = self.get(id) { s.depth_collision = restitution; } }
    /// Planes beyond MAX_PLANES (the floor counts) are ignored
    pub fn set_planes(&mut self, id: ParticlesId, planes: &[Plane]) { if let Some(s) = self.get(id) { s.planes.clear(); s.planes.extend_from_slice(planes); } }
    /// Up to MAX_SPLASH targets; a system cannot splash into itself (ignored)
    pub fn set_splash(&mut self, id: ParticlesId, splash: &[Splash]) {
        let splash: Vec<Splash> = splash.iter().filter(|k| k.into != id && self.sys.iter().any(|s| s.id == k.into.0)).take(MAX_SPLASH).copied().collect();
        if let Some(s) = self.get(id) { s.splash = splash; s.sim_bg = None; }
    }

    /// Queues spawns for the next frame (beyond the capacity, the oldest are overwritten)
    pub fn emit(&mut self, id: ParticlesId, spawns: &[Spawn]) {
        let Some(s) = self.get(id) else { return };
        let seed0 = s.stage.len();
        s.stage.extend(spawns.iter().enumerate().map(|(k, p)| Slot {
            p0: [p.pos[0], p.pos[1], p.pos[2], 0.0], p1: [p.vel[0], p.vel[1], p.vel[2], p.life.max(1e-3)],
            p2: [p.size, ((seed0 + k) as f32 * 0.618_034).fract(), 0.0, 0.0] }));
        // Only the last cap of one frame's spawns would survive anyway
        let over = s.stage.len().saturating_sub(s.cap as usize);
        if over > 0 { s.stage.drain(..over); }
    }

    /// Adds simulated time to every system (stepped in the next frame)
    pub fn advance(&mut self, dt: f32) {
        let dt = if dt > MAX_FRAME || !dt.is_finite() { 0.0 } else { dt.max(0.0) };
        for s in &mut self.sys { s.dt = (s.dt + dt).min(MAX_FRAME); }
    }

    /// Invalidate cached simulation bind groups (call when the scene-copy depth texture changes)
    pub fn invalidate_sim_bg(&mut self) {
        for s in &mut self.sys { s.sim_bg = None; }
    }

    /// Systems `s` splashes into, each once, in binding order (u32::MAX = none)
    fn targets(&self, s: &System) -> [u32; MAX_SPLASH] {
        let (mut t, mut n) = ([u32::MAX; MAX_SPLASH], 0);
        for k in &s.splash { if !t.contains(&k.into.0) && self.sys.iter().any(|c| c.id == k.into.0) { t[n] = k.into.0; n += 1; } }
        t
    }

    fn uniform(&self, s: &System, dt: f32, inbox: u32, eye: glam::Vec3, prev_vp: Option<glam::Mat4>, dcol_on: bool) -> PartU {
        let (f, l) = (&s.forces, &s.look);
        let sort_n = s.cap.next_power_of_two().min(MAX_SORT_CAP);
        let mut u = PartU { accel: [f.accel[0], f.accel[1], f.accel[2], dt], wind: [f.wind[0], f.wind[1], f.wind[2], f.drag],
            size: [l.size[0], l.size[1], l.stretch, l.lit], c0: l.color[0], c1: l.color[1], look2: [l.soft.max(0.0), l.refract.max(0.0), 0.0, 0.0],
            cnt: [0.0, 0.0, (self.frame % (1 << 20)) as f32, inbox as f32], misc: [s.cap as f32, 0.0, sort_n as f32, 0.0],
            quad: f.breakup.map_or([f.drag_quad.max(0.0), 0.0, 1.0, 0.0], |b| [f.drag_quad.max(0.0), b.distance.max(0.0), b.before.max(0.0), b.kick.max(0.0)]),
            cam: [eye.x, eye.y, eye.z, 0.0],
            dcol: [if dcol_on { s.depth_collision } else { 0.0 }, if prev_vp.is_some() { 1.0 } else { 0.0 }, 0.0, 0.0],
            prev_vp: prev_vp.unwrap_or(glam::Mat4::IDENTITY).to_cols_array_2d(),
            splash: [[0.0; 4]; MAX_SPLASH * 4], planes: [[0.0; 4]; MAX_PLANES * 4] };
        let floor = f.floor.map(|(h, b)| Plane { point: [0.0, 0.0, h], normal: [0.0, 0.0, 1.0], bounce: b, friction: 0.4, rect: None, splash: false });
        let (mut n, mut mask) = (0usize, 0u32);
        for p in floor.iter().chain(&s.planes).take(MAX_PLANES) {
            let (ax, hu, hv) = p.rect.unwrap_or(([0.0; 3], 0.0, 0.0));
            let nv = glam::Vec3::from(p.normal).normalize_or_zero();
            let uv = glam::Vec3::from(ax).normalize_or_zero();
            let vv = nv.cross(uv);
            u.planes[n * 4] = [p.point[0], p.point[1], p.point[2], p.bounce.max(0.0)];
            u.planes[n * 4 + 1] = [nv.x, nv.y, nv.z, p.friction.clamp(0.0, 1.0)];
            u.planes[n * 4 + 2] = [uv.x, uv.y, uv.z, hu.max(0.0)];
            u.planes[n * 4 + 3] = [vv.x, vv.y, vv.z, hv.max(0.0)];
            if p.splash { mask |= 1 << n; }
            n += 1;
        }
        u.cnt[0] = n as f32;
        let targets = self.targets(s);
        let mut ns = 0;
        for k in &s.splash {
            let Some(c) = self.sys.iter().find(|c| c.id == k.into.0) else { continue };
            u.splash[ns * 4] = [k.count.max(0.0), k.spread, k.along.clamp(0.0, 1.0), k.radius.max(0.0)];
            u.splash[ns * 4 + 1] = [k.speed[0], k.speed[1], k.out[0], k.out[1]];
            u.splash[ns * 4 + 2] = [k.life[0], k.life[1], k.size[0], k.size[1]];
            // Entries that splash into the same system share its binding
            let slot = targets.iter().position(|t| *t == c.id).unwrap_or(0);
            u.splash[ns * 4 + 3] = [c.cap as f32, slot as f32, 0.0, 0.0];
            ns += 1;
        }
        if ns > 0 { u.cnt[1] = mask as f32; }
        u.misc[1] = ns as f32;
        u
    }

    /// Compute pass: takes in queued spawns, steps every system by its pending time (sub-steps of at most MAX_STEP),
    /// lists the live slots for drawing, and optionally runs GPU bitonic back-to-front depth sort.
    #[allow(clippy::too_many_arguments)]
    pub fn simulate(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, ts: Option<wgpu::ComputePassTimestampWrites>,
                    eye: glam::Vec3, prev_vp: Option<glam::Mat4>, prev_depth: Option<&wgpu::TextureView>, sort_on: bool, dcol_on: bool) {
        let Some(kit) = &self.kit else { return };
        if self.sys.is_empty() { return; }
        self.frame = self.frame.wrapping_add(1);
        let slot = std::mem::size_of::<Slot>() as u64;
        // Uploads and bind groups first (writes land before this frame's commands)
        for k in 0..self.sys.len() {
            let n_in = self.sys[k].stage.len() as u32;
            let steps = if self.sys[k].dt > 0.0 { (self.sys[k].dt / MAX_STEP).ceil().max(1.0) } else { 1.0 };
            let u = self.uniform(&self.sys[k], self.sys[k].dt / steps, n_in, eye, prev_vp, dcol_on);
            let s = &mut self.sys[k];
            if n_in as u64 * slot > s.inbox.size() {
                s.inbox = storage(device, "particles-inbox", (n_in as u64).next_power_of_two() * slot, wgpu::BufferUsages::empty());
                s.sim_bg = None;
            }
            if n_in > 0 { queue.write_buffer(&s.inbox, 0, bytemuck::cast_slice(&s.stage)); }
            queue.write_buffer(&s.ubo, 0, bytemuck::bytes_of(&u));
            queue.write_buffer(&s.ctl, 4, bytemuck::bytes_of(&0u32)); // live count, refilled by compact
        }
        let depth_v = prev_depth.unwrap_or(&kit.sim.dummy_depth);
        for k in 0..self.sys.len() {
            if self.sys[k].sim_bg.is_some() { continue; }
            let s = &self.sys[k];
            let targets = self.targets(s);
            let child: [_; MAX_SPLASH] = std::array::from_fn(|j| self.sys.iter().find(|c| c.id == targets[j]).map_or((&kit.sim.no_child[j].0, &kit.sim.no_child[j].1), |c| (&c.buf, &c.ctl)));
            let e = entry;
            let feed = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("particles-feed"), layout: &kit.sim.feed_bgl,
                entries: &[e(0, &s.buf), e(1, &s.ubo), e(2, &s.ctl), e(3, &s.inbox), e(4, &s.alive)] });
            let step = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("particles-step"), layout: &kit.sim.step_bgl,
                entries: &[e(0, &s.buf), e(1, &s.ubo), e(5, child[0].0), e(6, child[0].1), e(7, child[1].0), e(8, child[1].1), e(9, child[2].0), e(10, child[2].1),
                    wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(depth_v) }] });
            let sort = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("particles-sort"), layout: &kit.sim.sort_bgl,
                entries: &[e(0, &s.buf), e(1, &s.ubo), e(2, &s.ctl), e(3, &s.alive)] });
            self.sys[k].sim_bg = Some(SimBg { feed, step, sort });
        }
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("particles"), timestamp_writes: ts });
        for s in &mut self.sys {
            let Some(bg) = &s.sim_bg else { continue };
            cp.set_bind_group(0, &bg.feed, &[]);
            let groups = s.cap.div_ceil(64);
            if !s.stage.is_empty() { cp.set_pipeline(&kit.sim.inject); cp.dispatch_workgroups((s.stage.len() as u32).div_ceil(64), 1, 1); }
            if s.dt > 0.0 {
                cp.set_bind_group(0, &bg.step, &[]);
                cp.set_pipeline(&kit.sim.step);
                for _ in 0..(s.dt / MAX_STEP).ceil().max(1.0) as u32 { cp.dispatch_workgroups(groups, 1, 1); }
            }
            cp.set_bind_group(0, &bg.feed, &[]);
            cp.set_pipeline(&kit.sim.compact);
            cp.dispatch_workgroups(groups, 1, 1);
            if s.sort && sort_on && (2..=MAX_SORT_CAP).contains(&s.cap) { kit.sim.sort(&mut cp, &bg.sort, s.cap.next_power_of_two()); }
            s.stage.clear();
            s.dt = 0.0;
        }
    }

    /// Draws every system's live particles (frame values must be bound at group 0, the scene copy is bound at group 3)
    #[allow(dead_code)]
    pub fn draw(&self, rp: &mut wgpu::RenderPass, scene_bg: &wgpu::BindGroup) {
        self.draw_filtered(rp, scene_bg, None, Side::All);
    }

    /// Draws particle systems filtered by `half_res` (`None` = all, `Some(false)` = full-res only, `Some(true)` = half-res mist only)
    /// and by the side of the cloud base their particles are on.
    pub(crate) fn draw_filtered(&self, rp: &mut wgpu::RenderPass, scene_bg: &wgpu::BindGroup, half_res: Option<bool>, side: Side) {
        let Some(kit) = &self.kit else { return };
        rp.set_bind_group(3, scene_bg, &[]);
        for s in &self.sys {
            if let Some(want) = half_res {
                if s.half_res != want { continue; }
            }
            let pipe = if half_res == Some(true) {
                if s.look.additive { &kit.add_half } else { &kit.alpha_half }
            } else if s.look.additive { &kit.add } else { &kit.alpha };
            rp.set_pipeline(pipe);
            rp.set_bind_group(1, &s.draw_bg[side as usize], &[]);
            rp.draw_indirect(&s.ctl, 0);
        }
    }

    pub fn slots(&self) -> u32 { self.sys.iter().map(|s| s.cap).sum() }
}

impl Sim {
    fn new(device: &wgpu::Device) -> Self {
        let c = wgpu::ShaderStages::COMPUTE;
        let buf_entry = |n: u32, read_only: bool| wgpu::BindGroupLayoutEntry { binding: n, visibility: c,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let ubo_entry = |n: u32| wgpu::BindGroupLayoutEntry { binding: n, visibility: c,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let bgl = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries });
        let feed_bgl = bgl("particles-feed", &[buf_entry(0, false), ubo_entry(1), buf_entry(2, false), buf_entry(3, true), buf_entry(4, false)]);
        let step_bgl = bgl("particles-step", &[buf_entry(0, false), ubo_entry(1),
            buf_entry(5, false), buf_entry(6, false), buf_entry(7, false), buf_entry(8, false), buf_entry(9, false), buf_entry(10, false),
            wgpu::BindGroupLayoutEntry { binding: 11, visibility: c, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None }]);
        let sort_bgl = bgl("particles-sort", &[buf_entry(0, true), ubo_entry(1), buf_entry(2, true), buf_entry(3, false)]);
        let pass_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("particles-sort-pass"),
            entries: &[wgpu::BindGroupLayoutEntry { binding: 0, visibility: c, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(16) }, count: None }] });
        let sim_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("particles-sim"), source: wgpu::ShaderSource::Wgsl(include_str!("particles_sim.wgsl").into()) });
        let sort_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("particles-sort"), source: wgpu::ShaderSource::Wgsl(include_str!("particles_sort.wgsl").into()) });
        let cpipe = |module: &wgpu::ShaderModule, entry: &str, groups: &[Option<&wgpu::BindGroupLayout>]| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(entry), bind_group_layouts: groups, immediate_size: 0 });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(entry), layout: Some(&layout), module, entry_point: Some(entry),
                // Workgroup memory is filled before it is read
                compilation_options: wgpu::PipelineCompilationOptions { zero_initialize_workgroup_memory: false, ..Default::default() }, cache: None })
        };
        // (j, k, first pass, 0) of every pass of the largest sort, one dynamic offset each
        let passes: Vec<u32> = sort_passes(MAX_SORT_CAP).flat_map(|p| {
            let mut slot = [0u32; 64];
            slot[..3].copy_from_slice(&match p { SortPass::First => [0, 0, 1], SortPass::Far { j, k } => [j, k, 0], SortPass::Block { k } => [0, k, 0] });
            slot
        }).collect();
        let pass_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("particles-sort-passes"), usage: wgpu::BufferUsages::UNIFORM, contents: bytemuck::cast_slice(&passes) });
        let pass_bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("particles-sort-pass"), layout: &pass_bgl, entries: &[wgpu::BindGroupEntry { binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &pass_buf, offset: 0, size: wgpu::BufferSize::new(16) }) }] });
        let dummy_depth = device.create_texture(&wgpu::TextureDescriptor { texture_binding_view_dimension: None, label: Some("particles-dummy-depth"), size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Depth32Float, usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[] }).create_view(&Default::default());
        let no_child = std::array::from_fn(|_| (storage(device, "particles-none", std::mem::size_of::<Slot>() as u64, wgpu::BufferUsages::empty()), storage(device, "particles-none-ctl", 32, wgpu::BufferUsages::empty())));
        Sim {
            inject: cpipe(&sim_mod, "inject", &[Some(&feed_bgl)]), step: cpipe(&sim_mod, "step", &[Some(&step_bgl)]), compact: cpipe(&sim_mod, "compact", &[Some(&feed_bgl)]),
            sort_block: cpipe(&sort_mod, "sort_block", &[Some(&sort_bgl), Some(&pass_bgl)]), sort_far: cpipe(&sort_mod, "sort_far", &[Some(&sort_bgl), Some(&pass_bgl)]),
            feed_bgl, step_bgl, sort_bgl, pass_bg, no_child, dummy_depth }
    }

    /// Sorts the first n slots of the live list (n = misc.z of the uniform)
    fn sort(&self, cp: &mut wgpu::ComputePass, bg: &wgpu::BindGroup, n: u32) {
        cp.set_bind_group(0, bg, &[]);
        for (i, p) in sort_passes(n).enumerate() {
            cp.set_bind_group(1, &self.pass_bg, &[i as u32 * 256]);
            if let SortPass::Far { .. } = p {
                cp.set_pipeline(&self.sort_far);
                cp.dispatch_workgroups((n / 2).div_ceil(64), 1, 1);
            } else {
                cp.set_pipeline(&self.sort_block);
                cp.dispatch_workgroups(n.div_ceil(SORT_BLOCK), 1, 1);
            }
        }
    }
}

impl Kit {
    #[allow(clippy::too_many_arguments)]
    fn new(device: &wgpu::Device, frame_bgl: &wgpu::BindGroupLayout, grab_bgl: &wgpu::BindGroupLayout, shader_src: &str,
           format: wgpu::TextureFormat, msaa: u32, depth: wgpu::TextureFormat) -> Self {
        let buf_entry = |n: u32, vis: wgpu::ShaderStages, read_only: bool| wgpu::BindGroupLayoutEntry { binding: n, visibility: vis,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let ubo_entry = |n: u32, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry { binding: n, visibility: vis,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("particles-draw"),
            entries: &[buf_entry(30, wgpu::ShaderStages::VERTEX, true), ubo_entry(31, wgpu::ShaderStages::VERTEX_FRAGMENT), buf_entry(32, wgpu::ShaderStages::VERTEX, true), ubo_entry(33, wgpu::ShaderStages::VERTEX)] });
        let sides = [0.0f32, 1.0, 2.0].map(|side| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("particles-side"), usage: wgpu::BufferUsages::UNIFORM,
            contents: bytemuck::cast_slice(&[side, crate::clouds::Clouds::BASE, 0.0, 0.0]) }));
        let src = format!("{shader_src}\n{}", include_str!("particles.wgsl"));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("particles"), source: wgpu::ShaderSource::Wgsl(src.into()) });
        // group(2) is left to shader extensions (they may declare scene-copy bindings there); the particle shader reads the copy at group(3)
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(frame_bgl), Some(&draw_bgl), None, Some(grab_bgl)], immediate_size: 0 });
        let pipe = |blend: wgpu::BlendState, label: &str| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: Some(label), layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_particle"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_particle"), compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: Some(blend), write_mask: wgpu::ColorWrites::COLOR })] }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState { format: depth, depth_write_enabled: Some(false), depth_compare: Some(wgpu::CompareFunction::GreaterEqual), stencil: Default::default(), bias: Default::default() }),
            multisample: wgpu::MultisampleState { count: msaa, ..Default::default() }, multiview_mask: None, cache: None });
        let add = wgpu::BlendState { color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::SrcAlpha, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add } };
        let alpha_half_blend = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::SrcAlpha, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
        };
        let add_half_blend = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::SrcAlpha, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
        };
        let pipe_half = |blend: wgpu::BlendState, label: &str| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: Some(label), layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_particle"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_particle"), compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: Some(blend), write_mask: wgpu::ColorWrites::ALL })] }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState { format: depth, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::GreaterEqual), stencil: Default::default(), bias: Default::default() }),
            multisample: Default::default(), multiview_mask: None, cache: None });
        Kit { alpha: pipe(wgpu::BlendState::ALPHA_BLENDING, "particles-alpha"), add: pipe(add, "particles-add"),
            alpha_half: pipe_half(alpha_half_blend, "particles-alpha-half"), add_half: pipe_half(add_half_blend, "particles-add-half"),
            sim: Sim::new(device), draw_bgl, sides }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_smaller_sort_is_the_start_of_a_larger_one() {
        let all: Vec<_> = sort_passes(MAX_SORT_CAP).collect();
        for (n, dispatches) in [(2, 1), (256, 1), (512, 3), (1024, 6), (4096, 15), (MAX_SORT_CAP, 45)] {
            let p: Vec<_> = sort_passes(n).collect();
            assert_eq!(p.len(), dispatches, "{n} slots");
            assert_eq!(p[..], all[..p.len()], "{n} slots");
        }
    }

    /// Runs on a device with the WebGPU default limits, so the kernels also have to fit into those
    #[test]
    fn the_live_list_comes_out_far_to_near() {
        let inst = wgpu::Instance::default();
        let a = pollster::block_on(inst.request_adapter(&Default::default())).expect("adapter");
        let (dev, q) = pollster::block_on(a.request_device(&Default::default())).expect("device");
        assert_eq!(dev.limits().max_storage_buffers_per_shader_stage, 8);
        let sim = Sim::new(&dev);
        for (cap, live) in [(2u32, 2u32), (16, 5), (200, 200), (256, 0), (300, 299), (1024, 1000), (5000, 4321), (MAX_SORT_CAP, 60_000)] {
            let n = cap.next_power_of_two();
            // Every slot at another distance; the list starts shuffled, with old entries behind the live ones
            let dist = |slot: u32| 1.0 + (slot as u64 * 7919 % 65_537) as f32 * 0.25;
            let slots: Vec<Slot> = (0..cap).map(|k| Slot { p0: [3.0, 4.0 + dist(k), 5.0, 0.0], p1: [0.0; 4], p2: [0.0; 4] }).collect();
            let list: Vec<u32> = (0..n).map(|k| if k < live { cap - 1 - k } else { k % cap }).collect();
            let mut u: PartU = bytemuck::Zeroable::zeroed();
            u.misc = [cap as f32, 0.0, n as f32, 0.0];
            u.cam = [3.0, 4.0, 5.0, 0.0];
            let make = |usage: wgpu::BufferUsages, contents: &[u8]| dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, usage, contents });
            let st = wgpu::BufferUsages::STORAGE;
            let (parts, alive) = (make(st, bytemuck::cast_slice(&slots)), make(st | wgpu::BufferUsages::COPY_SRC, bytemuck::cast_slice(&list)));
            let (ubo, ctl) = (make(wgpu::BufferUsages::UNIFORM, bytemuck::bytes_of(&u)), make(st, bytemuck::cast_slice(&[4u32, live, 0, 0, 0, 0, 0, 0])));
            let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &sim.sort_bgl, entries: &[entry(0, &parts), entry(1, &ubo), entry(2, &ctl), entry(3, &alive)] });
            let back = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: n as u64 * 4, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let mut enc = dev.create_command_encoder(&Default::default());
            sim.sort(&mut enc.begin_compute_pass(&Default::default()), &bg, n);
            enc.copy_buffer_to_buffer(&alive, 0, &back, 0, n as u64 * 4);
            q.submit([enc.finish()]);
            back.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
            dev.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
            let got: Vec<u32> = bytemuck::cast_slice(&back.slice(..).get_mapped_range().expect("range")).to_vec();
            let mut want = list[..live as usize].to_vec();
            want.sort_by(|a, b| dist(*b).total_cmp(&dist(*a)));
            assert!(got[..live as usize] == want[..], "{cap} slots, {live} live: wrong order");
            assert!(got[live as usize..].iter().all(|v| *v == u32::MAX), "{cap} slots, {live} live: dead slots stayed in the list");
        }
    }
}
