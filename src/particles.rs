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

/// Max power-of-two capacity supported by GPU bitonic sort (65536 = 16 stages, 136 compare-swap passes)
const MAX_SORT_CAP: u32 = 1 << 16;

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
    sim_bg: Option<wgpu::BindGroup>,
    /// One per `lightpoints::Side`
    draw_bg: [wgpu::BindGroup; 3],
    /// Time not yet simulated \[s\]
    dt: f32,
}

/// Pipelines shared by all systems (made on the first system)
pub(crate) struct Kit {
    inject: wgpu::ComputePipeline,
    step: wgpu::ComputePipeline,
    compact: wgpu::ComputePipeline,
    sort_init: wgpu::ComputePipeline,
    sort_step: wgpu::ComputePipeline,
    sim_bgl: wgpu::BindGroupLayout,
    sort_bg: wgpu::BindGroup,
    _sort_buf: wgpu::Buffer,
    draw_bgl: wgpu::BindGroupLayout,
    /// (side, cloud base z, 0, 0) for each `lightpoints::Side`
    sides: [wgpu::Buffer; 3],
    alpha: wgpu::RenderPipeline,
    add: wgpu::RenderPipeline,
    alpha_half: wgpu::RenderPipeline,
    add_half: wgpu::RenderPipeline,
    /// Bound in place of missing splash targets
    no_child: (wgpu::Buffer, wgpu::Buffer),
    /// 1x1 dummy depth texture when scene_copy is off
    dummy_depth: wgpu::TextureView,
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

impl Particles {
    pub fn is_empty(&self) -> bool { self.sys.is_empty() }

    #[allow(clippy::too_many_arguments)]
    pub fn add(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frame_bgl: &wgpu::BindGroupLayout, grab_bgl: &wgpu::BindGroupLayout, shader_src: &str,
               format: wgpu::TextureFormat, msaa: u32, depth: wgpu::TextureFormat, capacity: u32, look: Look, forces: Forces) -> ParticlesId {
        let kit = self.kit.get_or_insert_with(|| Kit::new(device, queue, frame_bgl, grab_bgl, shader_src, format, msaa, depth));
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
        let mut ns = 0;
        for k in &s.splash {
            let Some(c) = self.sys.iter().find(|c| c.id == k.into.0) else { continue };
            u.splash[ns * 4] = [k.count.max(0.0), k.spread, k.along.clamp(0.0, 1.0), k.radius.max(0.0)];
            u.splash[ns * 4 + 1] = [k.speed[0], k.speed[1], k.out[0], k.out[1]];
            u.splash[ns * 4 + 2] = [k.life[0], k.life[1], k.size[0], k.size[1]];
            u.splash[ns * 4 + 3] = [c.cap as f32, 0.0, 0.0, 0.0];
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
        let depth_v = prev_depth.unwrap_or(&kit.dummy_depth);
        for k in 0..self.sys.len() {
            if self.sys[k].sim_bg.is_some() { continue; }
            let s = &self.sys[k];
            // Same order as the uniform's splash entries (targets that no longer exist are skipped in both)
            let mut child = [(&kit.no_child.0, &kit.no_child.1); MAX_SPLASH];
            for (j, c) in s.splash.iter().filter_map(|sp| self.sys.iter().find(|c| c.id == sp.into.0)).enumerate() { child[j] = (&c.buf, &c.ctl); }
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("particles-sim"), layout: &kit.sim_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: s.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: s.ubo.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: s.ctl.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: s.inbox.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: s.alive.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: child[0].0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: child[0].1.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: child[1].0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: child[1].1.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: child[2].0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 10, resource: child[2].1.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(depth_v) },
                ] });
            self.sys[k].sim_bg = Some(bg);
        }
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("particles"), timestamp_writes: ts });
        for s in &mut self.sys {
            let Some(bg) = &s.sim_bg else { continue };
            cp.set_bind_group(0, bg, &[]);
            let groups = s.cap.div_ceil(64);
            if !s.stage.is_empty() { cp.set_pipeline(&kit.inject); cp.dispatch_workgroups((s.stage.len() as u32).div_ceil(64), 1, 1); }
            if s.dt > 0.0 {
                cp.set_pipeline(&kit.step);
                for _ in 0..(s.dt / MAX_STEP).ceil().max(1.0) as u32 { cp.dispatch_workgroups(groups, 1, 1); }
            }
            cp.set_pipeline(&kit.compact);
            cp.dispatch_workgroups(groups, 1, 1);
            if s.sort && sort_on && s.cap <= MAX_SORT_CAP {
                let n = s.cap.next_power_of_two();
                if n >= 2 {
                    let sg = n.div_ceil(64);
                    cp.set_bind_group(1, &kit.sort_bg, &[0]);
                    cp.set_pipeline(&kit.sort_init);
                    cp.dispatch_workgroups(sg, 1, 1);
                    cp.set_pipeline(&kit.sort_step);
                    let mut idx = 0u32;
                    let mut k = 2u32;
                    while k <= n {
                        let mut j = k >> 1;
                        while j > 0 {
                            cp.set_bind_group(1, &kit.sort_bg, &[idx * 256]);
                            cp.dispatch_workgroups(sg, 1, 1);
                            idx += 1;
                            j >>= 1;
                        }
                        k <<= 1;
                    }
                }
            }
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

impl Kit {
    #[allow(clippy::too_many_arguments)]
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, frame_bgl: &wgpu::BindGroupLayout, grab_bgl: &wgpu::BindGroupLayout, shader_src: &str,
           format: wgpu::TextureFormat, msaa: u32, depth: wgpu::TextureFormat) -> Self {
        let buf_entry = |n: u32, vis: wgpu::ShaderStages, read_only: bool| wgpu::BindGroupLayoutEntry { binding: n, visibility: vis,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let ubo_entry = |n: u32, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry { binding: n, visibility: vis,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let c = wgpu::ShaderStages::COMPUTE;
        let sim_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("particles-sim"),
            entries: &[buf_entry(0, c, false), ubo_entry(1, c), buf_entry(2, c, false), buf_entry(3, c, true), buf_entry(4, c, false),
                buf_entry(5, c, false), buf_entry(6, c, false), buf_entry(7, c, false), buf_entry(8, c, false), buf_entry(9, c, false), buf_entry(10, c, false),
                wgpu::BindGroupLayoutEntry { binding: 11, visibility: c, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None }] });
        let sort_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("particles-sort"),
            entries: &[wgpu::BindGroupLayoutEntry { binding: 0, visibility: c, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(16) }, count: None }] });
        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("particles-draw"),
            entries: &[buf_entry(30, wgpu::ShaderStages::VERTEX, true), ubo_entry(31, wgpu::ShaderStages::VERTEX_FRAGMENT), buf_entry(32, wgpu::ShaderStages::VERTEX, true), ubo_entry(33, wgpu::ShaderStages::VERTEX)] });
        let sides = [0.0f32, 1.0, 2.0].map(|side| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("particles-side"), usage: wgpu::BufferUsages::UNIFORM,
            contents: bytemuck::cast_slice(&[side, crate::clouds::Clouds::BASE, 0.0, 0.0]) }));
        let sim_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("particles-sim"), source: wgpu::ShaderSource::Wgsl(include_str!("particles_sim.wgsl").into()) });
        let sim_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&sim_bgl)], immediate_size: 0 });
        let sort_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&sim_bgl), Some(&sort_bgl)], immediate_size: 0 });
        let cpipe = |entry: &str, lo: &wgpu::PipelineLayout| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(entry), layout: Some(lo), module: &sim_mod,
            entry_point: Some(entry), compilation_options: Default::default(), cache: None });
        // Pre-populate all (j, k) bitonic sort stage uniforms (256-byte aligned dynamic slots) up to MAX_SORT_CAP
        let mut sort_data = Vec::<u8>::new();
        let mut k = 2u32;
        while k <= MAX_SORT_CAP {
            let mut j = k >> 1;
            while j > 0 {
                let mut slot = [0u8; 256];
                slot[..16].copy_from_slice(bytemuck::cast_slice(&[j, k, 0u32, 0u32]));
                sort_data.extend_from_slice(&slot);
                j >>= 1;
            }
            k <<= 1;
        }
        let sort_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("particles-sort-params"), size: sort_data.len() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        queue.write_buffer(&sort_buf, 0, &sort_data);
        let sort_bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("particles-sort"), layout: &sort_bgl, entries: &[wgpu::BindGroupEntry { binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &sort_buf, offset: 0, size: wgpu::BufferSize::new(16) }) }] });
        let dummy_depth = device.create_texture(&wgpu::TextureDescriptor { texture_binding_view_dimension: None, label: Some("particles-dummy-depth"), size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Depth32Float, usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[] }).create_view(&Default::default());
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
        let no_child = (storage(device, "particles-none", std::mem::size_of::<Slot>() as u64, wgpu::BufferUsages::empty()), storage(device, "particles-none-ctl", 32, wgpu::BufferUsages::empty()));
        queue.write_buffer(&no_child.1, 0, bytemuck::cast_slice(&CTL_INIT));
        Kit { alpha: pipe(wgpu::BlendState::ALPHA_BLENDING, "particles-alpha"), add: pipe(add, "particles-add"),
            alpha_half: pipe_half(alpha_half_blend, "particles-alpha-half"), add_half: pipe_half(add_half_blend, "particles-add-half"),
            inject: cpipe("inject", &sim_layout), step: cpipe("step", &sim_layout), compact: cpipe("compact", &sim_layout),
            sort_init: cpipe("sort_init", &sort_layout), sort_step: cpipe("sort_step", &sort_layout),
            sim_bgl, sort_bg, _sort_buf: sort_buf, draw_bgl, sides, no_child, dummy_depth }
    }
}
