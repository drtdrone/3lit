//! Box-projected reflection probes (`Renderer::set_probes`). Each probe renders the parts that do not move into six faces
//! from its capture point (one face per frame, so filling a probe takes six frames), then prefilters them into a cube with
//! roughness mips. Shading (shader.wgsl `probe_refl`) projects the reflected ray onto the box of every probe near the surface
//! point and blends them by distance to the boxes. Probes are captured again when the scene changes (`SceneGpu::rev`), on
//! `Renderer::recapture_probes`, or by themselves when the light has changed (`Renderer::set_probe_auto`); until a probe's first
//! capture is done it is not used. All six faces of a capture show the light of the moment its first face was drawn: that frame's
//! values, the lamps picked around the probe (not around the camera) and a sun shadow map of the probe's own surroundings.
//! Light points and light pools are drawn too, so street lamps show in night reflections.
use crate::render::{FrameU, SceneGpu, DEPTH, P_BLEND};
use glam::{Mat4, Vec3};

/// Roughness mips per probe: mip m holds roughness (m / (MIPS - 1))², so shading reads mip sqrt(roughness) × (MIPS - 1)
pub(crate) const MIPS: u32 = 5;
/// Faces captured per frame by default: each draws every static part once
pub(crate) const FACES_PER_FRAME: usize = 1;
/// Upper bound of `Renderer::set_probe_budget` (8 probes per frame); one frame uniform buffer per face slot
pub const MAX_FACES_PER_FRAME: usize = 48;
/// Probes at most
pub const MAX_PROBES: usize = 64;
/// Sun shadow map of the probe being captured \[px\]
const SHADOW: u32 = 1024;
/// How far toward the sun things still cast shadows into a capture \[m\]: towers and hills well outside the probe box count
const SHADOW_BACK: f32 = 2000.0;
/// Shadow camera slots: every probe that can start in one frame
const SHADOW_SLOTS: usize = MAX_FACES_PER_FRAME / 6 + 1;
/// Capture camera of each face: forward and up (right = forward × up). probes.wgsl `cap_sample` reads with the same bases
const FACES: [(Vec3, Vec3); 6] = [(Vec3::X, Vec3::Z), (Vec3::NEG_X, Vec3::Z), (Vec3::Y, Vec3::Z), (Vec3::NEG_Y, Vec3::Z), (Vec3::Z, Vec3::Y), (Vec3::NEG_Z, Vec3::Y)];

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ProbeU { pos: [f32; 4], lo: [f32; 4], hi: [f32; 4] }

/// Prefilter pipeline, made once
pub(crate) struct Kit { pipe: wgpu::ComputePipeline, bgl: wgpu::BindGroupLayout, ubos: Vec<wgpu::Buffer>, smp: wgpu::Sampler }

impl Kit {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("probes"), source: wgpu::ShaderSource::Wgsl(include_str!("probes.wgsl").into()) });
        let cs = wgpu::ShaderStages::COMPUTE;
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("probe-prefilter"), entries: &[
            wgpu::BindGroupLayoutEntry { binding: 0, visibility: cs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 1, visibility: cs, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 2, visibility: cs, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            wgpu::BindGroupLayoutEntry { binding: 3, visibility: cs, ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba16Float, view_dimension: wgpu::TextureViewDimension::D2Array }, count: None },
        ] });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("probe-prefilter"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("probe-prefilter"), layout: Some(&layout), module: &shader, entry_point: Some("prefilter"), compilation_options: Default::default(), cache: None });
        let ubos = (0..MIPS).map(|m| {
            let b = device.create_buffer(&wgpu::BufferDescriptor { label: Some("probe-prefilter-u"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let t = m as f32 / (MIPS - 1) as f32;
            queue.write_buffer(&b, 0, bytemuck::cast_slice(&[t * t, 0.0, 0.0, 0.0]));
            b
        }).collect();
        let smp = device.create_sampler(&wgpu::SamplerDescriptor { label: Some("probe-capture"), mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        Self { pipe, bgl, ubos, smp }
    }
}

pub(crate) struct Probes {
    /// Probe cubes (6 layers per probe, MIPS mips), sampled as a cube array (frame binding 28), and the probe table (binding 29)
    pub(crate) tex: wgpu::Texture, pub(crate) view: wgpu::TextureView, pub(crate) buf: wgpu::Buffer,
    /// Capture target: six single-sample faces (resolve targets with MSAA), the multisample colour and the depth
    cap_layers: Vec<wgpu::TextureView>, ms: Option<wgpu::TextureView>, depth: wgpu::TextureView,
    /// Frame uniforms of the capture cameras and their frame bind groups (rebuilt with the scene's frame bind group)
    pub(crate) frame_bufs: Vec<wgpu::Buffer>, pub(crate) frame_bgs: Vec<wgpu::BindGroup>,
    /// Prefilter bind groups, probe × MIPS + mip
    pre_bgs: Vec<wgpu::BindGroup>,
    /// Face size, probes set, probes usable in shading (the leading ones whose first capture is done), faces still to draw (probe, face), scene revision captured
    pub(crate) size: u32, pub(crate) list: Vec<crate::scene::Probe>, pub(crate) ready: u32, pub(crate) pending: Vec<(u32, u32)>, pub(crate) rev: u64,
    /// Sun shadow map around the probe being captured (frame binding 8 of the capture groups), its camera slots
    pub(crate) sh_view: wgpu::TextureView, sh_map: wgpu::TextureView, sh_cam: wgpu::Buffer, sh_bg: wgpu::BindGroup,
    /// Frame values held for the probe being captured, and the light each probe was last captured in
    held: Option<Box<FrameU>>, seen: Vec<Option<LightKey>>,
}

/// The parts of the frame values that decide how a capture looks: sun direction, colours (sun, sky and ground light, fog, zenith,
/// horizon) and glow channel gains
#[derive(Clone, Copy)]
struct LightKey { dir: Vec3, col: [Vec3; 6], glow: [f32; 16] }

impl LightKey {
    fn of(f: &FrameU) -> Self {
        let v = |a: [f32; 4]| Vec3::new(a[0], a[1], a[2]);
        Self { dir: v(f.sun_dir), col: [v(f.sun_col), v(f.hemi_sky), v(f.hemi_gnd), v(f.fog_col), v(f.zenith), v(f.horizon)], glow: bytemuck::cast(f.glow) }
    }
    /// Different enough to see in a reflection: the sun moved 1.5°, or a colour or a gain changed by 8 %
    fn differs(&self, o: &Self) -> bool {
        let far = |a: f32, b: f32, eps: f32| (a - b).abs() > 0.08 * a.abs().max(b.abs()) + eps;
        let sun = self.col[0].max_element().max(o.col[0].max_element()) > 1e-3;
        (sun && self.dir.dot(o.dir) < 0.99966 * self.dir.length() * o.dir.length())
            || self.col.iter().zip(&o.col).any(|(a, b)| (*a - *b).abs().max_element() > 0.08 * a.max_element().max(b.max_element()) + 1e-4)
            || self.glow.iter().zip(&o.glow).any(|(a, b)| far(*a, *b, 0.01))
    }
}

impl Probes {
    /// Room for `cap` probes of `size`² faces (a 1-probe 1×1 placeholder when cap = 0)
    pub(crate) fn new(device: &wgpu::Device, kit: &Kit, fmt: wgpu::TextureFormat, msaa: u32, cap: u32, size: u32, spot_bgl: &wgpu::BindGroupLayout, joint_buf: &wgpu::Buffer) -> Self {
        let (cap, size) = if cap == 0 { (1, 1) } else { (cap, size) };
        let mips = MIPS.min(32 - size.leading_zeros());
        let tex = device.create_texture(&wgpu::TextureDescriptor { label: Some("probes"), size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 6 * cap }, mip_level_count: mips, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba16Float, usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[], texture_binding_view_dimension: Some(wgpu::TextureViewDimension::CubeArray) });
        let view = tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::CubeArray), ..Default::default() });
        let buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("probe-table"), size: (std::mem::size_of::<ProbeU>() as u32 * cap) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let cap_tex = device.create_texture(&wgpu::TextureDescriptor { label: Some("probe-capture"), size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 6 }, mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format: fmt, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[], texture_binding_view_dimension: None });
        let cap_layers = (0..6).map(|k| cap_tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), base_array_layer: k, array_layer_count: Some(1), ..Default::default() })).collect();
        let cap_all = cap_tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let mk = |format, label| device.create_texture(&wgpu::TextureDescriptor { label: Some(label), size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: msaa,
            dimension: wgpu::TextureDimension::D2, format, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[], texture_binding_view_dimension: None }).create_view(&Default::default());
        let ms = (msaa > 1).then(|| mk(fmt, "probe-capture-ms"));
        let depth = mk(DEPTH, "probe-capture-depth");
        let frame_bufs = (0..MAX_FACES_PER_FRAME).map(|_| device.create_buffer(&wgpu::BufferDescriptor { label: Some("probe-frame"), size: std::mem::size_of::<FrameU>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })).collect();
        let mut pre_bgs = Vec::with_capacity((cap * mips) as usize);
        for p in 0..cap { for m in 0..mips {
            let dst = tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), base_mip_level: m, mip_level_count: Some(1), base_array_layer: 6 * p, array_layer_count: Some(6), ..Default::default() });
            pre_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("probe-prefilter"), layout: &kit.bgl, entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: kit.ubos[m as usize].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&cap_all) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&kit.smp) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&dst) },
            ] }));
        } }
        let ss = if size <= 1 { 1 } else { SHADOW };
        let sh_tex = device.create_texture(&wgpu::TextureDescriptor { label: Some("probe-shadow"), size: wgpu::Extent3d { width: ss, height: ss, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format: DEPTH, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[], texture_binding_view_dimension: None });
        // Sampled as the first layer of the sun maps, drawn as a plain texture
        let sh_view = sh_tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let sh_map = sh_tex.create_view(&Default::default());
        let sh_cam = device.create_buffer(&wgpu::BufferDescriptor { label: Some("probe-shadow-cam"), size: 256 * SHADOW_SLOTS as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let sh_bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("probe-shadow"), layout: spot_bgl, entries: &[
            wgpu::BindGroupEntry { binding: 20, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &sh_cam, offset: 0, size: wgpu::BufferSize::new(64) }) },
            wgpu::BindGroupEntry { binding: 23, resource: joint_buf.as_entire_binding() }] });
        Self { tex, view, buf, cap_layers, ms, depth, frame_bufs, frame_bgs: Vec::new(), pre_bgs, size, list: Vec::new(), ready: 0, pending: Vec::new(), rev: u64::MAX, sh_view, sh_map, sh_cam, sh_bg, held: None, seen: Vec::new() }
    }
    pub(crate) fn cap(&self) -> u32 { if self.size <= 1 { 0 } else { self.tex.depth_or_array_layers() / 6 } }
    pub(crate) fn mips(&self) -> u32 { self.tex.mip_level_count() }
    /// Writes the probe table and queues every face of every probe
    pub(crate) fn set(&mut self, queue: &wgpu::Queue, list: &[crate::scene::Probe]) {
        self.list = list.to_vec();
        let u: Vec<ProbeU> = list.iter().map(|p| ProbeU { pos: [p.pos[0], p.pos[1], p.pos[2], p.margin.max(1e-3)], lo: [p.min[0], p.min[1], p.min[2], 0.0], hi: [p.max[0], p.max[1], p.max[2], 0.0] }).collect();
        if !u.is_empty() { queue.write_buffer(&self.buf, 0, bytemuck::cast_slice(&u)); }
        self.reset();
        self.queue_all();
    }
    /// Forgets every capture (new probes or a new scene): none is used until it is captured again
    pub(crate) fn reset(&mut self) {
        self.ready = 0;
        self.pending.clear();
        self.held = None;
        self.seen.clear();
        self.seen.resize(self.list.len(), None);
    }
    /// Queues every probe once. A probe whose capture is under way is finished in the light it started in and comes last again; the
    /// others keep their turn, so asking every frame (time running fast) still gets round to all of them
    pub(crate) fn queue_all(&mut self) {
        let n = self.list.len() as u32;
        let (first, rest) = match self.pending.first() {
            Some(&(p, f)) if f > 0 => ((p + 1) % n.max(1), 6 - f as usize),
            Some(&(p, _)) => (p, 0),
            None => (0, 0),
        };
        self.pending.truncate(rest);
        self.pending.extend((0..n).flat_map(|k| (0..6).map(move |f| ((first + k) % n, f))));
    }
    /// Queues the probes last captured in a visibly different light, once the queue is empty
    pub(crate) fn queue_changed(&mut self, f: &FrameU) {
        if !self.pending.is_empty() || self.list.is_empty() { return; }
        let now = LightKey::of(f);
        for (p, s) in self.seen.iter().enumerate() {
            if s.as_ref().is_some_and(|s| s.differs(&now)) { self.pending.extend((0..6).map(|f| (p as u32, f))); }
        }
        // Nearest to the camera first
        let (list, eye) = (&self.list, Vec3::new(f.cam[0], f.cam[1], f.cam[2]));
        self.pending.sort_by(|a, b| { let d = |p: u32| Vec3::from(list[p as usize].pos).distance_squared(eye); d(a.0).total_cmp(&d(b.0)).then(a.cmp(b)) });
    }
}

/// Pipelines the capture draws with (the scene pass's own)
pub(crate) struct Res<'a> {
    pub pipes: &'a [Option<wgpu::RenderPipeline>], pub spec: &'a [wgpu::RenderPipeline], pub dpipes: &'a [Option<wgpu::RenderPipeline>], pub dspec: &'a [Option<wgpu::RenderPipeline>],
    pub sky: &'a wgpu::RenderPipeline, pub scene_bg: &'a wgpu::BindGroup, pub clear: [f64; 3],
}

/// What lights a capture besides the frame values: the lamps to pick from (as `pick_lights`), sprites and pools, the shadow pipeline
pub(crate) struct Lit<'a> {
    pub lights: &'a [crate::scene::Light], pub n_dyn: usize, pub n_fix: usize, pub fix_t: u32, pub pick: &'a mut Vec<(f32, u32)>,
    pub points: &'a crate::lightpoints::LightPoints, pub pools: &'a crate::lightpools::LightPools, pub shadow_pipe: &'a wgpu::RenderPipeline,
}

/// Frame values for a probe's six faces, taken when its first face is drawn; draws its sun shadow map (camera slot `slot`)
fn hold(enc: &mut wgpu::CommandEncoder, queue: &wgpu::Queue, sc: &SceneGpu, pr: &Probes, probe: &crate::scene::Probe, l: &mut Lit, slot: usize) -> Box<FrameU> {
    let mut f = Box::new(sc.frame_u);
    // Lamps near this probe. Spot tiles belong to the main camera's lamps: no per-frame spot shadows here (cached ones stay)
    crate::render::pick_lights(&mut f, l.lights, l.n_dyn, l.n_fix, l.fix_t, l.pick, Vec3::from(probe.pos), 1, false, false);
    f.rays = [0.0; 4]; // has a shadow map of its own with every caster in it
    f.hist = [0.0; 4]; // a capture must not hold what was on screen
    f.under = [[0.0; 4]; 3]; // nor what the camera looks through
    f.nlight[3] = 0.0; // the light clusters belong to the main camera: loop over every light instead
    if sc.shadow.is_none() { f.sun_col[3] = 0.0; }
    if f.sun_col[3] > 0.5 {
        let (lo, hi) = (Vec3::from(probe.min), Vec3::from(probe.max));
        let half = ((hi - lo).truncate().length() * 0.75).clamp(40.0, 300.0);
        let far = SHADOW_BACK + 1.5 * half;
        let to_sun = Vec3::new(f.sun_dir[0], f.sun_dir[1], f.sun_dir[2]).normalize();
        let up = if to_sun.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
        let at = Vec3::new((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, lo.z);
        let vp = Mat4::orthographic_rh(-half, half, -half, half, 0.0, far) * Mat4::look_to_rh(at + to_sun * SHADOW_BACK, -to_sun, up);
        f.shadow_vp = vp.to_cols_array_2d();
        f.shadow_px = [1.0 / SHADOW as f32, -1.0 / far, 2.0 * half / SHADOW as f32, 0.0];
        f.detail[2] = 0.0;
        f.shadow_px2[2] = 1.0; // one cascade that fills the whole map
        queue.write_buffer(&pr.sh_cam, 256 * slot as u64, bytemuck::cast_slice(&f.shadow_vp));
        super::fixed_shadow::draw_map(enc, sc, &pr.sh_map, &pr.sh_bg, 256 * slot as u32, l.shadow_pipe, Some(&crate::cull::visibility::frustum(&vp, true)));
    }
    f
}

/// Captures up to `budget` pending faces, and prefilters a probe once its sixth face is drawn. Faces of one frame share the
/// six capture layers; this is safe because each probe's prefilter is recorded right after its sixth face, before a later
/// face can overwrite the layers
pub(crate) fn record(enc: &mut wgpu::CommandEncoder, queue: &wgpu::Queue, sc: &SceneGpu, pr: &mut Probes, kit: &Kit, r: &Res, l: &mut Lit, budget: usize) {
    let take = pr.pending.len().min(budget.max(1)).min(pr.frame_bgs.len());
    let poff = if sc.outdoor { 0 } else { 6 };
    let mut starts = 0;
    for slot in 0..take {
        let (p, face) = pr.pending.remove(0);
        let Some(probe) = pr.list.get(p as usize).copied() else { continue };
        if face == 0 || pr.held.is_none() {
            pr.held = Some(hold(enc, queue, sc, pr, &probe, l, starts));
            starts += 1;
            pr.seen[p as usize] = Some(LightKey::of(&sc.frame_u));
        }
        let pos = Vec3::from(probe.pos);
        let (fwd, up) = FACES[face as usize];
        let vp = Mat4::perspective_infinite_reverse_rh(std::f32::consts::FRAC_PI_2, 1.0, 0.05) * Mat4::look_to_rh(pos, fwd, up);
        let mut f = **pr.held.as_ref().expect("held frame values");
        f.view_proj = vp.to_cols_array_2d();
        f.inv_vp = (vp.as_dmat4() * glam::DMat4::from_translation(pos.as_dvec3())).inverse().as_mat4().to_cols_array_2d();
        f.cam = [pos.x, pos.y, pos.z, 1.0];
        f.cam_fwd = [fwd.x, fwd.y, fwd.z, 0.0];
        f.shadow_px[3] = pr.size as f32 * 0.5;
        // No probes inside a capture; w = face pixels per main-view pixel, so light points keep the angle they have on screen
        f.probe = [0.0, 0.0, 0.0, pr.size as f32 * 0.5 / sc.frame_u.shadow_px[3].max(1.0)];
        queue.write_buffer(&pr.frame_bufs[slot], 0, bytemuck::bytes_of(&f));
        let planes = crate::cull::visibility::frustum(&vp, false);
        let layer = &pr.cap_layers[face as usize];
        let (view, resolve) = match &pr.ms { Some(m) => (m, Some(layer)), None => (layer, None) };
        let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor { multiview_mask: None, label: Some("probe-capture"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None, view, resolve_target: resolve,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: r.clear[0], g: r.clear[1], b: r.clear[2], a: 1.0 }), store: if resolve.is_some() { wgpu::StoreOp::Discard } else { wgpu::StoreOp::Store } } })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &pr.depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Discard }), stencil_ops: None }),
            timestamp_writes: None, occlusion_query_set: None });
        rp.set_bind_group(0, &pr.frame_bgs[slot], &[]);
        rp.set_bind_group(2, r.scene_bg, &[]);
        if sc.outdoor && !sc.draws.is_empty() { rp.set_pipeline(r.sky); rp.set_bind_group(1, &sc.draws[0].mat.bg, &[]); rp.draw(0..3, 0..1); }
        for d in sc.draws.iter().filter(|d| d.pipe < P_BLEND && d.show && !d.disp) {
            let part = &sc.parts[d.inst];
            let n = part.data.len() as u32;
            if part.moving || part.skin.is_some() || n == 0 || part.gen == 0 { continue; }
            let Some((ib, ni)) = d.lods.first() else { continue };
            if *ni == 0 { continue; }
            rp.set_pipeline(super::scene::pick(r.pipes, r.spec, r.dpipes, r.dspec, d, poff));
            rp.set_bind_group(1, &d.mat.bg, &[]);
            rp.set_vertex_buffer(0, d.vb.slice(..));
            rp.set_vertex_buffer(1, part.buf.slice(..));
            rp.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
            super::draw_inside(&mut rp, part, &planes, *ni);
        }
        l.pools.draw(&mut rp, &f.glow);
        l.points.draw(&mut rp, crate::lightpoints::Side::All);
        drop(rp);
        if face == 5 {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("probe-prefilter"), timestamp_writes: None });
            cp.set_pipeline(&kit.pipe);
            let mips = pr.mips();
            for m in 0..mips {
                let s = (pr.size >> m).max(1);
                cp.set_bind_group(0, &pr.pre_bgs[(p * mips + m) as usize], &[]);
                cp.dispatch_workgroups(s.div_ceil(8), s.div_ceil(8), 6);
            }
            if p == pr.ready { pr.ready = p + 1; }
        }
    }
}
