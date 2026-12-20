// Grass near layer (shader src/grass.wgsl). The caller passes the grass clump mesh, ground height, exclusion mask, bands and heightmap (scene::GrassField).
// World-fixed tiles (7.5 m) are drawn only within 30 m of the camera; each tile's clump count is scaled by (3 m / nearest distance)².
use glam::{Mat4, Vec3, Vec4};

const TILE: f32 = 7.5;
const R: f32 = 30.0;
const MAX_TILES: usize = 128;
/// Bare ground map (src/grass.wgsl fs_bare): a BARE_M square around the camera at BARE_PX pixels (0.125 m); the center snaps to BARE_STEP cells and is rebaked only when that cell changes
const BARE_M: f32 = 80.0;
const BARE_PX: u32 = 640;
const BARE_STEP: f32 = 8.0;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GrassU { cfg: [f32; 4], wind: [f32; 4], mask: [f32; 4], mflag: [f32; 4], strip: [f32; 4], hm: [f32; 4], hmn: [f32; 4], bare: [f32; 4], mesh: [f32; 4], tiles: [[f32; 4]; MAX_TILES] }

/// Cell spacing \[m\] per quality tier: off on low
pub fn spacing(quality: &str) -> f32 { match quality { "medium" => 0.24, "high" | "native" => 0.16, _ => 0.0 } }

/// Clump order shuffle stride: an integer coprime to n and close to n x 0.618
fn perm_stride(n: u32) -> u32 {
    fn gcd(mut a: u32, mut b: u32) -> u32 { while b != 0 { (a, b) = (b, a % b); } a }
    let mut s = ((n as f32 * 0.618_034).round() as u32).max(1);
    while gcd(s, n) != 1 { s += 1; }
    s
}

struct Hm { h: Vec<f32>, w: usize, rows: usize, origin: [f32; 2], size: [f32; 2], n: [f32; 2] }

pub struct Grass {
    pipe: wgpu::RenderPipeline,
    bg: wgpu::BindGroup,
    buf: wgpu::Buffer,
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    nidx: u32,
    u: GrassU,
    tm: f32,
    n: u32,
    full: u32,
    ground: f32,
    hm: Option<Hm>,
    /// Tiles to draw this frame (instance, clump count). Cleared and refilled each frame (capacity reserved up front)
    draws: Vec<(u32, u32)>,
    bare_pipe: wgpu::RenderPipeline,
    bare_bg: wgpu::BindGroup,
    bare_buf: wgpu::Buffer,
    bare_view: wgpu::TextureView,
    /// Baked center (cell index). Differs from Some while waiting for the next bake
    bare_at: Option<(i32, i32)>,
    bare_want: (i32, i32),
    /// True when the shader extension defines no `ext_bare` mask (bake always returns 0 -> skip entirely)
    bare_disabled: bool,
    /// Clump spacing per lawn spacing (1 for lawn clumps; mesh spacing / high-tier lawn spacing for mesh clumps)
    sp_scale: f32,
    /// Mesh clumps: clump order in a tile (random rank, so far tiles thin out without a lattice of rows). Rewritten when the spacing changes
    order: Option<(wgpu::Buffer, Vec<u32>, bool)>,
}

/// Most clumps per tile for mesh clumps (size of the order table)
const MAX_ORDER: u32 = 4096;

/// Cells 0..n in a fixed pseudo-random order (rank by an integer hash of the cell index)
fn random_order(n: u32) -> Vec<u32> {
    let h = |k: u32| { let mut x = k.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B; x ^= x >> 16; x = x.wrapping_mul(0x7FEB_352D); x ^= x >> 15; x = x.wrapping_mul(0x846C_A68B); x ^ (x >> 16) };
    let mut v: Vec<u32> = (0..n).collect();
    v.sort_by_key(|&k| h(k));
    v.resize(MAX_ORDER as usize, 0);
    v
}


impl Grass {
    /// Change the clump spacing at runtime (quality step-down). false if the tile grid would not fit (keep the old spacing)
    pub fn set_spacing(&mut self, sp: f32) -> bool {
        let sp = sp * self.sp_scale;
        let cells = ((TILE / sp).round() as u32).max(1);
        let tm = cells as f32 * sp;
        let n = ((2.0 * R) / tm).ceil() as u32 + 1;
        if sp <= 0.0 || (n * n) as usize > MAX_TILES { return false; }
        let full = cells * cells;
        if let Some(o) = &mut self.order { if full > MAX_ORDER { return false; } o.1 = random_order(full); o.2 = true; }
        self.u.cfg = [sp, cells as f32, perm_stride(full) as f32, full as f32];
        (self.tm, self.n, self.full) = (tm, n, full);
        true
    }
    /// None on quality tier low or without data
    #[allow(clippy::too_many_arguments)]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, field: &crate::scene::GrassField, quality: &str, frame_bgl: &wgpu::BindGroupLayout,
               format: wgpu::TextureFormat, msaa: u32, depth: wgpu::TextureFormat, shader_src: &str) -> Option<Self> {
        let sp_scale = field.mesh.map_or(1.0, |m| m.spacing.max(0.05) / spacing("high"));
        let sp = spacing(quality) * sp_scale;
        if sp <= 0.0 { return None; }
        let (verts, idx) = (&field.clump_verts, &field.clump_idx);
        use wgpu::util::DeviceExt;
        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("grass-vb"), contents: bytemuck::cast_slice(verts), usage: wgpu::BufferUsages::VERTEX });
        let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("grass-ib"), contents: bytemuck::cast_slice(idx), usage: wgpu::BufferUsages::INDEX });
        let mk = |data: &[u8], w: u32, h: u32, fmt: wgpu::TextureFormat| device.create_texture_with_data(queue, &wgpu::TextureDescriptor { texture_binding_view_dimension: None, label: Some("grass"), size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: fmt, usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[] },
            wgpu::util::TextureDataOrder::LayerMajor, data).create_view(&Default::default());
        let r8_1 = || mk(&[0u8], 1, 1, wgpu::TextureFormat::R8Unorm);
        let f32_1 = || mk(bytemuck::cast_slice(&[0f32]), 1, 1, wgpu::TextureFormat::R32Float);
        let mut u: GrassU = bytemuck::Zeroable::zeroed();
        let ground = field.ground;
        let mask_v = match &field.mask {
            Some(m) => { u.mask = [m.origin[0], m.origin[1], m.size[0], m.size[1]]; u.mflag[0] = 1.0; mk(&m.data, m.w, m.h, wgpu::TextureFormat::R8Unorm) }
            None => r8_1(),
        };
        u.mflag[1] = -1.0;
        if let Some((p, half)) = field.strip { u.strip = p; u.mflag[1] = half; }
        // If a heightmap exists: root height and grass coverage (R32Float)
        let mut hm = None;
        let (hm_v, gm_v) = if let Some(m) = &field.height {
            let gv = match &m.share { Some((d, w, h)) => mk(bytemuck::cast_slice(d), *w, *h, wgpu::TextureFormat::R32Float), None => f32_1() };
            u.hm = [m.origin[0], m.origin[1], m.size[0], m.size[1]];
            u.hmn = [m.n[0], m.n[1], 0.0, 0.0]; u.mflag[2] = 1.0;
            hm = Some(Hm { h: m.h.clone(), w: m.w as usize, rows: m.rows as usize, origin: m.origin, size: m.size, n: m.n });
            (mk(bytemuck::cast_slice(&m.h), m.w, m.rows, wgpu::TextureFormat::R32Float), gv)
        } else { (f32_1(), f32_1()) };
        let cells = ((TILE / sp).round() as u32).max(1);
        let tm = cells as f32 * sp;
        let n = ((2.0 * R) / tm).ceil() as u32 + 1;
        if (n * n) as usize > MAX_TILES { return None; }
        let full = cells * cells;
        if field.mesh.is_some() && full > MAX_ORDER { return None; }
        u.cfg = [sp, cells as f32, perm_stride(full) as f32, full as f32];
        u.wind[3] = ground;
        if let Some(m) = &field.mesh { u.mesh = [1.0, m.scale[0], m.scale[1], 0.0]; }
        let buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("grass-u"), size: std::mem::size_of::<GrassU>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let vs = wgpu::ShaderStages::VERTEX;
        let tex = |b| wgpu::BindGroupLayoutEntry { binding: b, visibility: vs, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("grass"), entries: &[
            wgpu::BindGroupLayoutEntry { binding: 10, visibility: vs | wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
            tex(11), tex(12), tex(13), tex(14),
            wgpu::BindGroupLayoutEntry { binding: 15, visibility: vs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None }] });
        let order_v = if field.mesh.is_some() { random_order(full) } else { vec![0; MAX_ORDER as usize] };
        let order_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("grass-order"), contents: bytemuck::cast_slice(&order_v), usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST });
        let bare_tex = device.create_texture(&wgpu::TextureDescriptor { texture_binding_view_dimension: None, label: Some("grass-bare"), size: wgpu::Extent3d { width: BARE_PX, height: BARE_PX, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::R8Unorm, usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[] });
        let bare_view = bare_tex.create_view(&Default::default());
        let tv = wgpu::BindingResource::TextureView;
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &bgl, entries: &[
            wgpu::BindGroupEntry { binding: 10, resource: buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 11, resource: tv(&mask_v) },
            wgpu::BindGroupEntry { binding: 12, resource: tv(&hm_v) }, wgpu::BindGroupEntry { binding: 13, resource: tv(&gm_v) }, wgpu::BindGroupEntry { binding: 14, resource: tv(&bare_view) },
            wgpu::BindGroupEntry { binding: 15, resource: order_buf.as_entire_binding() }] });
        let src = format!("{shader_src}\n{}", include_str!("grass.wgsl"));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("grass"), source: wgpu::ShaderSource::Wgsl(src.into()) });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(frame_bgl), Some(&bgl)], immediate_size: 0 });
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: Some("grass"), layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_grass"), compilation_options: Default::default(), buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 14 * 4, step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Float32x4] })] },
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_grass"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState { format: depth, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::GreaterEqual), stencil: Default::default(), bias: Default::default() }),
            multisample: wgpu::MultisampleState { count: msaa, ..Default::default() }, multiview_mask: None, cache: None });
        let bare_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("grass-bare-u"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let bbgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("grass-bare"), entries: &[
            wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None }] });
        let bare_bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &bbgl, entries: &[wgpu::BindGroupEntry { binding: 0, resource: bare_buf.as_entire_binding() }] });
        let blayout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(frame_bgl), Some(&bbgl)], immediate_size: 0 });
        let bare_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: Some("grass-bare"), layout: Some(&blayout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_bare"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_bare"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::R8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
            primitive: Default::default(), depth_stencil: None, multisample: Default::default(), multiview_mask: None, cache: None });
        Some(Self { pipe, bg, buf, vb, ib, nidx: idx.len() as u32, u, tm, n, full, ground, hm, draws: Vec::with_capacity(MAX_TILES), bare_pipe, bare_bg, bare_buf, bare_view, bare_at: None, bare_want: (0, 0), bare_disabled: false, sp_scale, order: field.mesh.is_some().then(|| (order_buf, Vec::new(), false)) })
    }

    /// Disable the `grass-bare` mask bake pass when no `ShaderExt` is active (`DEFAULT_HOOKS::ext_bare` always returns 0).
    pub fn set_bare_disabled(&mut self, disabled: bool) {
        self.bare_disabled = disabled;
    }

    /// Ground height (Y-up axes x, z -> y). With a heightmap, bilinear as in the shader
    fn ground_at(&self, x: f32, z: f32) -> f32 {
        let Some(h) = &self.hm else { return self.ground };
        let uv = [((x - h.origin[0]) / h.size[0] * (h.n[0] - 1.0) + 0.5) / h.n[0], ((-z - h.origin[1]) / h.size[1] * (h.n[1] - 1.0) + 0.5) / h.n[1]];
        let q = [uv[0] * h.w as f32 - 0.5, uv[1] * h.rows as f32 - 0.5];
        let (i, j) = (q[0].floor(), q[1].floor());
        let (fx, fy) = (q[0] - i, q[1] - j);
        let at = |a: f32, b: f32| h.h[(b.clamp(0.0, h.rows as f32 - 1.0) as usize) * h.w + a.clamp(0.0, h.w as f32 - 1.0) as usize];
        let top = at(i, j) * (1.0 - fx) + at(i + 1.0, j) * fx;
        let bot = at(i, j + 1.0) * (1.0 - fx) + at(i + 1.0, j + 1.0) * fx;
        top * (1.0 - fy) + bot * fy
    }

    /// Every frame (before the scene pass): set tile instances and clump counts and upload values. cam: ENU, wind: ENU wind \[m/s\], time \[s\]
    pub fn prepare(&mut self, queue: &wgpu::Queue, view_proj: Mat4, cam: Vec3, time: f32, wind: [f32; 2]) {
        self.draws.clear();
        let (cx, cy, cz) = (cam.x, cam.z, -cam.y); // Y-up axes
        let hc = cy - self.ground_at(cx, cz);
        let (tm, n) = (self.tm, self.n as i32);
        let c0x = ((cx / tm).floor() - (n - 1) as f32 / 2.0).floor() as i32;
        let c0z = ((cz / tm).floor() - (n - 1) as f32 / 2.0).floor() as i32;
        // Visibility test: the four side planes of the screen (near and far planes skipped because of the reverse-Z infinite projection)
        let m = view_proj.transpose();
        let planes = [m.w_axis + m.x_axis, m.w_axis - m.x_axis, m.w_axis + m.y_axis, m.w_axis - m.y_axis];
        let mut k = 0usize;
        for j in 0..n { for i in 0..n {
            let (ox, oz) = ((c0x + i) as f32 * tm, (c0z + j) as f32 * tm);
            self.u.tiles[k] = [ox, oz, 0.0, 0.0];
            let nx = cx.clamp(ox, ox + tm) - cx; let nz = cz.clamp(oz, oz + tm) - cz;
            let near_d = (nx * nx + nz * nz + hc * hc).sqrt();
            if near_d < R {
                let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                for (a, b) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5)] { let y = self.ground_at(ox + a * tm, oz + b * tm); lo = lo.min(y); hi = hi.max(y); }
                let c = Vec4::new(ox + tm / 2.0, -(oz + tm / 2.0), (lo + hi) / 2.0 + 0.3, 1.0);
                let rad = tm * 0.75 + 1.0 + (hi - lo) / 2.0;
                if planes.iter().all(|p| p.dot(c) > -rad * p.truncate().length()) {
                    let fr = (3.0 / near_d.max(3.0)).powi(2).clamp(0.05, 1.0);
                    self.draws.push((k as u32, ((self.full as f32 * fr).ceil() as u32).max(1)));
                }
            }
            k += 1;
        } }
        self.u.wind = [wind[0], -wind[1], time % 3600.0, self.ground];
        // Bare ground map: rebake when the center cell changes. The shader uses the baked map only when it matches the current cell
        self.bare_want = ((cam.x / BARE_STEP).round() as i32, (cam.y / BARE_STEP).round() as i32);
        let c = self.bare_at.unwrap_or(self.bare_want);
        self.u.bare = [c.0 as f32 * BARE_STEP - BARE_M / 2.0, c.1 as f32 * BARE_STEP - BARE_M / 2.0, BARE_M, if self.bare_at.is_some() { 1.0 } else { 0.0 }];
        queue.write_buffer(&self.buf, 0, bytemuck::bytes_of(&self.u));
        if let Some((b, v, dirty)) = &mut self.order { if *dirty { queue.write_buffer(b, 0, bytemuck::cast_slice(v)); *dirty = false; } }
    }

    /// Before the scene pass: rebake the bare ground map if it does not match the current cell. frame_bg = frame value group (including extension resources, image). After a bake, its values go into the shader values
    /// The bare ground map must be rebaked this frame (center cell changed and grass is actually visible)
    pub fn needs_bake(&self) -> bool { !self.bare_disabled && !self.draws.is_empty() && self.bare_at != Some(self.bare_want) }
    pub fn bake(&mut self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, frame_bg: &wgpu::BindGroup, ts: Option<wgpu::RenderPassTimestampWrites>) {
        if !self.needs_bake() { return; }
        let c = self.bare_want;
        let o = [c.0 as f32 * BARE_STEP - BARE_M / 2.0, c.1 as f32 * BARE_STEP - BARE_M / 2.0, BARE_M, BARE_PX as f32];
        queue.write_buffer(&self.bare_buf, 0, bytemuck::cast_slice(&o));
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor { multiview_mask: None, label: Some("grass-bare"), color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None, view: &self.bare_view, resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })], depth_stencil_attachment: None, timestamp_writes: ts, occlusion_query_set: None });
            rp.set_pipeline(&self.bare_pipe); rp.set_bind_group(0, frame_bg, &[]); rp.set_bind_group(1, &self.bare_bg, &[]); rp.draw(0..3, 0..1);
        }
        self.bare_at = Some(c);
        self.u.bare = [o[0], o[1], BARE_M, 1.0];
        queue.write_buffer(&self.buf, 0, bytemuck::bytes_of(&self.u));
    }

    /// Inside the scene pass (with group 0 = frame values bound). Changes group 1 and the pipeline, so the caller must rebind them
    pub fn draw(&self, rp: &mut wgpu::RenderPass) {
        if self.draws.is_empty() { return; }
        rp.set_pipeline(&self.pipe); rp.set_bind_group(1, &self.bg, &[]);
        rp.set_vertex_buffer(0, self.vb.slice(..)); rp.set_index_buffer(self.ib.slice(..), wgpu::IndexFormat::Uint32);
        for &(k, c) in &self.draws { rp.draw_indexed(0..self.nidx, 0, k * self.full..k * self.full + c); }
    }
}
