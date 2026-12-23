//! Half-resolution planar water reflection pass (`Renderer::set_water_reflection`, `set_water_reflection_auto`).
//! Renders the scene (sky, opaque, alpha-cut) from the main camera mirrored in one water plane into a single half-resolution
//! target, every 2nd frame (every 8th from 80 m over the water) unless the camera moves or rotates significantly. The plane is given, or chosen from the water in view.
use crate::render::{FrameU, SceneGpu, View, DEPTH, P_BLEND};
use glam::{DMat4, Mat4, Vec3, Vec4};

/// Half-res planar reflection target, mirrored frame uniform buffer, and throttle state.
pub(crate) struct WaterRefl {
    pub(crate) tex: wgpu::Texture,
    pub(crate) view: wgpu::TextureView,
    ms: Option<wgpu::TextureView>,
    depth: wgpu::TextureView,
    pub(crate) size: (u32, u32),
    pub(crate) frame_buf: wgpu::Buffer,
    pub(crate) frame_bg: Option<wgpu::BindGroup>,
    last_eye: Vec3,
    last_fwd: Vec3,
    last_up: Vec3,
    last_frame: u64,
    last_vote: u64,
    dirty: bool,
    /// Water plane of the picture (unit normal, distance), None = nothing to mirror
    plane: Option<Vec4>,
    /// Draw this frame, with these values
    go: bool,
    look_vp: [[f32; 4]; 4],
    clip_vp: [[f32; 4]; 4],
    inv_vp: [[f32; 4]; 4],
    eye: [f32; 4],
    /// Mirrored view direction, w = depth pull of layered parts
    fwd: [f32; 4],
    kpx: f32,
    /// Instances the mirrored camera sees, and draws over them: draw, detail level, first, count, from the part's own buffer
    scratch: Vec<[f32; 20]>,
    inst: wgpu::Buffer,
    cmds: Vec<(u32, u32, u32, u32, bool)>,
    cand: Vec<(Vec4, f32)>,
    /// Part of the picture the water in view reads: left, top, width, height in pixels
    crop: [u32; 4],
}

impl WaterRefl {
    pub(crate) fn new(device: &wgpu::Device, fmt: wgpu::TextureFormat, msaa: u32, rsize: (u32, u32)) -> Self {
        let size = ((rsize.0 + 1) / 2, (rsize.1 + 1) / 2);
        let (tex, view, ms, depth) = Self::alloc(device, fmt, msaa, size);
        let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water-refl-frame"),
            size: std::mem::size_of::<FrameU>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            tex,
            view,
            ms,
            depth,
            size,
            frame_buf,
            frame_bg: None,
            last_eye: Vec3::ZERO,
            last_fwd: Vec3::X,
            last_up: Vec3::Z,
            last_frame: 0,
            last_vote: 0,
            dirty: true,
            plane: None,
            go: false,
            look_vp: [[0.0; 4]; 4],
            clip_vp: [[0.0; 4]; 4],
            inv_vp: [[0.0; 4]; 4],
            eye: [0.0; 4],
            fwd: [0.0; 4],
            kpx: 0.0,
            scratch: Vec::new(),
            inst: Self::inst_buf(device, 1 << 16),
            cmds: Vec::new(),
            cand: Vec::with_capacity(RAYS.0 * RAYS.1),
            crop: [0; 4],
        }
    }

    fn alloc(
        device: &wgpu::Device,
        fmt: wgpu::TextureFormat,
        msaa: u32,
        size: (u32, u32),
    ) -> (wgpu::Texture, wgpu::TextureView, Option<wgpu::TextureView>, wgpu::TextureView) {
        let ext = wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 };
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("water-refl"),
            size: ext,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: fmt,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = tex.create_view(&Default::default());
        let mk = |format, label| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: ext,
                mip_level_count: 1,
                sample_count: msaa,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            }).create_view(&Default::default())
        };
        let ms = (msaa > 1).then(|| mk(fmt, "water-refl-ms"));
        let depth = mk(DEPTH, "water-refl-depth");
        (tex, view, ms, depth)
    }

    pub(crate) fn resize(&mut self, device: &wgpu::Device, fmt: wgpu::TextureFormat, msaa: u32, rsize: (u32, u32)) {
        let size = ((rsize.0 + 1) / 2, (rsize.1 + 1) / 2);
        if self.size == size && self.ms.is_some() == (msaa > 1) {
            return;
        }
        let (tex, view, ms, depth) = Self::alloc(device, fmt, msaa, size);
        self.tex = tex;
        self.view = view;
        self.ms = ms;
        self.depth = depth;
        self.size = size;
        self.dirty = true;
    }

    pub(crate) fn invalidate(&mut self) {
        self.dirty = true;
    }
}

/// Which water the planar pass mirrors
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Mirror { Level(f32), Auto }

/// Flat piece of a water part in part space: height, box (x0, y0, x1, y1)
pub(crate) type Patch = [f32; 5];

/// Flat pieces of a part's water surfaces (`mode: 5`, not the open sea with its waves), one per 128 m square and 0.25 m of height
pub(crate) fn patches(part: &crate::scene::Part) -> Vec<Patch> {
    let mut m: std::collections::BTreeMap<[i32; 3], (Patch, f32)> = Default::default();
    for p in part.prims.iter().filter(|p| p.mat.mode == 5 && !p.mat.ground) {
        for t in p.idx.chunks_exact(3) {
            let v = [0, 1, 2].map(|k| Vec3::from(p.verts[t[k] as usize].pos));
            let c = (v[0] + v[1] + v[2]) / 3.0;
            let area = (v[1] - v[0]).cross(v[2] - v[0]).length().max(1e-6);
            let (lo, hi) = (v[0].min(v[1]).min(v[2]), v[0].max(v[1]).max(v[2]));
            let key = [(c.z * 4.0).round() as i32, (c.x / 128.0).floor() as i32, (c.y / 128.0).floor() as i32];
            let e = m.entry(key).or_insert(([0.0, f32::MAX, f32::MAX, f32::MIN, f32::MIN], 0.0));
            e.0 = [e.0[0] + c.z * area, e.0[1].min(lo.x), e.0[2].min(lo.y), e.0[3].max(hi.x), e.0[4].max(hi.y)];
            e.1 += area;
        }
    }
    m.into_values().map(|(mut p, a)| { p[0] /= a; p }).collect()
}

/// Rays per vote (columns, rows) and frames between votes
const RAYS: (usize, usize) = (12, 9);
const VOTE_EVERY: u64 = 8;
/// Votes below which a reflection is too small or too faint to draw the scene again: one ray at a grazing angle, or five looking down
const LEAST: f32 = 0.1;

/// Plane (unit normal, distance from the origin) of the water that would show the strongest reflection from this view: rays over the
/// picture, each voting for the nearest water it meets, weighted by its Fresnel reflectance. `now` keeps its place until another is clearly
/// stronger. None = no water in view
fn vote(parts: &[crate::render::PartGpu], v: &View, now: Option<Vec4>, cand: &mut Vec<(Vec4, f32)>) -> Option<Vec4> {
    cand.clear();
    let frustum = crate::cull::visibility::frustum(&v.view_proj, false);
    let inv = (v.view_proj.as_dmat4() * DMat4::from_translation(v.eye.as_dvec3())).inverse();
    let mut hit = [(f32::MAX, Vec4::ZERO, 0.0f32); RAYS.0 * RAYS.1];
    let mut dirs = [Vec3::ZERO; RAYS.0 * RAYS.1];
    for (k, d) in dirs.iter_mut().enumerate() {
        let (x, y) = (((k % RAYS.0) as f64 + 0.5) / RAYS.0 as f64 * 2.0 - 1.0, ((k / RAYS.0) as f64 + 0.5) / RAYS.1 as f64 * 2.0 - 1.0);
        *d = inv.project_point3(glam::DVec3::new(x, y, 1.0)).as_vec3().normalize();
    }
    for p in parts.iter().filter(|p| !p.water.is_empty() && p.show) {
        for (m, s) in p.data.iter().zip(&p.sph) {
            if s[3] < 0.0 || !crate::cull::visibility::inside(&frustum, s) { continue; }
            let m = Mat4::from_cols_slice(&m[..16]);
            let n = m.z_axis.truncate().normalize_or(Vec3::Z);
            for w in &p.water {
                let (a, b) = (m.transform_point3(Vec3::new(w[1], w[2], w[0])), m.transform_point3(Vec3::new(w[3], w[4], w[0])));
                let c = m.transform_point3(Vec3::new(w[1], w[4], w[0]));
                let e = m.transform_point3(Vec3::new(w[3], w[2], w[0]));
                let (lo, hi) = (a.min(b).min(c).min(e), a.max(b).max(c).max(e));
                let d = n.dot((a + b) * 0.5);
                let h = n.dot(v.eye) - d;
                if h <= 0.05 { continue; }
                for (k, r) in dirs.iter().enumerate() {
                    let down = -n.dot(*r);
                    if down <= 1e-5 { continue; }
                    let t = h / down;
                    if t >= hit[k].0 { continue; }
                    let q = v.eye + *r * t;
                    if q.x < lo.x || q.x > hi.x || q.y < lo.y || q.y > hi.y { continue; }
                    hit[k] = (t, n.extend(d), 0.02 + 0.98 * (1.0 - down).max(0.0).powi(5));
                }
            }
        }
    }
    // Neighbouring pieces of one level are one plane: their heights agree where the ray met them
    for (k, &(t, pl, w)) in hit.iter().enumerate() {
        if t == f32::MAX { continue; }
        let q = v.eye + dirs[k] * t;
        match cand.iter_mut().find(|(c, _)| off(*c, q).abs() < 0.1) { Some(c) => c.1 += w, None => cand.push((pl, w)) }
    }
    let best = cand.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1))?;
    if let Some(now) = now {
        let kept: f32 = hit.iter().enumerate().filter(|(k, h)| h.0 < f32::MAX && off(now, v.eye + dirs[*k] * h.0).abs() < 0.1).map(|(_, h)| h.2).sum();
        if kept >= 0.5 * LEAST && best.1 < 1.25 * kept { return Some(now); }
    }
    (best.1 >= LEAST).then_some(best.0)
}
/// Room around the water for what its ripples read next to it, and for a camera that moved since the picture was drawn (share of the picture)
const RIM: f32 = 0.08;

/// How far off the mirrored plane water may lie and still show the picture \[m\], `far` metres from an eye `h` over the plane (`w_tol` in shader.wgsl)
fn slack(h: f32, far: f32) -> f32 { (0.15 * h).clamp(0.05, 1.0).max((0.01 * far).min(4.0)) }

/// Part of the mirrored picture (NDC x0, y0, x1, y1) that water lying in `plane` can read, `vp` being the look-up matrix. None = none in view
fn reach(parts: &[crate::render::PartGpu], v: &View, plane: Vec4, vp: &Mat4) -> Option<[f32; 4]> {
    let frustum = crate::cull::visibility::frustum(&v.view_proj, false);
    let (mut lo, mut hi) = (glam::Vec2::MAX, glam::Vec2::MIN);
    for p in parts.iter().filter(|p| !p.water.is_empty() && p.show) {
        for (m, s) in p.data.iter().zip(&p.sph) {
            if s[3] < 0.0 || !crate::cull::visibility::inside(&frustum, s) { continue; }
            let m = Mat4::from_cols_slice(&m[..16]);
            for w in &p.water {
                let c = [(w[1], w[2]), (w[3], w[2]), (w[3], w[4]), (w[1], w[4])].map(|(x, y)| m.transform_point3(Vec3::new(x, y, w[0])));
                // as far off the plane as the shader still mirrors, plus the rounding of the pieces' heights
                let far = c.iter().map(|q| q.distance(v.eye)).fold(0.0, f32::max);
                if c.iter().all(|q| off(plane, *q).abs() > slack(off(plane, v.eye), far) + 0.25) { continue; }
                // cut by the sides of the picture and the eye plane, then take the box
                let mut poly = [Vec4::ZERO; 12];
                let mut n = 4;
                for k in 0..4 { poly[k] = *vp * c[k].extend(1.0); }
                for side in 0..5 {
                    let d = |q: Vec4| match side { 0 => q.w - 1e-3, 1 => q.w + q.x, 2 => q.w - q.x, 3 => q.w + q.y, _ => q.w - q.y };
                    let (src, len) = (poly, n);
                    n = 0;
                    for k in 0..len {
                        let (a, b) = (src[k], src[(k + 1) % len]);
                        let (da, db) = (d(a), d(b));
                        if da >= 0.0 { poly[n] = a; n += 1; }
                        if (da >= 0.0) != (db >= 0.0) { poly[n] = a + (b - a) * (da / (da - db)); n += 1; }
                    }
                }
                for q in &poly[..n] { let q = q.truncate().truncate() / q.w; lo = lo.min(q); hi = hi.max(q); }
            }
        }
    }
    let r = 2.0 * RIM;
    (lo.x < hi.x).then(|| [(lo.x - r).max(-1.0), (lo.y - r).max(-1.0), (hi.x + r).min(1.0), (hi.y + r).min(1.0)])
}
/// Height of a point over a plane
fn off(p: Vec4, q: Vec3) -> f32 { p.truncate().dot(q) - p.w }

/// The camera mirrored in `plane`: the main camera's own matrix behind the reflection (so roll, lens and jitter carry over), turned upside
/// down, which keeps the winding of the triangles. Returns (matrix for looking a water point up in the picture, the same with the near plane
/// laid on the water so nothing below it is drawn, depth pull of layered parts). None = the camera is under water or sees none of it
fn mirror(v: &View, plane: Vec4) -> Option<(DMat4, Mat4, f32)> {
    let h = off(plane, v.eye);
    if h <= 0.05 { return None; }
    let (n, d) = (plane.truncate().as_dvec3(), plane.w as f64);
    let refl = DMat4::from_cols((glam::DVec3::X - 2.0 * n.x * n).extend(0.0), (glam::DVec3::Y - 2.0 * n.y * n).extend(0.0), (glam::DVec3::Z - 2.0 * n.z * n).extend(0.0), (2.0 * d * n).extend(1.0));
    let vp = DMat4::from_scale(glam::DVec3::new(1.0, -1.0, 1.0)) * v.view_proj.as_dmat4() * refl;
    // Steepest climb over the water per unit of view depth, at the corners of the picture: depth stays in 0..1 up to there
    let eye = v.eye.as_dvec3() - 2.0 * h as f64 * n;
    let rel = vp * DMat4::from_translation(eye);
    let inv = rel.inverse();
    let climb = [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)].iter().map(|&(x, y)| { let p = inv.project_point3(glam::DVec3::new(x, y, 1.0)); n.dot(p) / rel.row(3).dot(p.extend(1.0)) }).fold(0.0f64, f64::max);
    if climb < 1e-5 { return None; }
    // a few centimetres under the surface, so the shoreline has no gap
    let under = 0.05f64.min(0.5 * h as f64);
    let (w, s) = (vp.row(3), 1.0 / climb);
    let clip = w - s * n.extend(under - d);
    let mut t = vp.transpose();
    t.z_axis = clip;
    Some((vp, t.transpose().as_mat4(), (s * (h as f64 - under)) as f32))
}

/// Values of the main view that choose detail levels (`cull::visibility::Params`)
pub(crate) struct Pick { pub kpx: f32, pub lod_px: f32, pub px_cull: f32, pub shape_lod: bool, pub cull: bool }

impl WaterRefl {
    /// `prepare` found a new picture due this frame
    pub(crate) fn due(&self) -> bool { self.go }
    /// Before the main view picks its instances: choose the water, and when the picture is due pick what the mirrored
    /// camera sees. Sets the plane and matrix the water shader reads this frame
    pub(crate) fn prepare(&mut self, device: &wgpu::Device, uploads: &mut crate::uploads::Uploads, sc: &mut SceneGpu, v: &View, mirror_what: Mirror, pick: &Pick, frame_n: u64) {
        self.go = false;
        let plane = match mirror_what {
            Mirror::Level(z) => Some(Vec4::new(0.0, 0.0, 1.0, z)),
            Mirror::Auto => {
                if self.dirty || self.plane.is_none() || frame_n.wrapping_sub(self.last_vote) >= VOTE_EVERY {
                    self.last_vote = frame_n;
                    vote(&sc.parts, v, self.plane, &mut self.cand)
                } else { self.plane }
            }
        };
        let cam = plane.and_then(|p| mirror(v, p));
        let (Some(plane), Some((vp, clip_vp, pull))) = (plane, cam) else {
            // no water to mirror: the picture is out of date
            self.plane = None;
            self.dirty = true;
            sc.frame_u.water_plane = OFF;
            return;
        };
        // Water points are looked up with the picture's own camera, so an older one only errs by what the camera travelled against the distance
        // of the things mirrored: at least the height over the water. High up, where the mirrored view is wide and costs most, it lasts longer
        let h = off(plane, v.eye);
        let up = v.view_proj.row(1).truncate().normalize_or_zero();
        let moved = v.eye.distance(self.last_eye) > (0.01 * h).max(0.25) || v.fwd.dot(self.last_fwd) < 0.999 || up.dot(self.last_up) < 0.999 || self.plane != Some(plane);
        if self.dirty || moved || frame_n.wrapping_sub(self.last_frame) >= (h as u64 / 10).clamp(2, 8) {
            self.go = true;
            self.dirty = false;
            self.plane = Some(plane);
            (self.last_eye, self.last_fwd, self.last_up, self.last_frame) = (v.eye, v.fwd, up, frame_n);
            self.look_vp = vp.as_mat4().to_cols_array_2d();
            let n = plane.truncate();
            let eye = v.eye - 2.0 * h * n;
            let fwd = v.fwd - 2.0 * n.dot(v.fwd) * n;
            self.clip_vp = clip_vp.to_cols_array_2d();
            self.inv_vp = (vp * DMat4::from_translation(eye.as_dvec3())).inverse().as_mat4().to_cols_array_2d();
            (self.eye, self.fwd, self.kpx) = (eye.extend(1.0).into(), fwd.extend(pull).into(), 0.5 * pick.kpx);
            let mut planes = [[Vec4::ZERO; 6]; crate::render::VIEWS];
            // Only the part of the picture that water reads is drawn, and only what stands in it
            let look = vp.as_mat4();
            let Some([x0, y0, x1, y1]) = reach(&sc.parts, v, plane, &look) else {
                self.go = false;
                sc.frame_u.water_plane = OFF;
                return;
            };
            let (cx, cy) = (2.0 / (x1 - x0), 2.0 / (y1 - y0));
            let crop = Mat4::from_cols(Vec4::new(cx, 0.0, 0.0, 0.0), Vec4::new(0.0, cy, 0.0, 0.0), Vec4::Z, Vec4::new(-0.5 * (x0 + x1) * cx, -0.5 * (y0 + y1) * cy, 0.0, 1.0));
            planes[0] = crate::cull::visibility::frustum(&(crop * clip_vp), false);
            let (w, h) = (self.size.0 as f32, self.size.1 as f32);
            let (l, t) = (((x0 * 0.5 + 0.5) * w) as u32, ((0.5 - y1 * 0.5) * h) as u32);
            let (r, b) = ((((x1 * 0.5 + 0.5) * w).ceil() as u32).min(self.size.0), (((0.5 - y0 * 0.5) * h).ceil() as u32).min(self.size.1));
            self.crop = [l, t, r - l, b - t];
            crate::cull::visibility::select(&mut sc.parts, &mut self.scratch, &crate::cull::visibility::Params { eye, planes, shadow: [false; 3], shadow_texel: [0.0; 3], shadow_lod: [0; 4],
                shape_lod: pick.shape_lod, spots: 0, spot_mask: 0, detail_texel: 0.0, cull: pick.cull, kpx: self.kpx, lod_px: pick.lod_px, px_cull: pick.px_cull });
            self.cmds.clear();
            for (k, d) in sc.draws.iter().enumerate().filter(|(_, d)| d.pipe < P_BLEND && d.show && !d.disp) {
                let part = &sc.parts[d.inst];
                if part.gen == 0 { continue; }
                for (l, vis) in part.vis.iter().enumerate().take(d.lods.len()) {
                    let (start, count, own) = vis[0];
                    if count > 0 && d.lods[l].1 > 0 { self.cmds.push((k as u32, l as u32, start, count, own)); }
                }
            }
            let need = std::mem::size_of_val(self.scratch.as_slice()) as u64;
            if need > self.inst.size() {
                self.inst = Self::inst_buf(device, need.next_power_of_two());
            }
            if need > 0 { uploads.write(device, &self.inst, 0, bytemuck::cast_slice(&self.scratch)); }
        }
        sc.frame_u.water_plane = plane.into();
        sc.frame_u.refl_vp = self.look_vp;
    }
    fn inst_buf(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor { label: Some("water-refl-inst"), size, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
    }
}
/// `FrameU::water_plane` without a planar picture: no point is near it
pub(crate) const OFF: [f32; 4] = [0.0, 0.0, 0.0, 1e9];

/// Draw the mirrored picture, if `prepare` found one due
pub(crate) fn record(enc: &mut wgpu::CommandEncoder, queue: &wgpu::Queue, sc: &SceneGpu, wr: &WaterRefl, r: &super::probes::Res, dummy_scene_bg: &wgpu::BindGroup, ts: Option<wgpu::RenderPassTimestampWrites>) {
    let Some(frame_bg) = wr.frame_bg.as_ref().filter(|_| wr.go) else { return };
    let mut f = sc.frame_u;
    f.view_proj = wr.clip_vp;
    f.inv_vp = wr.inv_vp;
    f.cam = wr.eye;
    f.cam_fwd = wr.fwd;
    f.shadow_px[3] = wr.kpx;
    f.nlight[0] = f.nlight[0].min(24.0);
    f.hist = [0.0; 4]; // the scene copy is not bound here
    f.nlight[3] = 0.0; // clusters belong to the main camera; iterate capped brightest lights
    f.probe = [0.0; 4]; // no probe reads
    queue.write_buffer(&wr.frame_buf, 0, bytemuck::bytes_of(&f));

    let poff = if sc.outdoor { 0 } else { 6 };
    let (cv, rv) = match &wr.ms { Some(m) => (m, Some(&wr.view)), None => (&wr.view, None) };
    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        multiview_mask: None,
        label: Some("water-refl"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            depth_slice: None,
            view: cv,
            resolve_target: rv,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color { r: r.clear[0], g: r.clear[1], b: r.clear[2], a: 1.0 }),
                store: if rv.is_some() { wgpu::StoreOp::Discard } else { wgpu::StoreOp::Store },
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &wr.depth,
            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Discard }),
            stencil_ops: None,
        }),
        timestamp_writes: ts,
        occlusion_query_set: None,
    });
    rp.set_scissor_rect(wr.crop[0], wr.crop[1], wr.crop[2], wr.crop[3]);
    rp.set_bind_group(0, frame_bg, &[]);
    rp.set_bind_group(2, dummy_scene_bg, &[]);
    if sc.outdoor && !sc.draws.is_empty() {
        rp.set_pipeline(r.sky);
        rp.set_bind_group(1, &sc.draws[0].mat.bg, &[]);
        rp.draw(0..3, 0..1);
    }
    for &(k, l, start, count, own) in &wr.cmds {
        let d = &sc.draws[k as usize];
        let (ib, ni) = &d.lods[l as usize];
        rp.set_pipeline(super::scene::pick(r.pipes, r.spec, r.dpipes, r.dspec, d, poff));
        rp.set_bind_group(1, &d.mat.bg, &[]);
        rp.set_vertex_buffer(0, d.vb.slice(..));
        rp.set_vertex_buffer(1, if own { sc.parts[d.inst].buf.slice(..) } else { wr.inst.slice(..) });
        rp.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
        rp.draw_indexed(0..*ni, 0, start..start + count);
    }
}
