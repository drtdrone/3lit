// Cell group streaming: groups (images + parts) are queued and uploaded to the GPU in small jobs (one image or part, large ones in 1 MB bands) within a per-frame time budget;
// when a group is fully uploaded it joins the draw list at once (a cell is never half visible). The caller decides which cells to upload.
use super::*;
use crate::world::{GroupDesc, GroupId, GroupState};
use std::collections::VecDeque;

/// Group being uploaded. Large images are split into row bands (BAND bytes) uploaded as several jobs; mipmaps are built after the last band
pub(super) struct Pending { desc: GroupDesc, dith: [f32; 2], imgs: Vec<ImgView>, img: Option<(wgpu::Texture, u32)>, next_part: usize, geo: Option<Geo>, done: Vec<(PartGpu, Vec<Draw>)> }
/// Buffers of a large part, filled BAND bytes per job before `upload_part` takes them: per piece the vertex buffer and one index buffer per LOD
/// level, and the part's bounds (box in a first pass over the vertices, radius while they are written)
pub(super) struct Geo { pub(super) bufs: Vec<(wgpu::Buffer, Vec<wgpu::Buffer>)>, lo: Vec3, hi: Vec3, pub(super) r: f32,
    /// Position: pass (0 = box, 1 = write), piece, buffer in it (0 = vertices, 1.. = LOD levels), item in it
    at: (u8, usize, usize, usize) }
impl Geo {
    pub(super) fn center(&self) -> Vec3 { (self.lo + self.hi) * 0.5 }
    pub(super) fn half(&self) -> Vec3 { (self.hi - self.lo) * 0.5 }
    /// Empty buffers for a part whose LOD levels are final. None = small enough for one job, or its levels are still to be built
    fn start(device: &wgpu::Device, p: &crate::scene::Part, auto_lod: bool, rays: bool) -> Option<Geo> {
        if part_bytes(p) <= BAND || p.instances.is_empty() || (auto_lod && p.lod_auto && p.lods.is_empty()) { return None; }
        let mk = |n: usize, usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some(&p.name), size: n as u64, usage: usage | crate::rays::input(rays) | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let bufs = p.prims.iter().enumerate().map(|(k, q)| {
            let ib = |i: &[u32]| mk(i.len() * 4, wgpu::BufferUsages::INDEX);
            (mk(std::mem::size_of_val(&q.verts[..]), wgpu::BufferUsages::VERTEX), std::iter::once(ib(&q.idx)).chain(p.lods.iter().map(|(_, l)| ib(&l[k]))).collect())
        }).collect();
        Some(Geo { bufs, lo: Vec3::splat(f32::MAX), hi: Vec3::splat(f32::MIN), r: 0.0, at: (0, 0, 0, 0) })
    }
    /// Bytes the next job handles, 0 when everything is written
    fn left(&self, p: &crate::scene::Part) -> usize {
        let (pass, k, b, i) = self.at;
        let Some(q) = p.prims.get(k) else { return 0 };
        let vs = std::mem::size_of::<crate::scene::Vertex>();
        match (pass, b) { (0, _) | (1, 0) => (q.verts.len() - i) * vs, (_, 1) => (q.idx.len() - i) * 4, _ => (p.lods[b - 2].1[k].len() - i) * 4 }.clamp(1, BAND)
    }
    /// One job: up to BAND bytes of the current piece
    fn step(&mut self, queue: &wgpu::Queue, p: &crate::scene::Part) {
        let (pass, k, b, i) = self.at;
        let Some(q) = p.prims.get(k) else { return };
        let vs = std::mem::size_of::<crate::scene::Vertex>();
        let (len, nbuf) = if pass == 0 || b == 0 {
            let v = &q.verts[i..(i + BAND / vs).min(q.verts.len())];
            if pass == 0 { for x in v { let c = Vec3::from(x.pos); self.lo = self.lo.min(c); self.hi = self.hi.max(c); } }
            else {
                let c = self.center();
                self.r = v.iter().map(|x| Vec3::from(x.pos).distance(c)).fold(self.r, f32::max);
                if !v.is_empty() { queue.write_buffer(&self.bufs[k].0, (i * vs) as u64, bytemuck::cast_slice(v)); }
            }
            (v.len(), q.verts.len())
        } else {
            let ix = if b == 1 { &q.idx } else { &p.lods[b - 2].1[k] };
            let v = &ix[i..(i + BAND / 4).min(ix.len())];
            if !v.is_empty() { queue.write_buffer(&self.bufs[k].1[b - 1], (i * 4) as u64, bytemuck::cast_slice(v)); }
            (v.len(), ix.len())
        };
        self.at.3 += len;
        if self.at.3 < nbuf { return; }
        self.at.3 = 0;
        if pass == 1 && b < self.bufs[k].1.len() { self.at.2 += 1; return; }
        self.at.2 = 0;
        self.at.1 += 1;
        if pass == 0 && self.at.1 == p.prims.len() { self.at = (1, 0, 0, 0); }
    }
}
/// Bytes per upload job of images (split on row boundaries) and of large parts' geometry
const BAND: usize = 1 << 20;
/// Measures time per byte \[ms\] for each job kind (image band, part, group insert, geometry band) to predict the next job's time
#[derive(Default)]
pub(super) struct Cost { rate: [f64; 4], seen: [bool; 4] }
impl Cost {
    /// Predicted time for this job (None for a kind not yet seen: run it only as the first job of a frame)
    fn guess(&self, k: usize, bytes: usize) -> Option<f64> { self.seen[k].then(|| self.rate[k] * bytes.max(1) as f64) }
    /// Apply a measurement: follow slowdowns at once, speedups slowly (errs toward staying within budget)
    fn learn(&mut self, k: usize, bytes: usize, ms: f64) {
        let r = ms / bytes.max(1) as f64;
        self.rate[k] = if !self.seen[k] || r > self.rate[k] { r } else { self.rate[k] * 0.8 + r * 0.2 };
        self.seen[k] = true;
    }
}
fn part_bytes(p: &crate::scene::Part) -> usize {
    p.prims.iter().map(|q| q.verts.len() * std::mem::size_of::<crate::scene::Vertex>() + q.idx.len() * 4).sum::<usize>()
        + p.lods.iter().map(|(_, l)| l.iter().map(|i| i.len() * 4).sum::<usize>()).sum::<usize>() + p.instances.len() * 80 + 4096
}
pub(super) enum Slot { Free, Pending(Box<Pending>), Ready(Vec<PartId>) }

/// last_ms = time \[ms\] spent by the last pump_uploads (0 on frames with nothing to upload)
pub(super) struct Groups { slots: Vec<(u32, Slot)>, order: VecDeque<usize>, urgent: Vec<usize>, gen_n: u32, budget_ms: f32, cost: Cost, last_ms: f32 }
impl Default for Groups { fn default() -> Self { Groups { slots: vec![], order: VecDeque::new(), urgent: vec![], gen_n: 0, budget_ms: 2.0, cost: Cost::default(), last_ms: 0.0 } } }
impl Groups {
    /// Scene changed: all groups are gone (the generation keeps counting, so old handles do not match)
    pub(super) fn reset(&mut self) { self.slots.clear(); self.order.clear(); }
    pub(super) fn busy(&self) -> bool { !self.order.is_empty() }
    fn get(&self, id: GroupId) -> Option<&Slot> { self.slots.get(id.idx as usize).filter(|s| s.0 == id.gen && id.gen != 0).map(|s| &s.1) }
}

impl Renderer {
    /// Queue a cell group for upload (returns at once). None if there is no scene
    pub fn add_group(&mut self, d: GroupDesc) -> Option<GroupId> { self.add_group_at(d, false) }
    /// Same as add_group but queued at the front (after the group already uploading). For small groups that change visible images: overuse starves other groups
    pub fn add_group_urgent(&mut self, d: GroupDesc) -> Option<GroupId> { self.add_group_at(d, true) }
    fn add_group_at(&mut self, d: GroupDesc, urgent: bool) -> Option<GroupId> {
        self.scene.as_ref()?;
        let g = &mut self.groups;
        g.gen_n = g.gen_n.wrapping_add(1).max(1);
        let p = Slot::Pending(Box::new(Pending { dith: [0.0, 1.0], imgs: Vec::with_capacity(d.images.len()), img: None, next_part: 0, geo: None, done: Vec::with_capacity(d.parts.len()), desc: d }));
        let idx = match g.slots.iter().position(|s| matches!(s.1, Slot::Free)) { Some(i) => { g.slots[i] = (g.gen_n, p); i } None => { g.slots.push((g.gen_n, p)); g.slots.len() - 1 } };
        // The front group may already have some pieces uploaded, so insert after it (urgent groups keep insertion order)
        if urgent {
            let mut at = 1.min(g.order.len());
            while at < g.order.len() && g.urgent.contains(&g.order[at]) { at += 1; }
            g.order.insert(at, idx); g.urgent.push(idx);
        } else { g.order.push_back(idx); }
        Some(GroupId { idx: idx as u32, gen: g.gen_n })
    }
    /// Remove a group: discard it if uploading, or remove all its parts if visible (draw sorting runs once)
    pub fn remove_group(&mut self, id: GroupId) {
        if self.groups.get(id).is_none() { return; }
        let i = id.idx as usize;
        let s = std::mem::replace(&mut self.groups.slots[i], (0, Slot::Free)).1;
        self.groups.order.retain(|&k| k != i); self.groups.urgent.retain(|&k| k != i);
        if let (Slot::Ready(ids), Some(sc)) = (s, self.scene.as_mut()) {
            for pid in ids { Self::drop_part(sc, &mut self.joints, pid); }
            Self::reorder(sc);
        }
    }
    pub fn group_state(&self, id: GroupId) -> GroupState {
        match self.groups.get(id) {
            Some(Slot::Pending(p)) => GroupState::Pending { done: (p.imgs.len() + p.next_part) as u32, total: (p.desc.images.len() + p.desc.parts.len()) as u32 },
            Some(Slot::Ready(_)) => GroupState::Ready,
            _ => GroupState::Gone,
        }
    }
    /// Part handles of a visible group (in desc.parts order; parts without instances are skipped). Empty if uploading or absent
    pub fn group_parts(&self, id: GroupId) -> &[PartId] { match self.groups.get(id) { Some(Slot::Ready(v)) => v, _ => &[] } }
    /// Screen-door cross-fade: the group's pixels are drawn only where a fixed per-pixel noise in \[0, 1) falls in \[lo, hi), in the view and shadow passes,
    /// for every material kind including shader extensions. Swap a group for another by giving the new one \[0, t) and the old one \[t, 1) while t runs 0 → 1:
    /// each pixel is covered exactly once. \[0, 1) (the default) draws normally; ranges other than that use a dithered pipeline variant (built the first time a
    /// material kind needs it, a few ms), so steady-state cost is unchanged. A group still uploading keeps the range and gets it when it appears
    pub fn set_group_dither(&mut self, id: GroupId, lo: f32, hi: f32) {
        let r = [lo.clamp(0.0, 1.0), hi.clamp(0.0, 1.0)];
        if self.groups.get(id).is_none() { return; }
        let i = id.idx as usize;
        match std::mem::replace(&mut self.groups.slots[i].1, Slot::Free) {
            Slot::Pending(mut p) => { p.dith = r; self.groups.slots[i].1 = Slot::Pending(p); }
            Slot::Ready(ids) => { self.set_parts_dither(&ids, r); self.groups.slots[i].1 = Slot::Ready(ids); }
            Slot::Free => {}
        }
    }
    /// Time \[ms\] per frame for group uploads (default 2). At least one job always runs
    pub fn set_upload_budget(&mut self, ms: f32) { self.groups.budget_ms = ms.max(0.0); }
    /// CPU time \[ms\] spent on group uploads this frame (including submit)
    pub fn upload_ms(&self) -> f32 { self.groups.last_ms }
    /// Upload queued groups within the time budget. frame() calls this first, so there is no need to call it separately. Returns: number of groups completed this call.
    /// Each job's time is predicted from the per-kind time per byte; if it would exceed the budget it moves to the next frame (a kind not yet seen runs only as the first job of a frame).
    /// Mipmap commands are collected in one encoder and submitted once at the end (one submit is expensive on DX12)
    pub fn pump_uploads(&mut self) -> usize {
        self.groups.last_ms = 0.0;
        if !self.groups.busy() || self.scene.is_none() { return 0; }
        let t0 = web_time::Instant::now();
        let budget = self.groups.budget_ms as f64;
        let outdoor = self.scene.as_ref().is_some_and(|s| s.outdoor);
        let mut ready = 0;
        let mut first = true;
        let mut enc: Option<wgpu::CommandEncoder> = None;
        'groups: while let Some(&gi) = self.groups.order.front() {
            let Slot::Pending(mut p) = std::mem::replace(&mut self.groups.slots[gi].1, Slot::Free) else { self.groups.order.pop_front(); self.groups.urgent.retain(|&k| k != gi); continue };
            let white = ImgView { srgb: self.white.clone(), lin: self.white_lin.clone() };
            loop {
                // Next job: (kind, bytes)
                let (kind, bytes) = if p.imgs.len() < p.desc.images.len() {
                    let im = &p.desc.images[p.imgs.len()];
                    let done = p.img.as_ref().map_or(0, |x| x.1);
                    (0, ((im.h - done) as usize * im.w as usize * 4).min(BAND))
                } else if let Some(part) = p.desc.parts.get(p.next_part) {
                    if p.geo.is_none() { p.geo = Geo::start(&self.device, part, self.tune.lod, self.rays.is_some()); }
                    match p.geo.as_ref().map(|g| g.left(part)) {
                        Some(n) if n > 0 => (3, n),
                        Some(_) => (1, part.instances.len() * 80 + 4096), // geometry is already in place
                        None => (1, part_bytes(part)),
                    }
                }
                else { (2, p.done.iter().map(|d| d.1.len()).sum::<usize>() + self.scene.as_ref().map_or(0, |s| s.draws.len())) };
                let el = t0.elapsed().as_secs_f64() * 1e3;
                if !first && self.groups.cost.guess(kind, bytes).is_none_or(|g| el + g > budget) {
                    self.groups.slots[gi].1 = Slot::Pending(p);
                    break 'groups;
                }
                first = false;
                let ti = web_time::Instant::now();
                match kind {
                    0 => {
                        let im = &p.desc.images[p.imgs.len()];
                        if im.rgba.is_empty() { p.imgs.push(white.clone()); }
                        else {
                            let (t, y0) = p.img.take().unwrap_or_else(|| (self.mip_tex(im.w, im.h), 0));
                            let y1 = (y0 + (BAND / (im.w as usize * 4)).max(1) as u32).min(im.h);
                            self.write_rows(&t, im.w, &im.rgba, y0, y1);
                            if y1 < im.h { p.img = Some((t, y1)); }
                            else {
                                let levels = t.mip_level_count();
                                if levels > 1 { self.mipgen.record(&self.device, enc.get_or_insert_with(|| self.device.create_command_encoder(&Default::default())), &t, levels); }
                                p.imgs.push(ImgView::from_tex(&t));
                            }
                        }
                    }
                    1 => {
                        if let Some(x) = self.upload_part_with(&p.desc.parts[p.next_part], &p.imgs, outdoor, p.geo.take()) { p.done.push(x); }
                        p.next_part += 1;
                    }
                    3 => { if let Some(g) = &mut p.geo { g.step(&self.queue, &p.desc.parts[p.next_part]); } }
                    _ => {
                        let ids = self.insert_parts(std::mem::take(&mut p.done));
                        if p.dith != [0.0, 1.0] { self.set_parts_dither(&ids, p.dith); }
                        self.groups.slots[gi].1 = Slot::Ready(ids);
                        self.groups.order.pop_front(); self.groups.urgent.retain(|&k| k != gi);
                        ready += 1;
                    }
                }
                let ms = ti.elapsed().as_secs_f64() * 1e3;
                if ms > 2.0 && self.diag.upload_log { eprintln!("slow upload: kind {kind} {} KB {ms:.2} ms {}", bytes / 1024, if kind == 1 { p.desc.parts[p.next_part - 1].name.as_str() } else { p.desc.name.as_str() }); }
                self.groups.cost.learn(kind, bytes, ms);
                if kind == 2 {
                    // Dropping a completed group's source data (image rgba, part vertices, tens of MB) here costs 1.5 ms for the drop alone (measured on Windows): drop it on another thread
                    #[cfg(not(target_arch = "wasm32"))]
                    std::thread::spawn(move || drop(p));
                    #[cfg(target_arch = "wasm32")]
                    drop(p);
                    break;
                }
            }
        }
        if let Some(e) = enc { self.queue.submit([e.finish()]); }
        self.groups.last_ms = (t0.elapsed().as_secs_f64() * 1e3) as f32;
        ready
    }
}
