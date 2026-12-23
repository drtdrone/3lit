//! Visibility selection: pick a LOD mesh by screen-space error, cull instances outside the frustum or shadow box and small-pixel instances,
//! then pack visible instances per LOD level into scratch, front-to-back in the main view (blended parts back-to-front). Instances are grouped into
//! grid clusters so whole cells are skipped or accepted per view. Called every frame without allocation (capacity reserved up front; a cluster rebuild
//! after instances move past their cell may grow the cluster list once).
use crate::render::PartGpu;
use glam::{Mat4, Vec3};

pub(crate) struct Params {
    pub eye: Vec3,
    /// Main view frustum planes, shadow box planes (frustum)
    pub planes: [[glam::Vec4; 6]; crate::render::VIEWS],
    /// Shadow passes present (cascade 0, cascade 1, cascade 2)
    pub shadow: [bool; 3],
    /// World-space texel size [m] per sun shadow cascade (0 = skip texel culling)
    pub shadow_texel: [f32; 3],
    /// LOD levels coarser than the view for shadow casters: sun cascades 0, 1, 2, spot shadows (`Quality::shadow_lod`)
    pub shadow_lod: [u8; 4],
    /// Main view may use shape-only LOD levels (`Quality::shape_lod`)
    pub shape_lod: bool,
    /// Spot shadow views in use (views 4..4 + spots)
    pub spots: usize,
    /// Bitmask of spot shadow tiles updated this frame (allows time-slicing)
    pub spot_mask: u32,
    /// World-space texel size \[m\] of the detail shadow map (last view), 0 = not drawn
    pub detail_texel: f32,
    /// Culling on (when off, single-LOD parts use the original buffer as is)
    pub cull: bool,
    /// Screen height in pixels / (2 tan(fov/2)): world length / distance -> pixels
    pub kpx: f32,
    /// Pick the coarsest LOD level with screen error \[pixels\] below this
    pub lod_px: f32,
    /// Cull instances whose on-screen diameter is smaller than this many pixels (0 = off)
    pub px_cull: f32,
}

/// Grid cell size \[m\] for instance clusters (x, y; z is up)
pub(crate) const CELL: f32 = 512.0;
/// Cluster LOD marker: members pick their own level
const MIXED: u8 = u8::MAX;
/// Instance index bits in selection keys; the LOD level goes above them
const IDX_BITS: u32 = 28;
const IDX_MASK: u32 = (1 << IDX_BITS) - 1;

/// One grid cluster of a part's instances: members `idx[a..b]`, bounding sphere of the visible members (radius < 0 = none visible),
/// scale range of the visible members, and this frame's LOD level (`MIXED` = per member)
#[derive(Clone, Copy, Debug)]
pub(crate) struct Clu { pub s: [f32; 4], pub smin: f32, pub smax: f32, pub a: u32, pub b: u32, pub lv: u8 }

/// Instances of one part bucketed into grid cells. Instance data is not reordered (offsets in `update_instances` stay valid);
/// clusters hold index lists. Bounds are refreshed when instances change, and membership is rebuilt when a cluster spreads past a cell
#[derive(Default)]
pub(crate) struct Clusters {
    pub c: Vec<Clu>,
    pub idx: Vec<u32>,
    /// Main-view walk order (nearest first), preallocated
    order: Vec<(f32, u32)>,
    tmp: Vec<u64>,
    /// Instances changed since the last refresh
    pub dirty: bool,
}

impl Clusters {
    pub(crate) fn new(sph: &[[f32; 4]], scl: &[f32]) -> Self { let mut c = Self::default(); c.build(sph, scl); c }
    pub(crate) fn clear(&mut self) { self.c.clear(); self.idx.clear(); self.order.clear(); self.tmp.clear(); self.dirty = false; }
    /// Reserve for `n` instances (between frames, so later rebuilds do not allocate for the index arrays)
    pub(crate) fn reserve(&mut self, n: usize) {
        if self.idx.capacity() < n { self.idx.reserve(n - self.idx.len()); }
        if self.tmp.capacity() < n { self.tmp.reserve(n - self.tmp.len()); }
        self.dirty = true;
    }
    /// Rebuild membership: bucket instances by grid cell of their sphere center
    pub(crate) fn build(&mut self, sph: &[[f32; 4]], scl: &[f32]) {
        debug_assert!(sph.len() <= IDX_MASK as usize);
        self.tmp.clear();
        for (i, s) in sph.iter().enumerate() {
            let cell = |v: f32| ((v / CELL).floor().clamp(-32768.0, 32767.0) as i32 as u16) as u64;
            self.tmp.push((cell(s[0]) << 48) | (cell(s[1]) << 32) | i as u64);
        }
        self.tmp.sort_unstable();
        self.idx.clear(); self.c.clear();
        let mut prev = u64::MAX;
        for &t in &self.tmp {
            let key = t >> 32;
            if key != prev {
                if let Some(c) = self.c.last_mut() { c.b = self.idx.len() as u32; }
                self.c.push(Clu { s: [0.0; 4], smin: 0.0, smax: 0.0, a: self.idx.len() as u32, b: 0, lv: 0 });
                prev = key;
            }
            self.idx.push(t as u32);
        }
        if let Some(c) = self.c.last_mut() { c.b = self.idx.len() as u32; }
        if self.order.capacity() < self.c.len() { self.order.reserve(self.c.len() - self.order.len()); }
        self.bounds(sph, scl);
        self.dirty = false;
    }
    /// Recompute bounds from current spheres; returns the largest member spread from a cluster center (excluding member radii)
    fn bounds(&mut self, sph: &[[f32; 4]], scl: &[f32]) -> f32 {
        let mut spread = 0.0f32;
        for c in &mut self.c {
            let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
            let (mut smin, mut smax) = (f32::MAX, 0.0f32);
            for &i in &self.idx[c.a as usize..c.b as usize] {
                let s = &sph[i as usize];
                if !(s[3] >= 0.0) { continue; }
                let (p, r) = (Vec3::new(s[0], s[1], s[2]), s[3]);
                lo = lo.min(p - r); hi = hi.max(p + r);
                smin = smin.min(scl[i as usize]); smax = smax.max(scl[i as usize]);
            }
            if smax == 0.0 { c.s = [0.0, 0.0, 0.0, f32::NEG_INFINITY]; c.smin = 1.0; c.smax = 1.0; continue; }
            let m = (lo + hi) * 0.5;
            let (mut r, mut sp) = (0.0f32, 0.0f32);
            for &i in &self.idx[c.a as usize..c.b as usize] {
                let s = &sph[i as usize];
                if !(s[3] >= 0.0) { continue; }
                let d = Vec3::new(s[0], s[1], s[2]).distance(m);
                r = r.max(d + s[3]); sp = sp.max(d);
            }
            c.s = [m.x, m.y, m.z, r]; c.smin = smin; c.smax = smax;
            spread = spread.max(sp);
        }
        spread
    }
    /// After instance changes: refresh bounds, and rebuild membership if a cluster now spreads past a cell or the count changed
    fn refresh(&mut self, sph: &[[f32; 4]], scl: &[f32]) {
        if self.idx.len() != sph.len() || self.bounds(sph, scl) > CELL { self.build(sph, scl); }
        self.dirty = false;
    }
}

/// Coarsest LOD level whose error fits `allow` (monotone in `allow`)
fn pick(err: &[f32], shape: u32, shape_lod: bool, allow: f32) -> usize {
    let mut l = err.len() - 1;
    while l > 0 && err[l] > allow { l -= 1; }
    if !shape_lod { while l > 0 && (shape >> l) & 1 == 1 { l -= 1; } }
    l
}

/// Fill lv, vis and far per part and collect visible instance matrices into scratch. Returns = (instances drawn on screen, triangle count).
/// Per view, clusters outside the view are skipped and clusters fully inside skip per-instance plane tests; a cluster whose distance and scale range
/// map to one LOD level skips per-instance LOD picks. The main view walks opaque parts cluster by cluster nearest first; blended parts sort per instance
pub(crate) fn select(parts: &mut [PartGpu], scratch: &mut Vec<[f32; 20]>, q: &Params) -> (u32, u64) {
    scratch.clear();
    let mut drawn = (0u32, 0u64);
    for p in parts.iter_mut() {
        let crate::render::PartGpu { data, sph, scl, lod_err, lod_shape, lv, keys, blend, moving, far, show, vis, cl, cast, rayed, ray_all, lod_tris, .. } = p;
        let nlev = lod_err.len();
        *far = 0.0;
        if cl.dirty { cl.refresh(sph, scl); }
        for c in cl.c.iter_mut() {
            if nlev == 1 { c.lv = 0; continue; }
            let lp = |allow: f32| pick(lod_err, *lod_shape, q.shape_lod, allow);
            if !(c.s[3] >= 0.0) { c.lv = lp(f32::INFINITY) as u8; continue; }
            let dc = Vec3::new(c.s[0], c.s[1], c.s[2]).distance(q.eye);
            let pad = 1e-4 * (dc + c.s[3]) + 1e-3;
            let dmin = (dc - c.s[3] - pad).max(0.01);
            let dmax = (dc + c.s[3] + pad).max(0.01);
            let (lo, hi) = (lp(q.lod_px * dmin / (q.kpx * c.smax) * (1.0 - 1e-5)), lp(q.lod_px * dmax / (q.kpx * c.smin) * (1.0 + 1e-5)));
            if lo == hi { c.lv = lo as u8; continue; }
            c.lv = MIXED;
            for &i in &cl.idx[c.a as usize..c.b as usize] {
                let (i, s) = (i as usize, &sph[i as usize]);
                let d = (Vec3::new(s[0], s[1], s[2]).distance(q.eye) - s[3]).max(0.01);
                lv[i] = lp(q.lod_px * d / (q.kpx * scl[i])) as u8;
            }
        }
        let n = data.len() as u32;
        for k in 0..crate::render::VIEWS {
            let detail = k == 4 + crate::render::DETAIL_TILE;
            // If there is no such LOD level, leave the entry empty (not drawn)
            if (k == 2 && !q.shadow[1]) || (k == 3 && !q.shadow[2]) || (detail && q.detail_texel <= 0.0) || (k >= 4 && !detail && (k - 4 >= q.spots || (q.spot_mask & (1u32 << (k - 4))) == 0)) || (k >= 1 && !*cast) || (*rayed && *ray_all && (detail || (1..=3).contains(&k))) { for l in 0..nlev { vis[l][k] = (0, 0, false); } continue; }
            if (!q.cull && nlev == 1 && !*moving) || (k == 1 && !q.shadow[0]) { vis[0][k] = (0, n, true); for l in 1..nlev { vis[l][k] = (0, 0, false); } continue; }
            let sh_texel = if (1..=3).contains(&k) { q.shadow_texel[k - 1] } else if detail { q.detail_texel } else { 0.0 };
            let up = if k == 0 || detail { 0 } else { q.shadow_lod[(k - 1).min(3)] as usize };
            let pl = &q.planes[k];
            // Main view, opaque, several clusters: walk clusters nearest first (front-to-back without a per-instance sort)
            let by_cluster = k == 0 && !*blend && cl.c.len() > 1;
            cl.order.clear();
            for (ci, c) in cl.c.iter().enumerate() {
                let mut tag = ci as u32;
                if q.cull {
                    if !inside(pl, &c.s) { continue; }
                    if contains(pl, &c.s) { tag |= 1 << 31; }
                }
                let dn = if by_cluster { (Vec3::new(c.s[0], c.s[1], c.s[2]).distance(q.eye) - c.s[3].max(0.0)).max(0.0) } else { 0.0 };
                cl.order.push((dn, tag));
            }
            if by_cluster { cl.order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0)); }
            keys.clear();
            for &(_, tag) in &cl.order {
                let (c, all_in) = (&cl.c[(tag & !(1 << 31)) as usize], tag >> 31 == 1);
                for &i in &cl.idx[c.a as usize..c.b as usize] {
                    let s = &sph[i as usize];
                    if q.cull && !(s[3] >= 0.0) { continue; }
                    let l0 = if c.lv == MIXED { lv[i as usize] as usize } else { c.lv as usize };
                    let lv_use = (l0 + up).min(nlev - 1);
                    if q.cull && !all_in && !inside(pl, s) { continue; }
                    // Skip sub-texel shadow casters in far sun cascades (diameter < 1.5 shadow texels)
                    if sh_texel > 0.0 && 2.0 * s[3] < 1.5 * sh_texel { continue; }
                    let d2 = Vec3::new(s[0], s[1], s[2]).distance_squared(q.eye);
                    if k == 0 && q.px_cull > 0.0 && 2.0 * s[3] * q.kpx < q.px_cull * (d2.sqrt() - s[3]) { continue; }
                    keys.push((d2, i | (lv_use as u32) << IDX_BITS));
                }
            }
            let cnt = keys.len() as u32;
            if k == 0 { for &(d2, _) in keys.iter() { *far = far.max(d2); } }
            if nlev == 1 && cnt == n && !*blend && !*moving { vis[0][k] = (0, n, true); continue; }
            if k == 0 && !by_cluster { if *blend { keys.sort_unstable_by(|a, b| b.0.total_cmp(&a.0)); } else { keys.sort_unstable_by(|a, b| a.0.total_cmp(&b.0)); } }
            if nlev == 1 {
                let start = scratch.len() as u32;
                for &(_, i) in keys.iter() { scratch.push(data[(i & IDX_MASK) as usize]); }
                vis[0][k] = (start, cnt, false);
                continue;
            }
            for l in 0..nlev {
                let start = scratch.len() as u32;
                for &(_, i) in keys.iter() { if (i >> IDX_BITS) as usize == l { scratch.push(data[(i & IDX_MASK) as usize]); } }
                vis[l][k] = (start, scratch.len() as u32 - start, false);
            }
        }
        if *show { for l in 0..nlev { drawn.0 += vis[l][0].1; drawn.1 += lod_tris[l] * vis[l][0].1 as u64; } }
    }
    drawn
}

/// Clip planes from a projection matrix (normalized ax+by+cz+d ≥ 0 is inside). Frustum (reverse-Z, infinite far): four side planes + near plane (z ≤ w).
/// ortho = shadow box: four side planes + near and far (0 ≤ z ≤ w)
pub(crate) fn frustum(m: &Mat4, ortho: bool) -> [glam::Vec4; 6] {
    let r = |i: usize| m.row(i);
    let n = |p: glam::Vec4| p / p.truncate().length().max(1e-12);
    let far = if ortho { n(r(2)) } else { glam::Vec4::new(0.0, 0.0, 0.0, 1.0) }; // infinite far: an always-true plane
    [n(r(3) + r(0)), n(r(3) - r(0)), n(r(3) + r(1)), n(r(3) - r(1)), n(r(3) - r(2)), far]
}

pub(crate) fn inside(pl: &[glam::Vec4; 6], s: &[f32; 4]) -> bool {
    let c = glam::Vec4::new(s[0], s[1], s[2], 1.0);
    pl.iter().all(|p| p.dot(c) >= -s[3])
}

/// Sphere entirely inside all planes (the always-true plane of an infinite far has a zero normal)
fn contains(pl: &[glam::Vec4; 6], s: &[f32; 4]) -> bool {
    let c = glam::Vec4::new(s[0], s[1], s[2], 1.0);
    pl.iter().all(|p| (p.x == 0.0 && p.y == 0.0 && p.z == 0.0) || p.dot(c) >= s[3])
}

#[cfg(test)]
mod tests {
    //! The clustered selection must pick the same instances at the same LOD levels as the plain per-instance walk (kept here as the reference).
    use super::*;
    use crate::render::{PartGpu, VIEWS};

    fn select_ref(parts: &mut [PartGpu], scratch: &mut Vec<[f32; 20]>, q: &Params) -> (u32, u64) {
        scratch.clear();
        let mut drawn = (0u32, 0u64);
        for p in parts.iter_mut() {
            let nlev = p.lod_err.len();
            p.far = 0.0;
            if nlev > 1 {
                for (i, s) in p.sph.iter().enumerate() {
                    let d = (Vec3::new(s[0], s[1], s[2]).distance(q.eye) - s[3]).max(0.01);
                    let allow = q.lod_px * d / (q.kpx * p.scl[i]);
                    let mut l = nlev - 1;
                    while l > 0 && p.lod_err[l] > allow { l -= 1; }
                    if !q.shape_lod { while l > 0 && (p.lod_shape >> l) & 1 == 1 { l -= 1; } }
                    p.lv[i] = l as u8;
                }
            }
            for k in 0..crate::render::VIEWS {
                let n = p.data.len() as u32;
                // If there is no such LOD level, leave the entry empty (not drawn)
                if (k == 2 && !q.shadow[1]) || (k == 3 && !q.shadow[2]) || (k >= 4 && k - 4 >= q.spots) { for l in 0..nlev { p.vis[l][k] = (0, 0, false); } continue; }
                if (!q.cull && nlev == 1 && !p.moving) || (k == 1 && !q.shadow[0]) { p.vis[0][k] = (0, n, true); for l in 1..nlev { p.vis[l][k] = (0, 0, false); } continue; }
                let sh_texel = if (1..=3).contains(&k) { q.shadow_texel[k - 1] } else { 0.0 };
                for l in 0..nlev {
                    // Sort this LOD level's visible instances front-to-back (occluded surfaces drawn later, less overdraw)
                    p.keys.clear();
                    for (i, s) in p.sph.iter().enumerate() {
                        let lv_use = if k == 0 { p.lv[i] as usize } else { (p.lv[i] as usize).saturating_add(q.shadow_lod[(k - 1).min(3)] as usize).min(nlev - 1) };
                        if lv_use != l || (q.cull && !inside(&q.planes[k], s)) { continue; }
                        // Skip sub-texel shadow casters in far sun cascades (diameter < 1.5 shadow texels)
                        if sh_texel > 0.0 && 2.0 * s[3] < 1.5 * sh_texel { continue; }
                        let d2 = Vec3::new(s[0], s[1], s[2]).distance_squared(q.eye);
                        if k == 0 && q.px_cull > 0.0 && 2.0 * s[3] * q.kpx < q.px_cull * (d2.sqrt() - s[3]) { continue; }
                        p.keys.push((d2, i as u32));
                    }
                    let cnt = p.keys.len() as u32;
                    if k == 0 { for &(d2, _) in &p.keys { p.far = p.far.max(d2); } }
                    if nlev == 1 && cnt == n && !p.blend && !p.moving { p.vis[l][k] = (0, n, true); continue; }
                    if k == 0 { if p.blend { p.keys.sort_unstable_by(|a, b| b.0.total_cmp(&a.0)); } else { p.keys.sort_unstable_by(|a, b| a.0.total_cmp(&b.0)); } }
                    let start = scratch.len() as u32;
                    for &(_, i) in &p.keys { scratch.push(p.data[i as usize]); }
                    p.vis[l][k] = (start, cnt, false);
                }
            }
            if p.show { for l in 0..nlev { drawn.0 += p.vis[l][0].1; drawn.1 += p.lod_tris[l] * p.vis[l][0].1 as u64; } }
        }
        drawn
    }

    fn device() -> wgpu::Device {
        let inst = wgpu::Instance::default();
        let ad = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions::default())).expect("adapter");
        pollster::block_on(ad.request_device(&wgpu::DeviceDescriptor::default())).expect("device").0
    }

    /// Deterministic forest: `n` instances over a square of side `size` m with varied scale, plus a few hidden (zero-scale) slots
    fn forest(dev: &wgpu::Device, n: usize, size: f32, nlev: usize, blend: bool) -> PartGpu {
        let mut seed = 12345u32;
        let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; seed as f32 / u32::MAX as f32 };
        let (mut data, mut sph, mut scl) = (vec![], vec![], vec![]);
        for i in 0..n {
            let (x, y, s) = ((rnd() - 0.5) * size, (rnd() - 0.5) * size, 0.6 + rnd() * 1.2);
            let mut a = [0f32; 20]; a[0] = i as f32; a[12] = x; a[13] = y;
            data.push(a);
            if i % 97 == 0 { sph.push([0.0, 0.0, 0.0, f32::NEG_INFINITY]); scl.push(1e-6); } else { sph.push([x, y, 6.0 * s, 7.0 * s]); scl.push(s); }
        }
        let lod_err: Vec<f32> = [0.0, 0.05, 0.25, 1.0, 4.0][..nlev].to_vec();
        let buf = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: 80, usage: wgpu::BufferUsages::VERTEX, mapped_at_creation: false });
        let cl = Clusters::new(&sph, &scl);
        PartGpu { ray: false, ray_all: false, blas: None, rayed: false, water: Vec::new(), gen: 1, name: String::new(), lsph: [0.0, 0.0, 6.0, 7.0], half: glam::Vec3::splat(4.0), buf, data, sph, scl, base: vec![], lod_tris: vec![100; nlev], lod_err, lod_shape: 0b100,
            lv: vec![0; n], keys: Vec::with_capacity(n), blend, moving: false, sea: false, far: 0.0, dith: [0.0, 1.0], show: true, vis: vec![[(0, 0, false); VIEWS]; nlev], skin: None, cl, cast: true }
    }

    fn params(eye: Vec3, look: Vec3, shape_lod: bool) -> Params {
        let view = Mat4::look_at_rh(eye, look, Vec3::Z);
        let proj = Mat4::perspective_infinite_reverse_rh(1.2, 16.0 / 9.0, 0.1);
        let mut planes = [[glam::Vec4::ZERO; 6]; VIEWS];
        planes[0] = frustum(&(proj * view), false);
        let sun = Mat4::look_at_rh(eye + Vec3::new(300.0, 200.0, 800.0), eye, Vec3::Z);
        for (c, h) in [(1, 60.0f32), (2, 250.0), (3, 1200.0)] { planes[c] = frustum(&(Mat4::orthographic_rh(-h, h, -h, h, 0.0, 3000.0) * sun), true); }
        planes[4] = frustum(&(Mat4::perspective_rh(1.0, 1.0, 0.5, 200.0) * Mat4::look_at_rh(eye + Vec3::new(0.0, 0.0, 30.0), eye + Vec3::new(50.0, 0.0, 0.0), Vec3::Z)), true);
        Params { eye, planes, shadow: [true; 3], shadow_texel: [0.05, 0.3, 1.2], shadow_lod: [0, 1, 1, 1], shape_lod, spots: 1, spot_mask: u32::MAX, detail_texel: 0.0, cull: true, kpx: 720.0 / (2.0 * 0.6f32.tan()), lod_px: 1.0, px_cull: 1.0 }
    }

    /// Per view and level: sorted instance ids
    fn sets(p: &PartGpu, scratch: &[[f32; 20]]) -> Vec<Vec<u32>> {
        let mut out = vec![];
        for l in 0..p.lod_err.len() { for k in 0..VIEWS {
            let (o, n, full) = p.vis[l][k];
            let mut v: Vec<u32> = if full { (0..n).collect() } else { scratch[o as usize..(o + n) as usize].iter().map(|a| a[0] as u32).collect() };
            v.sort_unstable(); out.push(v);
        } }
        out
    }

    #[test]
    fn clustered_select_matches_per_instance_walk() {
        let dev = device();
        for &(n, size, nlev, blend) in &[(60_000usize, 6000.0f32, 4usize, false), (20_000, 3000.0, 1, false), (8_000, 2000.0, 3, true), (500, 100.0, 5, false)] {
            for &(eye, look, shape) in &[(Vec3::new(0.0, 0.0, 20.0), Vec3::new(400.0, 100.0, 10.0), true), (Vec3::new(-2500.0, 900.0, 300.0), Vec3::new(0.0, 0.0, 0.0), false), (Vec3::new(10.0, 10.0, 2.0), Vec3::new(10.0, -500.0, 0.0), true)] {
                let q = params(eye, look, shape);
                let mut a = vec![forest(&dev, n, size, nlev, blend)];
                let mut b = vec![forest(&dev, n, size, nlev, blend)];
                let (mut sa, mut sb) = (Vec::with_capacity(n * VIEWS), Vec::with_capacity(n * VIEWS));
                let ra = select_ref(&mut a, &mut sa, &q);
                let rb = select(&mut b, &mut sb, &q);
                assert_eq!(ra, rb, "drawn counts n={n} eye={eye}");
                assert_eq!(sets(&a[0], &sa), sets(&b[0], &sb), "visible sets n={n} eye={eye}");
                assert_eq!(a[0].far, b[0].far);
                // Moved instances: bounds refresh and membership rebuild keep the result equal
                for p in [&mut a[0], &mut b[0]] {
                    for i in (0..n).step_by(7) { let s = &mut p.sph[i]; s[0] += 900.0; s[1] -= 1300.0; if s[3] < 0.0 && i % 2 == 0 { *s = [100.0, 50.0, 6.0, 7.0]; p.scl[i] = 1.0; } }
                    p.cl.dirty = true; p.moving = true;
                }
                sa.clear(); sb.clear();
                assert_eq!(select_ref(&mut a, &mut sa, &q), select(&mut b, &mut sb, &q));
                assert_eq!(sets(&a[0], &sa), sets(&b[0], &sb), "after move n={n} eye={eye}");
            }
        }
    }

    /// Timing on a forest the size of the capital cell map's trees (run with --ignored --nocapture)
    #[test]
    #[ignore]
    fn bench_forest_select() {
        let dev = device();
        let n = 198_402;
        let q = params(Vec3::new(0.0, 0.0, 40.0), Vec3::new(600.0, 200.0, 0.0), true);
        for (name, clustered) in [("per-instance", false), ("clustered", true)] {
            let mut ps = vec![forest(&dev, n, 12000.0, 4, false), forest(&dev, n, 12000.0, 1, false)];
            ps[1].cast = false;
            let mut sc = Vec::with_capacity(2 * n * VIEWS);
            let mut t = vec![];
            for _ in 0..40 {
                let t0 = std::time::Instant::now();
                if clustered { select(&mut ps, &mut sc, &q); } else { select_ref(&mut ps, &mut sc, &q); }
                t.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            t.sort_by(|a, b| a.total_cmp(b));
            println!("{name}: p50 {:.2} ms, min {:.2} ms, {} instances packed", t[t.len() / 2], t[0], sc.len());
        }
    }
}
