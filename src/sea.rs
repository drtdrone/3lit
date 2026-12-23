//! Open sea with large waves (`Renderer::set_sea`): a sum of travelling waves lifts a surface that follows the camera, out to the
//! horizon. The caller gives the waves every frame, so the drawn surface is the very one its physics floats things on
//! ([`Sea::height`] is the same formula on the CPU).
use crate::render::{FrameU, SceneGpu};
use crate::scene::{Image, Material, Part, Vertex};
use glam::Mat4;

/// Most waves and holes of a [`Sea`]; the rest of a longer list is not drawn
pub const MAX_WAVES: usize = 32;
pub const MAX_HOLES: usize = 8;

/// One travelling wave: `amp * cos(k[0] * x + k[1] * y + phase)` metres on top of the mean level
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SeaWave {
    /// Wave vector \[rad/m\]: direction of travel times 2 pi / wavelength
    pub k: [f32; 2],
    /// Amplitude \[m\] (half the height from trough to crest)
    pub amp: f32,
    /// Phase \[rad\] at the world origin at this moment
    pub phase: f32,
}
impl SeaWave {
    /// The wave `amp * cos(k * (dir . p) - omega * t + phase)` at time `t`, for a world whose origin now lies at `origin` in the
    /// coordinates the wave was made in (`[0, 0]` for a fixed origin). Worked out in f64 and wrapped, so long runs and far origins keep
    /// their precision
    pub fn at(dir: [f64; 2], k: f64, omega: f64, amp: f64, phase: f64, t: f64, origin: [f64; 2]) -> Self {
        let ph = k * (dir[0] * origin[0] + dir[1] * origin[1]) - omega * t + phase;
        Self { k: [(k * dir[0]) as f32, (k * dir[1]) as f32], amp: amp as f32, phase: wrap(ph) }
    }
}
fn wrap(a: f64) -> f32 { a.rem_euclid(std::f64::consts::TAU) as f32 }

/// Rectangle without water (the inside of a hull or a dock floating in the sea), with foam around it
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SeaHole {
    pub center: [f32; 2],
    /// Half length and half width \[m\]
    pub half: [f32; 2],
    /// Heading of the length axis \[rad\], counterclockwise from +x
    pub yaw: f32,
    /// Foam around the edge: strength 0..1 and width \[m\]
    pub foam: f32, pub foam_width: f32,
}

/// Open sea. Mean level at (x, y) = `level + slope . (x, y) - (curv[0] x² + curv[1] x y + curv[2] y²)`, plus the sum of `waves`.
/// Colours, `radius` and `turbidity` are meant to stay; changing `radius` builds the mesh again
#[derive(Clone, Debug, PartialEq)]
pub struct Sea {
    /// Mean level at the world origin \[m\]
    pub level: f32,
    pub slope: [f32; 2],
    /// Curvature of the mean level \[1/m\] (a round earth has 1 / (2 R) on x² and y²); see also [`Sea::set_mean`]
    pub curv: [f32; 3],
    /// Up to [`MAX_WAVES`]
    pub waves: Vec<SeaWave>,
    /// Share of the surface under whitecaps (0..1; 0.01 in a fresh breeze), on the crests
    pub whitecaps: f32,
    /// Up to [`MAX_HOLES`]
    pub holes: Vec<SeaHole>,
    /// Linear colour of deep water and of shallow water, and how muddy it is (0 clear .. 1)
    pub deep: [f32; 3], pub shallow: [f32; 3], pub turbidity: f32,
    /// How far the surface reaches around the camera \[m\]
    pub radius: f32,
}
impl Default for Sea {
    fn default() -> Self {
        Self { level: 0.0, slope: [0.0; 2], curv: [0.0; 3], waves: vec![], whitecaps: 0.0, holes: vec![], deep: [0.012, 0.05, 0.07], shallow: [0.10, 0.36, 0.36], turbidity: 0.3, radius: 40_000.0 }
    }
}
impl Sea {
    /// Mean level `level - (curv[0] x² + curv[1] x y + curv[2] y²)` given in other coordinates, in which this world's origin lies at `origin`
    pub fn set_mean(&mut self, level: f64, curv: [f64; 3], origin: [f64; 2]) {
        let [x, y] = origin;
        self.level = (level - (curv[0] * x * x + curv[1] * x * y + curv[2] * y * y)) as f32;
        self.slope = [-(2.0 * curv[0] * x + curv[1] * y) as f32, -(curv[1] * x + 2.0 * curv[2] * y) as f32];
        self.curv = curv.map(|c| c as f32);
    }
    /// Height of the surface at (x, y) \[m\]
    pub fn height(&self, x: f32, y: f32) -> f32 {
        let (x, y) = (x as f64, y as f64);
        (self.mean(x, y) + self.waves.iter().take(MAX_WAVES).map(|w| w.amp as f64 * (w.k[0] as f64 * x + w.k[1] as f64 * y + w.phase as f64).cos()).sum::<f64>()) as f32
    }
    fn mean(&self, x: f64, y: f64) -> f64 {
        let c = self.curv.map(|c| c as f64);
        self.level as f64 + self.slope[0] as f64 * x + self.slope[1] as f64 * y - (c[0] * x * x + c[1] * x * y + c[2] * y * y)
    }
    fn look(&self) -> Look { Look { deep: self.deep, shallow: self.shallow, turbidity: self.turbidity, radius: self.radius } }
}
#[derive(Clone, Copy, PartialEq)]
struct Look { deep: [f32; 3], shallow: [f32; 3], turbidity: f32, radius: f32 }

/// Shader values of the sea (`FrameU::sea`). Everything horizontal is measured from the anchor (the camera's place when the frame was
/// set up), where single precision is best
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct SeaU {
    /// (mean level at the anchor, slope x, slope y, wave count / 4)
    mean: [f32; 4],
    /// (curvature xx, xy, yy, hole count)
    curv: [f32; 4],
    /// (anchor x, y, whitecap share, wave height in standard deviations above which whitecaps cover that share)
    anchor: [f32; 4],
    /// (1 / standard deviation of the wave height, slope variance of ripples, of capillaries, 0)
    sigma: [f32; 4],
    /// Waves in fours, longest first: wave vectors x, y, amplitudes, phases at the anchor
    waves: [[[f32; 4]; 4]; MAX_WAVES / 4],
    /// (centre from the anchor, cos, sin of the heading), (half length, half width, foam, foam width)
    holes: [[[f32; 4]; 2]; MAX_HOLES],
}

/// The sea of a renderer: values of the caller and the uploaded surface
pub(crate) struct SeaState { pub(crate) sea: Sea, built: Option<Look>, pub(crate) part: Option<crate::world::PartId> }
impl SeaState {
    pub(crate) fn new(sea: &Sea) -> Self { Self { sea: sea.clone(), built: None, part: None } }
    /// Take over new values without allocating (the lists keep their room)
    pub(crate) fn set(&mut self, s: &Sea) { self.sea.clone_from(s); }
    /// The water to look through when `eye` is below the waves (and not inside a hull)
    pub(crate) fn under(&self, eye: glam::Vec3) -> Option<crate::underwater::Underwater> {
        let s = &self.sea;
        let level = s.height(eye.x, eye.y);
        if eye.z >= level || s.holes.iter().take(MAX_HOLES).any(|h| {
            let (sn, cs) = h.yaw.sin_cos();
            let (x, y) = (eye.x - h.center[0], eye.y - h.center[1]);
            (x * cs + y * sn).abs() < h.half[0] && (y * cs - x * sn).abs() < h.half[1]
        }) { return None; }
        let var: f32 = s.waves.iter().take(MAX_WAVES).map(|w| 0.5 * w.amp * w.amp).sum();
        Some(crate::underwater::Underwater { waves: 4.0 * var.sqrt(), ..crate::underwater::Underwater::sea(level, s.turbidity, s.deep) })
    }
    pub(crate) fn stale(&self) -> bool { self.built != Some(self.sea.look()) }
    pub(crate) fn build(&mut self) -> crate::world::PartDesc { self.built = Some(self.sea.look()); crate::world::PartDesc { part: mesh(&self.sea), images: vec![ripples()] } }

    /// Put the surface around `eye` and fill in the shader values
    pub(crate) fn place(&self, sc: &mut SceneGpu, eye: glam::Vec3) {
        let (ax, ay) = (eye.x as f64, eye.y as f64);
        let s = &self.sea;
        let level = s.mean(ax, ay) as f32;
        fill(&mut sc.frame_u, s, [ax, ay], level);
        let Some(p) = self.part.and_then(|id| sc.parts.get_mut(id.idx as usize).filter(|p| p.gen == id.gen)) else { return };
        for (k, d) in p.data.iter_mut().enumerate() {
            let m = turned(k, [eye.x, eye.y, level]);
            d[..16].copy_from_slice(&m.to_cols_array());
            let c = m.transform_point3(glam::Vec3::new(p.lsph[0], p.lsph[1], p.lsph[2]));
            // Waves and curvature lift the surface off the flat mesh the sphere was made for
            p.sph[k] = [c.x, c.y, c.z, p.lsph[3] * 1.02 + 20.0];
        }
        p.moving = true;
        p.cl.dirty = true;
    }
}
fn fill(f: &mut FrameU, s: &Sea, a: [f64; 2], level: f32) {
    let u = &mut f.sea;
    let c = s.curv.map(|c| c as f64);
    let slope = [s.slope[0] as f64 - 2.0 * c[0] * a[0] - c[1] * a[1], s.slope[1] as f64 - c[1] * a[0] - 2.0 * c[2] * a[1]];
    let nh = s.holes.len().min(MAX_HOLES);
    u.curv = [s.curv[0], s.curv[1], s.curv[2], nh as f32];
    let (mut var, mut steep) = (0.0, 0.0);
    let mut n = 0;
    u.waves = [[[0.0; 4]; 4]; MAX_WAVES / 4];
    // Waves below a tenth of a millimetre (a wind that has died down) cost nothing
    for w in s.waves.iter().take(MAX_WAVES).filter(|w| w.amp.abs() > 1e-4) {
        let v = [w.k[0], w.k[1], w.amp, wrap(w.k[0] as f64 * a[0] + w.k[1] as f64 * a[1] + w.phase as f64)];
        for (row, v) in u.waves[n / 4].iter_mut().zip(v) { row[n % 4] = v; }
        n += 1;
        // Longest first (insertion into the sorted ones before), so that the shading can skip whole groups of four too short for a pixel
        for i in (1..n).rev() {
            let get = |u: &SeaU, i: usize| [0, 1, 2, 3].map(|r| u.waves[i / 4][r][i % 4]);
            let (a, b) = (get(u, i - 1), get(u, i));
            if a[0] * a[0] + a[1] * a[1] <= b[0] * b[0] + b[1] * b[1] { break; }
            for r in 0..4 { u.waves[(i - 1) / 4][r][(i - 1) % 4] = b[r]; u.waves[i / 4][r][i % 4] = a[r]; }
        }
        var += 0.5 * w.amp * w.amp;
        steep += 0.5 * w.amp * w.amp * (w.k[0] * w.k[0] + w.k[1] * w.k[1]);
    }
    u.mean = [level, slope[0] as f32, slope[1] as f32, n.div_ceil(4) as f32];
    let caps = if var > 1e-6 { s.whitecaps.clamp(0.0, 0.5) } else { 0.0 };
    u.anchor = [a[0] as f32, a[1] as f32, caps, normal_above(caps)];
    // Slope variance the wind gives the sea (Cox and Munk 1954), less what the waves of the caller already have:
    // most of it is ripples one can see from close by, the rest capillaries that only blur the sun
    let wind = f.water2[0] + 0.1464 * f.water[3] * f.water[3];
    let left = (wind - steep).max(0.1 * wind);
    u.sigma = [1.0 / var.sqrt().max(1e-3), 0.65 * left, 0.35 * left, 0.0];
    for (o, h) in u.holes.iter_mut().zip(&s.holes) {
        let (sn, cs) = h.yaw.sin_cos();
        *o = [[(h.center[0] as f64 - a[0]) as f32, (h.center[1] as f64 - a[1]) as f32, cs, sn], [h.half[0], h.half[1], h.foam, h.foam_width.max(1e-3)]];
    }
}
/// z with P(X > z) = p for a standard normal X (Abramowitz and Stegun 26.2.23, error below 4.5e-4)
fn normal_above(p: f32) -> f32 {
    let t = (-2.0 * p.clamp(1e-6, 0.5).ln()).sqrt();
    t - (2.515517 + 0.802853 * t + 0.010328 * t * t) / (1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t)
}

/// Quarter turns are exact in floating point, so the four copies of a quarter meet without cracks
fn turned(k: usize, at: [f32; 3]) -> Mat4 {
    let (c, s) = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][k % 4];
    Mat4::from_cols_array(&[c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, at[0], at[1], at[2], 1.0])
}

/// Rings of the surface: (radius, segments in a quarter circle, distance between neighbouring vertices). Up to 50 m from the camera the
/// vertices are at most 0.45 m apart, so every wave from 2.25 m up has its true height there. From there the spacing widens, to 7 % of
/// the distance far out: denser rings would be triangles thinner than a pixel, which cost shading many times over and show nothing
fn rings(radius: f32) -> Vec<(f32, u32, f32)> {
    let mut out = vec![];
    let (mut r, mut seg) = (0.4f32, 3u32);
    loop {
        // The segment count doubles or halves from one ring to the next, never more
        let arc = std::f32::consts::FRAC_PI_2 * r / seg as f32;
        let step = if r < 50.0 { 0.45 } else { (0.45 + 0.025 * (r - 50.0) + 0.045 * (r - 250.0).max(0.0)).min(0.07 * r) };
        if r < 52.0 { if arc > 0.45 { seg *= 2; } } else if seg > 24 && arc * 2.0 < 1.3 * step { seg /= 2; }
        out.push((r, seg, step.max(std::f32::consts::FRAC_PI_2 * r / seg as f32)));
        if r >= radius { return out; }
        r = if r + step * 1.5 >= radius { radius } else { r + step };
    }
}
/// Water material of the surface
pub(crate) fn material(s: &Sea) -> Material {
    Material {
        base: [s.deep[0], s.deep[1], s.deep[2], 1.0], blend: true, double: true, mode: 5, ground: true, swap: [3.0, 0.0], normal_map: Some(0),
        imp: [s.shallow[0], s.shallow[1], s.shallow[2], s.turbidity], no_cast: true, ..Default::default()
    }
}
fn mesh(s: &Sea) -> Part {
    let rs = rings(s.radius.max(200.0));
    let (mut verts, mut idx) = (vec![vert(0.0, 0, 1, rs[0].2)], vec![]);
    // (first vertex, segments) of the previous ring
    let mut prev: Option<(u32, u32)> = None;
    for &(r, n, cell) in &rs {
        let first = verts.len() as u32;
        for j in 0..=n { verts.push(vert(r, j, n, cell)); }
        match prev {
            None => for j in 0..n { idx.extend([0, first + j, first + j + 1]); },
            Some((p, m)) => for j in 0..m.max(n) {
                // Inner ring p with m segments, outer ring with n: equal, or one twice the other
                let (a0, a1) = if n > m { (p + j / 2, p + (j + 1) / 2) } else { (p + j, p + j + 1) };
                let (b0, b1) = if m > n { (first + j / 2, first + (j + 1) / 2) } else { (first + j, first + j + 1) };
                if b0 != b1 { idx.extend([a0, b0, b1]); }
                if a0 != a1 { idx.extend([a0, b1, a1]); }
            },
        }
        prev = Some((first, n));
    }
    let mut p = Part::new("sea", verts, idx, material(s), (0..4).map(|k| turned(k, [0.0; 3])).collect());
    p.lod_auto = false;
    p
}
/// Ripples in a tile that repeats: slopes (rg, 0.5 = level, +-4 standard deviations) of many waves, 3 to 44 to a tile, in all directions, their
/// square (b, 0..12 times its mean) and soft noise for foam and gusts (a). Its mip levels hold means, so mean square less squared mean is
/// the slope variance a pixel cannot show
fn ripples() -> Image {
    const N: usize = 256;
    let mut seed = 0x2545_f491u32;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; seed as f32 / u32::MAX as f32 };
    let tau = std::f32::consts::TAU;
    // Whole numbers of waves to a tile, so one table of sines serves them all
    let sin: Vec<f32> = (0..N).map(|i| (tau * i as f32 / N as f32).sin()).collect();
    let mut wave = |lo: f32, hi: f32| {
        let (n, a) = (lo * (hi / lo).powf(rnd()), tau * rnd());
        let (x, y) = ((n * a.cos()).round() as i32, (n * a.sin()).round() as i32);
        (x, y, (rnd() * N as f32) as i32)
    };
    let slopes: Vec<_> = (0..220).map(|_| wave(3.0, 44.0)).filter(|w| w.0 != 0 || w.1 != 0).collect();
    let soft: Vec<_> = (0..24).map(|_| wave(2.0, 14.0)).collect();
    let at = |w: &(i32, i32, i32), x: usize, y: usize| sin[(w.0 * x as i32 + w.1 * y as i32 + w.2).rem_euclid(N as i32) as usize];
    let mut rgba = Vec::with_capacity(N * N * 4);
    let amp = (2.0 / slopes.len() as f32).sqrt();
    for y in 0..N { for x in 0..N {
        let mut g = [0.0f32; 2];
        for w in &slopes {
            let l = ((w.0 * w.0 + w.1 * w.1) as f32).sqrt();
            let v = amp * at(w, x, y);
            g[0] += v * w.0 as f32 / l; g[1] += v * w.1 as f32 / l;
        }
        let f = 0.5 + 0.2 * soft.iter().map(|w| at(w, x, y)).sum::<f32>() * (2.0 / soft.len() as f32).sqrt();
        let b = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        rgba.extend([b(g[0] / 8.0 + 0.5), b(g[1] / 8.0 + 0.5), b((g[0] * g[0] + g[1] * g[1]) / 12.0), b(f)]);
    } }
    Image { w: N as u32, h: N as u32, rgba }
}
/// Vertex `j` of `seg` on a quarter circle; uv.x = distance to its neighbours (waves too short for it are left to the shading)
fn vert(r: f32, j: u32, seg: u32, cell: f32) -> Vertex {
    let (s, c) = if j == seg { (1.0, 0.0) } else { (std::f64::consts::FRAC_PI_2 * j as f64 / seg as f64).sin_cos() };
    Vertex { pos: [(r as f64 * c) as f32, (r as f64 * s) as f32, 0.0], nrm: [0.0, 0.0, 1.0], uv: [cell, 0.0], col: [1000.0, 0.0, 0.0, 0.0], ext: [0.0; 4] }
}
#[cfg(test)]
mod tests {
    use super::*;
    /// The quarters cover the disc once: triangle areas add up to the circle and none is turned over
    #[test]
    fn mesh_covers_the_disc_once() {
        let s = Sea { radius: 6000.0, ..Default::default() };
        let (mut area, mut tris) = (0.0f64, 0);
        let p = mesh(&s);
        for t in p.prims[0].idx.chunks_exact(3) {
            let v = [0, 1, 2].map(|k| p.prims[0].verts[t[k] as usize].pos.map(|x| x as f64));
            let a = 0.5 * ((v[1][0] - v[0][0]) * (v[2][1] - v[0][1]) - (v[1][1] - v[0][1]) * (v[2][0] - v[0][0]));
            assert!(a > 0.0, "{t:?} {v:?}");
            area += a; tris += 1;
        }
        let full = std::f64::consts::PI * 0.25 * 6000.0 * 6000.0;
        assert!((area / full - 1.0).abs() < 2e-3, "{}", area / full);
        assert!(tris * 4 < 600_000, "{}", tris * 4);
    }
    /// The same surface from another origin: mean level and phases move along
    #[test]
    fn origin_moves_along() {
        let (o, t) = ([31234.5, -8123.25], 5025.0);
        let mk = |o: [f64; 2]| {
            let mut s = Sea { waves: vec![SeaWave::at([0.6, 0.8], 0.31, 1.74, 0.7, 1.1, t, o), SeaWave::at([-1.0, 0.0], 2.79, 5.23, 0.03, 4.0, t, o)], ..Default::default() };
            s.set_mean(1.5, [7.8e-8, 1e-9, 7.7e-8], o);
            s
        };
        let (a, b) = (mk([0.0; 2]), mk(o));
        for (x, y) in [(0.0f32, 0.0f32), (37.0, -12.0), (-250.0, 400.0)] {
            let far = |s: &Sea| { let (x, y) = (x as f64 + o[0], y as f64 + o[1]); s.mean(x, y) + 0.7 * (0.31 * (0.6 * x + 0.8 * y) - 1.74 * t + 1.1).cos() + 0.03 * (-2.79 * x - 5.23 * t + 4.0).cos() };
            assert!((far(&a) - b.height(x, y) as f64).abs() < 1e-3, "{} {}", far(&a), b.height(x, y));
        }
    }
    /// The ripple tile has slopes of mean square 1 in no preferred direction
    #[test]
    fn ripple_tile() {
        let t = ripples();
        let n = (t.w * t.h) as f32;
        let (mut m, mut v, mut sq) = ([0.0f32; 2], [0.0f32; 2], 0.0);
        for p in t.rgba.chunks_exact(4) {
            for k in 0..2 { let g = (p[k] as f32 / 255.0 - 0.5) * 8.0; m[k] += g / n; v[k] += g * g / n; }
            sq += p[2] as f32 / 255.0 * 12.0 / n;
        }
        assert!(m.iter().all(|m| m.abs() < 0.03), "{m:?}");
        assert!((v[0] + v[1] - 1.0).abs() < 0.15 && (sq - 1.0).abs() < 0.15 && (v[0] / v[1]).max(v[1] / v[0]) < 1.8, "{v:?} {sq}");
    }
    #[test]
    fn share_above() { for (p, z) in [(0.01f32, 2.326f32), (0.04, 1.751), (0.1, 1.2816)] { assert!((normal_above(p) - z).abs() < 1e-3); } }
}
