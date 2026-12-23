//! Open sea with large waves (`Renderer::set_sea`): a sum of travelling waves lifts a surface that follows the camera, out to the
//! horizon. The caller gives the waves every frame, so the drawn surface is the very one its physics floats things on
//! ([`Sea::height`] is the same formula on the CPU).
use crate::render::{FrameU, SceneGpu};
use crate::scene::{Image, Material, Part, Vertex};
use glam::Mat4;

/// Most waves and holes of a [`Sea`]; the rest of a longer list is not drawn
pub const MAX_WAVES: usize = 32;
pub const MAX_HOLES: usize = 8;
/// Most points of a [`SeaFront`]
pub const MAX_FRONT: usize = 8;

/// One travelling wave: `amp * cos(k[0] * x + k[1] * y + phase)` metres on top of the mean level
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SeaWave {
    /// Wave vector \[rad/m\]: direction of travel times 2 pi / wavelength
    pub k: [f32; 2],
    /// Amplitude \[m\] (half the height from trough to crest)
    pub amp: f32,
    /// Phase \[rad\] at the world origin at this moment
    pub phase: f32,
    /// How much of [`Sea::bend`] it takes: 1 for the swell the grid was made for, 0 (as `at` sets it) for waves too short to feel the bottom
    pub bend: f32,
}
impl SeaWave {
    /// The wave `amp * cos(k * (dir . p) - omega * t + phase)` at time `t`, for a world whose origin now lies at `origin` in the
    /// coordinates the wave was made in (`[0, 0]` for a fixed origin). Worked out in f64 and wrapped, so long runs and far origins keep
    /// their precision
    pub fn at(dir: [f64; 2], k: f64, omega: f64, amp: f64, phase: f64, t: f64, origin: [f64; 2]) -> Self {
        let ph = k * (dir[0] * origin[0] + dir[1] * origin[1]) - omega * t + phase;
        Self { k: [(k * dir[0]) as f32, (k * dir[1]) as f32], amp: amp as f32, phase: wrap(ph), bend: 0.0 }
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

/// Line where other water meets that of the [`Sea`]: muddy water off a river mouth, or two currents side by side. The colours change over a
/// short way, the line winds and moves with the current, foam gathers along it and the water is choppy there
#[derive(Clone, Debug, PartialEq)]
pub struct SeaFront {
    /// Up to [`MAX_FRONT`] points \[m\], at least 2. The other water lies to the left when going along them. Both ends run straight on,
    /// unless the last point is the first (then the line encloses a patch)
    pub line: Vec<[f32; 2]>,
    /// The other water, as in [`Sea`]
    pub deep: [f32; 3], pub shallow: [f32; 3], pub turbidity: f32,
    /// Way over which one water changes into the other \[m\]
    pub width: f32,
    /// How far the line winds to either side \[m\]; its bends are about 15 times as long
    pub wander: f32,
    /// How far the current has carried the bends so far \[m\]: its velocity times the time
    pub drift: [f32; 2],
    /// Foam along the line: 0 none, 0.5 scattered bits, 1 an unbroken white line; and its width \[m\]
    pub foam: f32, pub foam_width: f32,
    /// Colour of what the currents sweep together (scum, silt, weed) in a ribbon on the side of the other water, how much of it (0..1) and
    /// the width of the ribbon \[m\]
    pub scum: [f32; 3], pub scum_amount: f32, pub scum_width: f32,
    /// How much choppier the ripples are at the line (0 = as everywhere)
    pub chop: f32,
}
impl Default for SeaFront {
    /// Olive green water of a muddy river, with a tan ribbon and bits of foam along its edge; no line yet
    fn default() -> Self {
        Self {
            line: vec![], deep: [0.075, 0.088, 0.042], shallow: [0.20, 0.19, 0.11], turbidity: 0.9, width: 1.2, wander: 25.0, drift: [0.0; 2],
            foam: 0.4, foam_width: 1.4, scum: [0.40, 0.29, 0.11], scum_amount: 0.85, scum_width: 5.0, chop: 0.3,
        }
    }
}
impl SeaFront {
    /// Milky blue green water (fine silt of glaciers, or a paler sea) with a white line of foam along its edge
    pub fn milky() -> Self {
        Self { deep: [0.055, 0.125, 0.115], shallow: [0.14, 0.26, 0.23], turbidity: 0.7, foam: 1.0, foam_width: 2.2, scum_amount: 0.0, ..Default::default() }
    }
    /// Distance to the line \[m\], positive in the other water, as it winds (the shader adds small detail to it)
    pub fn distance(&self, x: f32, y: f32) -> f32 {
        let n = self.line.len().min(MAX_FRONT);
        if n < 2 { return f32::NEG_INFINITY; }
        let w = self.wander.max(1e-3);
        let s = 0.4 / w;
        let a = [(x - self.drift[0]) * s, (y - self.drift[1]) * s];
        let mut o = [0.5 * w * (a[1] + 1.3 * (0.6 * a[0]).sin()).sin(), 0.5 * w * (1.2 * a[0] + 1.7 + 1.1 * (0.7 * a[1]).sin()).sin()];
        let b = [2.7 * (a[0] + o[0] * s), 2.7 * (a[1] + o[1] * s)];
        o[0] += 0.2 * w * (0.8 * b[1] - 0.6 * b[0] + 0.6).sin();
        o[1] += 0.2 * w * (0.7 * b[0] + 0.7 * b[1] + 2.1).sin();
        // Small zigzags
        let c = [3.1 * b[0], 3.1 * b[1]];
        o[0] += 0.08 * w * (0.9 * c[1] + 0.5 * c[0] + 1.2 * b[0].sin()).sin();
        o[1] += 0.08 * w * (0.8 * c[0] - 0.6 * c[1] + 1.2 * b[1].sin() + 4.0).sin();
        let p = [x + o[0], y + o[1]];
        let open = self.line[0] != self.line[n - 1];
        // The nearest piece decides; at a corner two are equally near, and the one seen more from the side is right
        let mut best = (f32::INFINITY, 0.0f32);
        for i in 0..n - 1 {
            let (a, b) = (self.line[i], self.line[i + 1]);
            let (e, v) = ([b[0] - a[0], b[1] - a[1]], [p[0] - a[0], p[1] - a[1]]);
            let l = (e[0] * e[0] + e[1] * e[1]).sqrt().max(1e-6);
            let t = (v[0] * e[0] + v[1] * e[1]) / l;
            let h = (e[0] * v[1] - e[1] * v[0]) / l;
            let off = (t - t.clamp(if open && i == 0 { f32::NEG_INFINITY } else { 0.0 }, if open && i + 2 == n { f32::INFINITY } else { l })).abs();
            let d = off.hypot(h);
            if d < best.0 - 1e-3 || (d < best.0 + 1e-3 && h.abs() > best.1.abs()) { best = (d, h); }
        }
        best.0.copysign(best.1)
    }
    /// Share of the other water at (x, y), 0..1
    pub fn share(&self, x: f32, y: f32) -> f32 {
        let w = self.width.max(0.1);
        let t = (self.distance(x, y) / w * 0.5 + 0.5).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }
}

/// Muddy water of a river spreading over the sea: dense at the mouth, thinner and thinner outward in swirling bands. Thin mud colours the
/// water blue green, more of it green, then the colour of the mud itself.
/// Looks only: how far it reaches, bends and has been carried comes from the caller (river flow, currents, tide), nothing here keeps time
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeaPlume {
    /// Middle of the river mouth \[m\], the way the water leaves it (unit vector) and half the width of the mouth \[m\]
    pub mouth: [f32; 2], pub dir: [f32; 2], pub half_width: f32,
    /// How far out the water is clearly coloured \[m\]
    pub reach: f32,
    /// Bend by a current along the coast: sideways shift at `reach` as a share of it, positive to the left
    pub bend: f32,
    /// How far the outflow has carried the swirls so far \[m\]: its speed times the time
    pub carried: f32,
    /// Linear colour of the mud, and how much of it the river brings: 0.05 a clear mountain river (a hint of
    /// green), 0.25 after rain, 1 a river that is mud itself or in flood
    pub mud: [f32; 3], pub amount: f32,
}
impl Default for SeaPlume {
    fn default() -> Self { Self { mouth: [0.0; 2], dir: [1.0, 0.0], half_width: 60.0, reach: 800.0, bend: 0.0, carried: 0.0, mud: [0.36, 0.27, 0.15], amount: 1.0 } }
}
impl SeaPlume {
    /// Mud in the water at (x, y), 0..`amount` (the shader adds fine streaks to it)
    pub fn density(&self, x: f32, y: f32) -> f32 {
        let (w, far) = (self.half_width.max(0.1), self.reach.max(1.0));
        let d = [x - self.mouth[0], y - self.mouth[1]];
        let (s, l) = (d[0] * self.dir[0] + d[1] * self.dir[1], d[1] * self.dir[0] - d[0] * self.dir[1]);
        let k = 6.0 / far;
        let mut v = [(s - self.carried) * k, l * k];
        let (mut o, mut a) = ([0.0f32; 2], 1.0f32);
        for i in 0..4 {
            let i = i as f32;
            let e = [(v[1] + 1.7 * i).sin(), (1.13 * v[0] + 2.9 * i).sin()];
            o[0] += a * e[0]; o[1] += a * e[1];
            v = [1.8 * (0.8 * (v[0] + e[0]) - 0.6 * (v[1] + e[1])), 1.8 * (0.6 * (v[0] + e[0]) + 0.8 * (v[1] + e[1]))];
            a /= 1.8;
        }
        let t = (s / (0.7 * far)).clamp(0.0, 1.0);
        let m = (0.06 + 0.75 * t * t * (3.0 - 2.0 * t)) / k;
        let (s2, l2) = (s + o[0] * m, l + o[1] * m - self.bend * s * s.max(0.0) / far);
        let b = w + 0.32 * s2.max(0.0);
        let along = if s2 > 0.0 { s2 / far * 1.3 } else { s2 / w };
        self.amount * (-(l2 / b).powi(2) - along * along).exp() * (w / b).sqrt()
    }
    /// What the mud makes of water of colour `c`
    fn tint(&self, c: [f32; 3], density: f32) -> [f32; 3] {
        // Light scattered back by thin mud still crosses much water, which takes its red
        let (thin, thick) = (1.0 - (-9.0 * density).exp(), 1.0 - (-3.2 * density * density.sqrt()).exp());
        std::array::from_fn(|i| { let a = c[i] + (self.mud[i] * [0.09, 0.72, 1.15][i] - c[i]) * thin; a + (self.mud[i] - a) * thick })
    }
}

/// Still water next to the open sea (the mouth of a river, a harbour behind its breakwater): the waves die down there, the level turns to
/// that of the river, and the river's own surface (`Material::mode` 5 with `swap[0]` = 2) fades in as the sea ends. A grid of distances says where
#[derive(Clone, Debug, PartialEq)]
pub struct SeaMask {
    /// Position of the first grid point \[m\], distance between points \[m\]
    pub origin: [f32; 2], pub cell: f32,
    pub cols: u32, pub rows: u32,
    /// Distance to the edge of the still water \[m\], row by row (x first): negative inside it, positive in the open sea. Beyond the grid the
    /// value of its nearest point holds. Along a river, keep the edge away from the banks (`fade` or more), so that only the way to the
    /// mouth counts
    pub dist: Vec<f32>,
    /// Over the first half of this \[m\] (from the edge inward) the waves die down, over the second half the river takes over
    pub fade: f32,
    /// Level of the still water at the hand-over \[m\]
    pub level: f32,
}
impl SeaMask {
    /// `dist` at (x, y), between the points
    pub fn distance(&self, x: f32, y: f32) -> f32 { between(self.origin, self.cell, self.cols, self.rows, &self.dist, x, y) }
    fn open(&self, d: f32) -> f32 { let t = (d / (0.5 * self.fade) + 1.0).clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) }
    /// The grid is whole (a mask that is not is ignored)
    pub fn ok(&self) -> bool { self.cols > 1 && self.rows > 1 && self.cell > 0.0 && self.fade > 0.0 && self.dist.len() == (self.cols * self.rows) as usize }
}
/// How high the waves are from place to place: behind an island, over a reef, in a lagoon. A grid of factors
#[derive(Clone, Debug, PartialEq)]
pub struct SeaField {
    /// Position of the first grid point \[m\], distance between points \[m\]
    pub origin: [f32; 2], pub cell: f32,
    pub cols: u32, pub rows: u32,
    /// Factor on the amplitude of every wave, row by row (x first). Beyond the grid the value of its nearest point holds
    pub height: Vec<f32>,
    /// Highest sea the water carries at each point \[m\], as significant wave height ([`Sea::significant`]), in the order of `height`: about
    /// 0.6 of the depth, 0 on land. Higher waves are cut down to it and foam where they break. Empty = no limit
    pub limit: Vec<f32>,
}
impl SeaField {
    /// `height` at (x, y), between the points, before the limit
    pub fn factor(&self, x: f32, y: f32) -> f32 { between(self.origin, self.cell, self.cols, self.rows, &self.height, x, y) }
    /// Factor of a sea of that significant height at (x, y): `factor`, no higher than `limit` allows. Smooth between the two
    pub fn limited(&self, x: f32, y: f32, significant: f32) -> f32 {
        let f = self.factor(x, y);
        if self.limit.is_empty() || significant <= 0.0 { return f; }
        bounded(f, 0.1 + between(self.origin, self.cell, self.cols, self.rows, &self.limit, x, y) / significant)
    }
    /// Both channels for the texture
    fn texels(&self) -> Vec<f32> { self.height.iter().zip(&self.limit).flat_map(|(h, l)| [*h, *l]).collect() }
    /// The grids are whole (one that is not is ignored)
    pub fn ok(&self) -> bool {
        let n = (self.cols * self.rows) as usize;
        self.cols > 1 && self.rows > 1 && self.cell > 0.0 && self.height.len() == n && (self.limit.is_empty() || self.limit.len() == n)
    }
}
/// The smaller of `f` and `r`, rounded off where they meet; exactly `f` from r = 1.5 f on
fn bounded(f: f32, r: f32) -> f32 {
    if r >= 1.5 * f { return f; }
    let w = 0.5 * f;
    let h = (w - (f - r).abs()).max(0.0);
    f.min(r) - h * h / (4.0 * w)
}

/// How the swell bends round islands and over shallows, where it runs slower: a wave of vector `k` has the phase
/// `k . (p + bend * delay(p) * dir) + phase` at p ([`SeaWave::bend`]). Its frequency stays, its crests turn and close up
#[derive(Clone, Debug, PartialEq)]
pub struct SeaBend {
    /// Position of the first grid point \[m\], distance between points \[m\]
    pub origin: [f32; 2], pub cell: f32,
    pub cols: u32, pub rows: u32,
    /// How much later than over deep water the swell arrives, as a distance \[m\] in deep water, row by row (x first). Beyond the grid the
    /// value of its nearest point holds, so let it end at 0 there
    pub delay: Vec<f32>,
    /// The way the swell travels in deep water (unit vector)
    pub dir: [f32; 2],
}
impl SeaBend {
    /// `delay` at (x, y), between the points
    pub fn at(&self, x: f32, y: f32) -> f32 { between(self.origin, self.cell, self.cols, self.rows, &self.delay, x, y) }
    /// Slope of `delay` at (x, y): central differences at the points (one-sided at the rim), and between them as `delay` itself, so that it
    /// has no steps
    pub fn slope(&self, x: f32, y: f32) -> [f32; 2] {
        let g = self.texels();
        let part = |k: usize| between_by(self.origin, self.cell, self.cols, self.rows, |i| g[i][k], x, y);
        [part(1), part(2)]
    }
    /// (delay, its slope x, y, 0) at every point
    fn texels(&self) -> Vec<[f32; 4]> {
        sloped(&self.delay, self.cols as usize, self.rows as usize, self.cell)
    }
    /// The grid is whole (one that is not is ignored)
    pub fn ok(&self) -> bool { self.cols > 1 && self.rows > 1 && self.cell > 0.0 && self.delay.len() == (self.cols * self.rows) as usize }
}

/// Rocks and cliffs standing in the sea: how far it is to the nearest one. Waves that strike them throw up white water, which the backwash
/// carries out again as foam. Looks only. [`SeaRocks::from_ground`] makes the grid from the height of the ground
#[derive(Clone, Debug, PartialEq)]
pub struct SeaRocks {
    /// Position of the first grid point \[m\], distance between points \[m\] (1 m shows single boulders, 4 m does for cliffs)
    pub origin: [f32; 2], pub cell: f32,
    pub cols: u32, pub rows: u32,
    /// Distance to the waterline of the nearest rock \[m\], negative inside it, row by row (x first). [`SeaRocks::REACH`] = none near.
    /// Beyond the grid the value of its nearest point holds
    pub dist: Vec<f32>,
    /// How much foam: 1 for rough rock, less for a smooth wall
    pub foam: f32,
}
impl SeaRocks {
    /// Farther from a rock than this nothing shows \[m\]
    pub const REACH: f32 = 24.0;
    /// From the height of the ground, rocks included. The waterline at `level` counts as rock where the ground rises more steeply than `steep`
    /// (rise over run; 0.5 leaves beaches out)
    pub fn from_ground(origin: [f32; 2], cell: f32, cols: u32, rows: u32, level: f32, steep: f32, ground: impl Fn(f32, f32) -> f32) -> Self {
        let (n, m) = (cols as usize, rows as usize);
        let h: Vec<f32> = (0..n * m).map(|q| ground(origin[0] + (q % n) as f32 * cell, origin[1] + (q / n) as f32 * cell) - level).collect();
        // Nearest waterline at each point: of rock, and of any kind
        let (mut rock, mut any) = (vec![Self::REACH; n * m], vec![Self::REACH; n * m]);
        for j in 0..m.saturating_sub(1) { for i in 0..n.saturating_sub(1) {
            let c = [h[j * n + i], h[j * n + i + 1], h[(j + 1) * n + i + 1], h[(j + 1) * n + i]];
            let at = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0f32]];
            // Where the waterline crosses the sides of the square, in units of its side
            let (mut cut, mut k) = ([[0.0f32; 2]; 4], 0);
            for e in 0..4 {
                let (a, b) = (e, (e + 1) % 4);
                if (c[a] >= 0.0) != (c[b] >= 0.0) { let f = c[a] / (c[a] - c[b]); cut[k] = std::array::from_fn(|d| at[a][d] + (at[b][d] - at[a][d]) * f); k += 1; }
            }
            if k == 0 { continue; }
            let slope = (0.5 * (c[1] + c[2] - c[0] - c[3])).hypot(0.5 * (c[2] + c[3] - c[0] - c[1])) / cell;
            let w = (Self::REACH / cell).ceil() as usize + 1;
            for s in cut[..k].chunks_exact(2) {
                let d = [s[1][0] - s[0][0], s[1][1] - s[0][1]];
                let l2 = (d[0] * d[0] + d[1] * d[1]).max(1e-9);
                for y in j.saturating_sub(w)..(j + w + 1).min(m) { for x in i.saturating_sub(w)..(i + w + 1).min(n) {
                    let v = [x as f32 - i as f32 - s[0][0], y as f32 - j as f32 - s[0][1]];
                    let t = ((v[0] * d[0] + v[1] * d[1]) / l2).clamp(0.0, 1.0);
                    let far = (v[0] - d[0] * t).hypot(v[1] - d[1] * t) * cell;
                    let q = y * n + x;
                    any[q] = any[q].min(far);
                    if slope > steep { rock[q] = rock[q].min(far); }
                } }
            }
        } }
        // Land behind a beach is no rock, however near one is: there the water may run up
        let dist = (0..n * m).map(|q| if h[q] >= 0.0 && rock[q] < Self::REACH && rock[q] <= any[q] { -rock[q] } else { rock[q] }).collect();
        Self { origin, cell, cols, rows, dist, foam: 1.0 }
    }
    /// `dist` at (x, y), between the points
    pub fn distance(&self, x: f32, y: f32) -> f32 { between(self.origin, self.cell, self.cols, self.rows, &self.dist, x, y) }
    /// (distance, the way out to sea, 0) at every point
    fn texels(&self) -> Vec<[f32; 4]> { sloped(&self.dist, self.cols as usize, self.rows as usize, self.cell) }
    /// The grid is whole (one that is not is ignored)
    pub fn ok(&self) -> bool { self.cols > 1 && self.rows > 1 && self.cell > 0.0 && self.dist.len() == (self.cols * self.rows) as usize }
}
/// (value, its slope x, y, 0) at every point of a grid
fn sloped(v: &[f32], n: usize, m: usize, cell: f32) -> Vec<[f32; 4]> {
    let at = |i: usize, j: usize| v[j * n + i];
    (0..n * m).map(|q| {
        let (i, j) = (q % n, q / n);
        let (i0, i1, j0, j1) = (i.saturating_sub(1), (i + 1).min(n - 1), j.saturating_sub(1), (j + 1).min(m - 1));
        [at(i, j), (at(i1, j) - at(i0, j)) / ((i1 - i0) as f32 * cell), (at(i, j1) - at(i, j0)) / ((j1 - j0) as f32 * cell), 0.0]
    }).collect()
}

/// Value of a grid at (x, y), bilinear between its points; beyond it that of the nearest point of its rim
fn between(origin: [f32; 2], cell: f32, cols: u32, rows: u32, v: &[f32], x: f32, y: f32) -> f32 { between_by(origin, cell, cols, rows, |i| v[i], x, y) }
fn between_by(origin: [f32; 2], cell: f32, cols: u32, rows: u32, v: impl Fn(usize) -> f32, x: f32, y: f32) -> f32 {
    let (nx, ny) = ((cols - 1) as f32, (rows - 1) as f32);
    let (gx, gy) = (((x - origin[0]) / cell).clamp(0.0, nx), ((y - origin[1]) / cell).clamp(0.0, ny));
    let (i, j) = (gx.floor().min(nx - 1.0), gy.floor().min(ny - 1.0));
    let (fx, fy) = (gx - i, gy - j);
    let at = |a: usize, b: usize| v((j as usize + b) * cols as usize + i as usize + a);
    (at(0, 0) * (1.0 - fx) + at(1, 0) * fx) * (1.0 - fy) + (at(0, 1) * (1.0 - fx) + at(1, 1) * fx) * fy
}

/// Grids of the sea on the GPU, each a single point while it is not set
pub(crate) struct Grids { pub(crate) mask: wgpu::TextureView, pub(crate) field: wgpu::TextureView, pub(crate) bend: wgpu::TextureView, pub(crate) rocks: wgpu::TextureView, pub(crate) net: Option<wgpu::TextureView>, pub(crate) none: wgpu::TextureView }
impl Grids {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self { mask: grid(device, queue, 1, 1, &[0.0]), field: grid(device, queue, 1, 1, &[1.0]), bend: grid(device, queue, 1, 1, &[0.0; 4]), rocks: grid(device, queue, 1, 1, &[0.0; 4]), net: None, none: blank(device) }
    }
    /// Upload what is another `Arc` than last time; true = the views changed
    pub(crate) fn update(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, st: &mut SeaState) -> bool {
        let s = &st.sea;
        let mut any = false;
        if renew(&mut st.masked, s.mask.as_ref().filter(|m| m.ok())) {
            self.mask = st.masked.as_ref().map_or_else(|| grid(device, queue, 1, 1, &[0.0]), |m| grid(device, queue, m.cols, m.rows, &m.dist)); any = true;
        }
        if renew(&mut st.fielded, s.field.as_ref().filter(|m| m.ok())) {
            self.field = st.fielded.as_ref().map_or_else(|| grid(device, queue, 1, 1, &[1.0]), |m| if m.limit.is_empty() { grid(device, queue, m.cols, m.rows, &m.height) } else { grid(device, queue, m.cols, m.rows, &m.texels()) }); any = true;
        }
        if renew(&mut st.bent, s.bend.as_ref().filter(|m| m.ok())) {
            self.bend = st.bent.as_ref().map_or_else(|| grid(device, queue, 1, 1, &[0.0; 4]), |m| grid(device, queue, m.cols, m.rows, bytemuck::cast_slice(&m.texels()))); any = true;
        }
        if renew(&mut st.rocky, s.rocks.as_ref().filter(|m| m.ok())) {
            self.rocks = st.rocky.as_ref().map_or_else(|| grid(device, queue, 1, 1, &[0.0; 4]), |m| grid(device, queue, m.cols, m.rows, bytemuck::cast_slice(&m.texels()))); any = true;
        }
        any
    }
}
fn renew<T>(old: &mut Option<std::sync::Arc<T>>, new: Option<&std::sync::Arc<T>>) -> bool {
    let same = match (new, &*old) { (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b), (a, b) => a.is_none() && b.is_none() };
    if !same { *old = new.cloned(); }
    !same
}
/// Stands in for the net of foam until a sea asks for it
fn blank(device: &wgpu::Device) -> wgpu::TextureView {
    device.create_texture(&wgpu::TextureDescriptor { texture_binding_view_dimension: None, label: Some("sea-no-net"), size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1,
        dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[] }).create_view(&Default::default())
}
/// Texture of a grid with one or four values a point
fn grid(device: &wgpu::Device, queue: &wgpu::Queue, w: u32, h: u32, d: &[f32]) -> wgpu::TextureView {
    let channels = d.len() as u32 / (w * h);
    let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
    let tex = device.create_texture(&wgpu::TextureDescriptor { texture_binding_view_dimension: None, label: Some("sea-grid"), size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
        format: match channels { 1 => wgpu::TextureFormat::R32Float, 2 => wgpu::TextureFormat::Rg32Float, _ => wgpu::TextureFormat::Rgba32Float }, usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[] });
    queue.write_texture(wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        bytemuck::cast_slice(d), wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4 * channels), rows_per_image: Some(h) }, size);
    tex.create_view(&Default::default())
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
    /// Other water next to this one
    pub front: Option<SeaFront>,
    /// Muddy water of a river
    pub plume: Option<SeaPlume>,
    /// Still water it runs into. Uploaded when it is another `Arc` than before
    pub mask: Option<std::sync::Arc<SeaMask>>,
    /// Wave height from place to place, and how the swell bends. Uploaded when they are another `Arc` than before
    pub field: Option<std::sync::Arc<SeaField>>,
    pub bend: Option<std::sync::Arc<SeaBend>>,
    /// Rocks and cliffs the waves strike. Uploaded when it is another `Arc` than before
    pub rocks: Option<std::sync::Arc<SeaRocks>>,
    /// Light lost per metre of water for red, green and blue, for clear water over a bright bottom ([0.35, 0.05, 0.03] at a coral island):
    /// the bottom then shows down to 20 m and more, white sand turning turquoise with depth. None = after `turbidity`
    pub absorb: Option<[f32; 3]>,
    /// Breaking waves leave a net of foam that thins out and bubbles that turn the water jade, and thin crests let light through. Off = plainer
    /// foam that is gone sooner, for slow graphics cards
    pub trails: bool,
    /// Salt in the water \[psu\]: 35 the open ocean, 20 to 30 near large rivers, 0 a lake. It sets how much foam breaking waves make: small bubbles
    /// run together in fresh water, which has a third of the bubbles; brackish water of 12 to 25 has most (Anguelova and Huq 2018).
    /// Where a [`SeaPlume`] spreads the water is fresher by itself
    pub salinity: f32,
    /// Dissolved organic matter that stiffens the films of the bubbles, from plankton and rivers: 0 the clearest ocean .. 1 a bloom. It sets
    /// how long foam lasts: 1.4 s to 4.8 s, the range Callaghan et al. (2012) saw at sea. 0.44 = 2.4 s
    pub organic: f32,
    /// How far the surface reaches around the camera \[m\]
    pub radius: f32,
}
impl Default for Sea {
    fn default() -> Self {
        Self { level: 0.0, slope: [0.0; 2], curv: [0.0; 3], waves: vec![], whitecaps: 0.0, holes: vec![], deep: [0.012, 0.05, 0.07], shallow: [0.10, 0.36, 0.36], turbidity: 0.3, front: None, plume: None, mask: None, field: None, bend: None, rocks: None, absorb: None, trails: true, salinity: 35.0, organic: 0.44, radius: 40_000.0 }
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
    /// Significant wave height of `waves` \[m\]: four standard deviations, before mask and field
    pub fn significant(&self) -> f32 { 4.0 * self.waves.iter().map(|w| 0.5 * w.amp * w.amp).sum::<f32>().sqrt() }
    /// Height of the surface at (x, y) \[m\]
    pub fn height(&self, x: f32, y: f32) -> f32 {
        let (x, y) = (x as f64, y as f64);
        let (mut level, mut open) = (self.mean(x, y), 1.0);
        if let Some(m) = self.mask.as_ref().filter(|m| m.ok()) {
            open = m.open(m.distance(x as f32, y as f32)) as f64;
            level = m.level as f64 + (level - m.level as f64) * open;
        }
        if let Some(f) = self.field.as_ref().filter(|f| f.ok()) { open *= f.limited(x as f32, y as f32, self.significant()) as f64; }
        // Where the waves of this place come from over deep water
        let d = self.bend.as_ref().filter(|b| b.ok()).map_or([0.0; 2], |b| { let d = b.at(x as f32, y as f32) as f64; b.dir.map(|v| d * v as f64) });
        (level + open * self.waves.iter().take(MAX_WAVES).map(|w| w.amp as f64 * (w.k[0] as f64 * (x + w.bend as f64 * d[0]) + w.k[1] as f64 * (y + w.bend as f64 * d[1]) + w.phase as f64).cos()).sum::<f64>()) as f32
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
    /// (1 / standard deviation of the wave height, slope variance of ripples, of capillaries, points of the front or 0; negative = closed)
    sigma: [f32; 4],
    /// Waves in fours, longest first: wave vectors x, y, amplitudes, phases at the anchor, share of the bend times wave vector along its direction
    waves: [[[f32; 4]; 5]; MAX_WAVES / 4],
    /// (centre from the anchor, cos, sin of the heading), (half length, half width, foam, foam width)
    holes: [[[f32; 4]; 2]; MAX_HOLES],
    /// SeaFront: (deep, turbidity), (shallow, width), (anchor less drift, wander, foam), (chop, foam width, scum amount, scum width), (scum colour, 0)
    front: [[f32; 4]; 5],
    /// Its points from the anchor, two by two
    line: [[f32; 4]; MAX_FRONT / 2],
    /// SeaMask: (first point from the anchor, 1 / cell, fade or 0 = none), (columns - 1, rows - 1, level, 0)
    mask: [[f32; 4]; 2],
    /// SeaPlume: (mouth from the anchor, direction), (half width, reach, bend, carried), (mud, amount or 0 = none)
    plume: [[f32; 4]; 3],
    /// SeaField: (first point from the anchor, 1 / cell, 1 or 0 = none), (columns - 1, rows - 1, 1 / significant height or 0 = no limit, 1 = Sea::trails)
    field: [[f32; 4]; 2],
    /// SeaBend: the same, with the direction at the end
    bend: [[f32; 4]; 2],
    /// SeaRocks: the same, with the amount of foam and 0 at the end
    rocks: [[f32; 4]; 2],
    /// (light lost per metre, 1 or 0 = after the turbidity)
    absorb: [f32; 4],
    /// (salinity, factor on how long foam lasts, 0, 0)
    brine: [f32; 4],
}

impl SeaU { pub(crate) fn clear_mask(&mut self) { self.mask = [[0.0; 4]; 2]; } }

/// The sea of a renderer: values of the caller and the uploaded surface
pub(crate) struct SeaState { pub(crate) sea: Sea, /** The mask uploaded last */ pub(crate) masked: Option<std::sync::Arc<SeaMask>>, fielded: Option<std::sync::Arc<SeaField>>, bent: Option<std::sync::Arc<SeaBend>>, rocky: Option<std::sync::Arc<SeaRocks>>, built: Option<Look>, pub(crate) part: Option<crate::world::PartId> }
impl SeaState {
    pub(crate) fn new(sea: &Sea) -> Self { Self { sea: sea.clone(), masked: None, fielded: None, bent: None, rocky: None, built: None, part: None } }
    /// Take over new values without allocating (the lists keep their room)
    pub(crate) fn set(&mut self, s: &Sea) {
        let o = &mut self.sea;
        let (mut waves, mut holes, mut front) = (std::mem::take(&mut o.waves), std::mem::take(&mut o.holes), o.front.take());
        waves.clone_from(&s.waves);
        holes.clone_from(&s.holes);
        match (&mut front, &s.front) {
            (Some(a), Some(b)) => { let mut line = std::mem::take(&mut a.line); line.clone_from(&b.line); *a = SeaFront { line, ..*b }; }
            (a, b) => a.clone_from(b),
        }
        let (mask, field, bend, rocks, absorb, trails, salinity, organic) = (s.mask.clone(), s.field.clone(), s.bend.clone(), s.rocks.clone(), s.absorb, s.trails, s.salinity, s.organic);
        let (level, slope, curv, whitecaps, deep, shallow, turbidity, plume, radius) = (s.level, s.slope, s.curv, s.whitecaps, s.deep, s.shallow, s.turbidity, s.plume, s.radius);
        *o = Sea { level, slope, curv, waves, whitecaps, holes, deep, shallow, turbidity, front, plume, mask, field, bend, rocks, absorb, trails, salinity, organic, radius };
    }
    /// The water to look through when `eye` is below the waves (and not inside a hull)
    pub(crate) fn under(&self, eye: glam::Vec3) -> Option<crate::underwater::Underwater> {
        let s = &self.sea;
        let level = s.height(eye.x, eye.y);
        if eye.z >= level || s.mask.as_ref().is_some_and(|m| m.ok() && m.distance(eye.x, eye.y) < -1.1 * m.fade) || s.holes.iter().take(MAX_HOLES).any(|h| {
            let (sn, cs) = h.yaw.sin_cos();
            let (x, y) = (eye.x - h.center[0], eye.y - h.center[1]);
            (x * cs + y * sn).abs() < h.half[0] && (y * cs - x * sn).abs() < h.half[1]
        }) { return None; }
        let var: f32 = s.waves.iter().take(MAX_WAVES).map(|w| 0.5 * w.amp * w.amp).sum();
        let (mut deep, mut turbidity) = (s.deep, s.turbidity);
        if let Some(f) = &s.front {
            let k = f.share(eye.x, eye.y);
            deep = std::array::from_fn(|i| deep[i] + (f.deep[i] - deep[i]) * k);
            turbidity += (f.turbidity - turbidity) * k;
        }
        if let Some(p) = &s.plume {
            let d = p.density(eye.x, eye.y);
            deep = p.tint(deep, d);
            turbidity += (1.0 - turbidity) * (1.0 - (-6.0 * d).exp());
        }
        let mut w = crate::underwater::Underwater { waves: 4.0 * var.sqrt(), ..crate::underwater::Underwater::sea(level, turbidity, deep) };
        // What mud adds to the clear water
        if let Some(a) = s.absorb { let base = crate::underwater::Underwater::sea(level, s.turbidity, deep).attenuation; w.attenuation = std::array::from_fn(|i| a[i] + (w.attenuation[i] - base[i]).max(0.0)); }
        Some(w)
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
    u.waves = [[[0.0; 4]; 5]; MAX_WAVES / 4];
    let to = s.bend.as_ref().filter(|b| b.ok()).map_or([0.0; 2], |b| b.dir);
    // Waves below a tenth of a millimetre (a wind that has died down) cost nothing
    for w in s.waves.iter().take(MAX_WAVES).filter(|w| w.amp.abs() > 1e-4) {
        let v = [w.k[0], w.k[1], w.amp, wrap(w.k[0] as f64 * a[0] + w.k[1] as f64 * a[1] + w.phase as f64), w.bend * (w.k[0] * to[0] + w.k[1] * to[1])];
        for (row, v) in u.waves[n / 4].iter_mut().zip(v) { row[n % 4] = v; }
        n += 1;
        // Longest first (insertion into the sorted ones before), so that the shading can skip whole groups of four too short for a pixel
        for i in (1..n).rev() {
            let get = |u: &SeaU, i: usize| [0, 1, 2, 3, 4].map(|r| u.waves[i / 4][r][i % 4]);
            let (a, b) = (get(u, i - 1), get(u, i));
            if a[0] * a[0] + a[1] * a[1] <= b[0] * b[0] + b[1] * b[1] { break; }
            for r in 0..5 { u.waves[(i - 1) / 4][r][(i - 1) % 4] = b[r]; u.waves[i / 4][r][i % 4] = a[r]; }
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
    let front = s.front.as_ref().filter(|f| f.line.len() > 1);
    let np = front.map_or(0, |f| f.line.len().min(MAX_FRONT));
    u.sigma = [1.0 / var.sqrt().max(1e-3), 0.65 * left, 0.35 * left, front.map_or(0.0, |f| if f.line[0] == f.line[np - 1] { -(np as f32) } else { np as f32 })];
    u.mask = s.mask.as_ref().filter(|m| m.ok()).map_or([[0.0; 4]; 2], |m| [[(m.origin[0] as f64 - a[0]) as f32, (m.origin[1] as f64 - a[1]) as f32, 1.0 / m.cell, m.fade],
        [(m.cols - 1) as f32, (m.rows - 1) as f32, m.level, 0.0]]);
    let head = |o: [f32; 2], cell: f32| [(o[0] as f64 - a[0]) as f32, (o[1] as f64 - a[1]) as f32, 1.0 / cell, 1.0];
    u.field = s.field.as_ref().filter(|m| m.ok()).map_or([[0.0; 4]; 2], |m| {
        let hs = s.significant();
        [head(m.origin, m.cell), [(m.cols - 1) as f32, (m.rows - 1) as f32, if m.limit.is_empty() || hs <= 0.0 { 0.0 } else { 1.0 / hs }, 0.0]]
    });
    u.field[1][3] = s.trails as u8 as f32;
    u.bend = s.bend.as_ref().filter(|m| m.ok()).map_or([[0.0; 4]; 2], |m| [head(m.origin, m.cell), [(m.cols - 1) as f32, (m.rows - 1) as f32, m.dir[0], m.dir[1]]]);
    u.rocks = s.rocks.as_ref().filter(|m| m.ok()).map_or([[0.0; 4]; 2], |m| [head(m.origin, m.cell), [(m.cols - 1) as f32, (m.rows - 1) as f32, m.foam, 0.0]]);
    u.brine = [s.salinity.max(0.0), 3.4f32.powf(s.organic.clamp(0.0, 1.0) - 0.44), 0.0, 0.0];
    u.absorb = s.absorb.map_or([0.0; 4], |a| [a[0], a[1], a[2], 1.0]);
    u.plume = s.plume.map_or([[0.0; 4]; 3], |p| [[(p.mouth[0] as f64 - a[0]) as f32, (p.mouth[1] as f64 - a[1]) as f32, p.dir[0], p.dir[1]],
        [p.half_width.max(0.1), p.reach.max(1.0), p.bend, p.carried], [p.mud[0], p.mud[1], p.mud[2], p.amount]]);
    if let Some(f) = front {
        u.front = [[f.deep[0], f.deep[1], f.deep[2], f.turbidity], [f.shallow[0], f.shallow[1], f.shallow[2], f.width.max(0.1)],
            [(a[0] - f.drift[0] as f64) as f32, (a[1] - f.drift[1] as f64) as f32, f.wander.max(1e-3), f.foam],
            [f.chop, f.foam_width.max(0.1), f.scum_amount, f.scum_width.max(0.1)], [f.scum[0], f.scum[1], f.scum[2], 0.0]];
        for (i, p) in f.line.iter().take(MAX_FRONT).enumerate() {
            u.line[i / 2][i % 2 * 2] = (p[0] as f64 - a[0]) as f32;
            u.line[i / 2][i % 2 * 2 + 1] = (p[1] as f64 - a[1]) as f32;
        }
    }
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
pub(crate) fn ripples() -> Image {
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
/// Net of foam in a tile that repeats: threads between cells of two sizes, thick where many meet. Each texel holds its rank (0..1), so the
/// texels above 1 - c are just the share c of the tile
pub(crate) fn net() -> Image {
    const N: usize = 512;
    let mut seed = 0x9e37_79b9u32;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; seed as f32 / u32::MAX as f32 };
    let tau = std::f32::consts::TAU;
    let sin: Vec<f32> = (0..N).map(|i| (tau * i as f32 / N as f32).sin()).collect();
    // Soft noise of standard deviation 1 from waves that fit the tile
    let mut noise = |lo: f32, hi: f32, count: usize| {
        let w: Vec<_> = (0..count).map(|_| {
            let (n, a) = (lo * (hi / lo).powf(rnd()), tau * rnd());
            ((n * a.cos()).round() as i32, (n * a.sin()).round() as i32, (rnd() * N as f32) as i32, n.powf(-0.5))
        }).filter(|w| w.0 != 0 || w.1 != 0).collect();
        let scale = (2.0 / w.iter().map(|w| w.3 * w.3).sum::<f32>()).sqrt();
        (0..N * N).map(|q| scale * w.iter().map(|w| w.3 * sin[(w.0 * (q % N) as i32 + w.1 * (q / N) as i32 + w.2).rem_euclid(N as i32) as usize]).sum::<f32>()).collect::<Vec<f32>>()
    };
    let (bx, by, fx, fy) = (noise(1.5, 7.0, 16), noise(1.5, 7.0, 16), noise(8.0, 24.0, 16), noise(8.0, 24.0, 16));
    let (soft, fine) = (noise(2.0, 8.0, 20), noise(14.0, 60.0, 24));
    // Distance from the border between two cells (n x n of them, not all of one size), its lines bent by the noise
    let mut cells = |n: usize, bend: f32, stir: f32, uneven: f32| {
        let c: Vec<[f32; 3]> = (0..n * n).map(|i| [(i % n) as f32 + rnd(), (i / n) as f32 + rnd(), uneven * rnd()]).collect();
        (0..N * N).map(|q| {
            let x = ((q % N) as f32 / N as f32 + bend * bx[q] + stir * fx[q]) * n as f32;
            let y = ((q / N) as f32 / N as f32 + bend * by[q] + stir * fy[q]) * n as f32;
            let (i, j) = (x.floor() as i32, y.floor() as i32);
            let (mut a, mut b) = (9.0f32, 9.0f32);
            for v in -2..=2 { for u in -2..=2 {
                let (ci, cj) = (i + u, j + v);
                let k = c[cj.rem_euclid(n as i32) as usize * n + ci.rem_euclid(n as i32) as usize];
                let (dx, dy) = (x - k[0] - (ci - ci.rem_euclid(n as i32)) as f32, y - k[1] - (cj - cj.rem_euclid(n as i32)) as f32);
                let d = (dx * dx + dy * dy).sqrt() + k[2];
                if d < a { b = a; a = d; } else if d < b { b = d; }
            } }
            b - a
        }).collect::<Vec<f32>>()
    };
    let (big, small) = (cells(6, 0.028, 0.007, 0.7), cells(15, 0.022, 0.006, 0.6));
    let v: Vec<f32> = (0..N * N).map(|q| (-3.2 * big[q]).exp().max(0.72 * (-2.6 * small[q]).exp()) + 0.17 * soft[q] + 0.06 * fine[q]).collect();
    let mut order: Vec<u32> = (0..(N * N) as u32).collect();
    order.sort_unstable_by(|a, b| v[*a as usize].total_cmp(&v[*b as usize]));
    let mut rgba = vec![255u8; N * N * 4];
    for (rank, q) in order.into_iter().enumerate() { let r = (rank * 256 / (N * N)) as u8; rgba[q as usize * 4..q as usize * 4 + 3].fill(r); }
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
    #[test]
    fn limit_values() {
        for (f, r, want) in [(1.0, 0.5, 0.5), (1.0, 1.0, 0.875), (2.0, 2.0, 1.75), (0.8, 1.0, 0.775), (1.0, 1.5, 1.0), (0.0, 0.1, 0.0)] {
            assert!((bounded(f, r) - want).abs() < 1e-6, "{f} {r}: {}", bounded(f, r));
        }
    }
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
    /// Whatever part of the net the shader asks for, it gets just that share of the tile; and the tile fits itself
    #[test]
    fn net_tile() {
        let t = net();
        let (w, n) = (t.w as usize, (t.w * t.h) as f32);
        let v: Vec<f32> = t.rgba.chunks_exact(4).map(|p| (p[0] as f32 + 0.5) / 256.0).collect();
        for share in [0.05, 0.25, 0.5, 0.9] {
            let got = v.iter().filter(|v| **v > 1.0 - share).count() as f32 / n;
            assert!((got - share).abs() < 0.005, "{share}: {got}");
        }
        let step = |a: usize, b: usize| (0..w).map(|y| (v[y * w + a] - v[y * w + b]).abs()).sum::<f32>() / w as f32;
        let inside = (0..w - 1).map(|x| step(x, x + 1)).sum::<f32>() / (w - 1) as f32;
        assert!(step(w - 1, 0) < 1.6 * inside, "seam {} inside {inside}", step(w - 1, 0));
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
