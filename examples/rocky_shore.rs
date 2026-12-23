//! Waves striking rocks: a cliff, stacks standing in the sea and boulders at their feet. Each crest that hits throws up white water, and the
//! backwash carries it out again as foam (`Sea::rocks`, whose grid `SeaRocks::from_ground` makes from the height of the ground).
//! The spray in the air is GPU particles, set off where the waves drawn rise against the rock.
//!   cargo run --release --example rocky_shore
//!   cargo run --release --example rocky_shore -- --shot rocky_shore.png [--view stacks|cliff|boulders|above|drone] [--water ocean|brackish|bloom|fresh] [--no-rocks]
//! `--water`: salt and organic matter set how much foam there is and how long it lasts (`Sea::salinity`, `Sea::organic`)
mod common;
use common::*;
use glam::{Mat4, Vec3};
use std::sync::Arc;
use trilit::particles::{Forces, Look, ParticlesId, Spawn};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};
use trilit::sea::{Sea, SeaRocks, SeaWave};

/// (x, y, radius, height above the sea)
const STACKS: [[f32; 4]; 4] = [[24.0, -14.0, 6.0, 13.0], [38.0, 6.0, 4.0, 8.0], [15.0, 30.0, 5.0, 6.5], [47.0, -31.0, 2.8, 3.4]];
fn boulders() -> Vec<[f32; 4]> {
    let mut g = Rng::new(11);
    // Lower than wide: half their height above the water at most
    (0..60).map(|_| { let y = g.range(-90.0, 90.0); let f = g.f(); let r = 0.7 + 2.2 * f * f; [coast(y) + g.range(0.5, 12.0), y, r, r * g.range(-0.15, 0.55)] }).collect()
}
/// Where the cliff meets the water
fn coast(y: f32) -> f32 { -12.0 + 22.0 * (noise(3.3, y / 34.0) - 0.5) + 8.0 * (noise(9.1, y / 11.0) - 0.5) }
fn seabed(x: f32, y: f32) -> f32 { -1.8 - 0.09 * (x - coast(y)).max(0.0) + 0.9 * (fbm(x / 9.0, y / 9.0) - 0.5) }
/// How far the rock at `p` stands out: layers of harder and softer stone, cut by upright joints into blocks
fn relief(p: Vec3) -> f32 {
    let tilt = p.z + 0.12 * p.y + 0.05 * p.x + 1.1 * noise(p.x / 9.0, p.y / 9.0);
    let layer = |f: f32, seed: f32| { let v = tilt * f; let (i, t) = (v.floor(), v.fract()); let (a, b) = (noise(i * 7.3, seed), noise(i * 7.3 + 7.3, seed)); a + (b - a) * smooth(0.75, 1.0, t) };
    // Each layer has joints of its own
    let bed = (tilt * 0.8).floor();
    let joint = noise((p.x + p.y) * 0.55 + bed * 13.7, (p.x - p.y) * 0.55 + bed * 5.1);
    0.9 * (layer(0.8, 2.0) - 0.5) + 0.45 * (layer(2.3, 5.0) - 0.5) + 0.8 * (smooth(0.35, 0.6, joint) - 0.5) + 0.35 * (fbm(p.x + p.z, p.y - p.z) - 0.5)
}
/// The cliff at height z along the coast: it leans back and steps back in ledges
fn cliff(y: f32, z: f32) -> Vec3 {
    let top = 13.0 + 5.0 * (noise(1.7, y / 26.0) - 0.5);
    let k = z / top;
    let x = coast(y) - 0.22 * z.max(0.0) - 2.6 * smooth(0.30, 0.36, k) - 2.2 * smooth(0.63, 0.68, k);
    let p = Vec3::new(x, y, z);
    p + Vec3::X * 1.5 * relief(p)
}
/// A rock seen from its middle in the direction (heading, height share -1..1)
fn stone(s: &[f32; 4], a: f32, v: f32, stack: bool) -> Vec3 {
    let (sn, cs) = a.sin_cos();
    let lobe = 1.0 + 0.5 * (noise(cs * 1.7 + s[0] + 50.0, sn * 1.7 + s[1] + 90.0) - 0.5);
    if stack {
        // Upright, a little narrower on top and at the waterline, where the waves gnaw at it
        let z = -7.0 + (v * 0.5 + 0.5).min(0.92) / 0.92 * (s[3] + 7.0);
        let inward = ((v * 0.5 + 0.5 - 0.92) / 0.08).clamp(0.0, 1.0);
        let r = s[2] * lobe * (1.05 - 0.02 * z.max(0.0)) * (1.0 - 0.10 * (-((z - 0.6) / 1.1).powi(2)).exp()) * (1.0 - inward);
        let p = Vec3::new(s[0] + cs * r, s[1] + sn * r, z);
        return p + Vec3::new(cs, sn, 0.0) * (1.0 - inward) * 1.3 * relief(p) + Vec3::Z * inward.min(1.0) * 1.2 * (fbm(p.x / 2.0, p.y / 2.0) - 0.3);
    }
    let up = v * std::f32::consts::FRAC_PI_2;
    let d = Vec3::new(cs * up.cos(), sn * up.cos(), 0.75 * up.sin());
    let q = d * 1.4 + Vec3::new(s[0] * 3.0, s[1] * 3.0, 0.0);
    // Flat faces and rounded edges
    let r = s[2] * (0.78 + 0.5 * noise(q.x + q.z, q.y - 0.7 * q.z) + 0.16 * noise(3.1 * q.x + q.z, 3.1 * q.y + 2.0 * q.z));
    Vec3::new(s[0], s[1], s[3] - 0.35 * s[2]) + d * r
}
/// Height of the ground with the rocks as the waves meet them: right at the waterline, elsewhere only roughly
fn ground(x: f32, y: f32, stones: &[[f32; 4]]) -> f32 {
    let mut out = x - cliff(y, 0.0).x;
    for (k, s) in STACKS.iter().chain(stones).enumerate() {
        let (dx, dy) = (x - s[0], y - s[1]);
        let r = dx.hypot(dy);
        if r > 2.0 * s[2] + 2.0 { continue; }
        // Its outline at the water: of a boulder the widest ring above it
        let a = dy.atan2(dx);
        let edge = if k < STACKS.len() { let p = stone(s, a, 7.0 / (s[3] + 7.0) * 0.92 * 2.0 - 1.0, true); (p.x - s[0]).hypot(p.y - s[1]) } else {
            (0..12).map(|i| stone(s, a, i as f32 / 12.0 - 0.4, false)).filter(|p| p.z >= 0.0).map(|p| (p.x - s[0]).hypot(p.y - s[1])).fold(0.0, f32::max) };
        if edge > 0.0 { out = out.min(r - edge); }
    }
    (-3.0 * out).clamp(seabed(x, y), 4.0)
}
/// Part of a sheet of `w` x `h` points: smooth normals, colours of wet and dry rock
fn rock_part(name: &str, w: usize, pos: Vec<Vec3>, closed: bool) -> Part {
    let h = pos.len() / w;
    let mut v = vec![];
    for (q, p) in pos.iter().enumerate() {
        let (i, j) = (q % w, q / w);
        let (i0, i1) = if closed { (if i == 0 { w - 2 } else { i - 1 }, if i + 1 == w { 1 } else { i + 1 }) } else { (i.saturating_sub(1), (i + 1).min(w - 1)) };
        let n = (pos[j * w + i1] - pos[j * w + i0]).cross(pos[(j + 1).min(h - 1) * w + i] - pos[j.saturating_sub(1) * w + i]).normalize_or(Vec3::Z);
        let tilt = p.z + 0.12 * p.y + 0.05 * p.x + 1.1 * noise(p.x / 9.0, p.y / 9.0);
        // Darker in the hollows, a warm and a grey kind of layer
        let mut c = Vec3::new(0.27, 0.225, 0.175).lerp(Vec3::new(0.20, 0.195, 0.185), noise((tilt * 0.8).floor() * 7.3, 2.0));
        c *= 0.62 + 0.55 * (relief(*p) + 0.6).clamp(0.0, 1.3) + 0.5 * (fbm(p.x * 0.9 + p.z, p.y * 0.9 - p.z) - 0.5);
        c = c.lerp(Vec3::new(0.075, 0.105, 0.035), smooth(0.68, 0.88, n.z) * smooth(6.0, 9.0, p.z + 3.0 * (noise(p.x / 3.0, p.y / 3.0) - 0.5)));
        // Wet and overgrown as high as the waves reach
        let wet = 1.0 - smooth(0.6, 2.3, p.z + 1.6 * (fbm(p.x / 2.3, p.y / 2.3) - 0.5));
        c = c.lerp(c * Vec3::new(0.34, 0.36, 0.30), wet);
        v.push(Vertex { pos: (*p).into(), nrm: n.into(), uv: [0.0; 2], col: [c.x, c.y, c.z, 1.0], ext: [0.0; 4] });
    }
    let mut idx = vec![];
    for j in 0..h - 1 { for i in 0..w - 1 { let a = (j * w + i) as u32; let b = a + w as u32; idx.extend([a, a + 1, b + 1, a, b + 1, b]); } }
    Part::new(name, v, idx, Material { base: [1.0; 4], ..Default::default() }, vec![Mat4::IDENTITY])
}
fn waves(t: f64, out: &mut Vec<SeaWave>) {
    let mut g = Rng::new(5);
    out.clear();
    for i in 0..20 {
        let f = i as f64 / 19.0;
        let omega = std::f64::consts::TAU / (8.5 * (1.5f64 / 8.5).powf(f));
        let k = omega * omega / 9.81;
        let a = std::f64::consts::PI - 0.2 + g.range(-1.0, 1.0) as f64 * (0.3 + 0.5 * f);
        out.push(SeaWave::at([a.cos(), a.sin()], k, omega, ((0.032 + 0.02 * f) / k).min(0.30), g.range(0.0, 6.28) as f64, t, [0.0; 2]));
    }
}
/// A place at the foot of a rock where spray can fly: position, the way out to sea, height of the water a moment ago
struct Foot { at: [f32; 2], out: [f32; 2], was: f32, rest: f32 }

struct Rocky { sea: Sea, view: String, plain: bool, stones: Vec<[f32; 4]>, feet: Vec<Foot>, drops: Option<ParticlesId>, mist: Option<ParticlesId>, rng: Rng, last: f32, buf: [Vec<Spawn>; 2] }

impl Demo for Rocky {
    fn options(&self) -> Options { let mut o = Options { vsync: true, ..Options::default() }; o.tune.post.tone_map = trilit::render::ToneMap::Aces; o.tune.post.exposure = 0.95; o }
    fn scene(&mut self) -> Scene {
        self.stones = boulders();
        let mut sc = Scene::default();
        // Seabed, cliff with the land behind its edge, stacks and boulders
        let sheet = |w: usize, h: usize, f: &dyn Fn(f32, f32) -> Vec3| (0..w * h).map(|q| f((q % w) as f32 / (w - 1) as f32, (q / w) as f32 / (h - 1) as f32)).collect::<Vec<_>>();
        sc.parts.push(rock_part("seabed", 401, sheet(401, 641, &|a, b| { let (x, y) = (-40.0 + 200.0 * a, -160.0 + 320.0 * b); Vec3::new(x, y, seabed(x, y)) }), false));
        sc.parts.push(rock_part("cliff", 1281, sheet(1281, 131, &|a, b| {
            let y = -160.0 + 320.0 * a;
            let edge = 13.0 + 5.0 * (noise(1.7, y / 26.0) - 0.5);
            if b < 0.86 { cliff(y, -4.0 + b / 0.86 * (edge + 4.0)) } else { let back = ((b - 0.86) / 0.14).powi(2) * 90.0; let e = cliff(y, edge); e + Vec3::new(-back, 0.0, 0.05 * back + (back * 0.6).min(1.0) * 1.2 * (fbm((e.x - back) / 6.0, y / 6.0) - 0.4)) }
        }), false));
        let tau = std::f32::consts::TAU;
        for (k, s) in STACKS.iter().chain(&self.stones).enumerate() {
            let stack = k < STACKS.len();
            let (w, h) = if stack { (181, 111) } else { (49, 25) };
            sc.parts.push(rock_part("stone", w, sheet(w, h, &|a, b| stone(s, a * tau, 2.0 * b - 1.0, stack)), true));
        }
        let rocks = SeaRocks::from_ground([-60.0, -110.0], 1.0, 200, 220, 0.0, 0.5, |x, y| ground(x, y, &self.stones));
        // Spray flies where the rock is a step away, everywhere along the waterline
        for j in 0..220 { for i in 0..200 {
            let (x, y) = (-60.0 + i as f32, -110.0 + j as f32);
            let d = rocks.distance(x, y);
            if (0.1..0.9).contains(&d) {
                let g = [rocks.distance(x + 1.0, y) - rocks.distance(x - 1.0, y), rocks.distance(x, y + 1.0) - rocks.distance(x, y - 1.0)];
                let l = g[0].hypot(g[1]).max(1e-3);
                // Only the sides the waves come to
                if g[0] / l > 0.2 { self.feet.push(Foot { at: [x, y], out: [g[0] / l, g[1] / l], was: 0.0, rest: 0.0 }); }
            }
        } }
        if !self.plain { self.sea.rocks = Some(Arc::new(rocks)); }
        let d = Vec3::new(0.35, -0.75, 0.55).normalize();
        sc.env = Some(Env { sun_dir: d.into(), sun: [3.5, 3.15, 2.7], ..Env::default() });
        sc
    }
    fn setup(&mut self, r: &mut Renderer) {
        r.set_scene_copy(true);
        let fly = |drag: f32| Forces { drag, wind: [-3.0, 0.5, 0.0], ..Forces::default() };
        self.drops = Some(r.add_particles(65536, Look { size: [0.045, 0.02], color: [[0.95, 0.97, 1.0, 0.95], [0.95, 0.97, 1.0, 0.4]], stretch: 0.03, ..Look::default() }, fly(0.35)));
        self.mist = Some(r.add_particles(16384, Look { size: [0.3, 2.2], color: [[0.93, 0.95, 0.98, 0.13], [0.93, 0.95, 0.98, 0.0]], soft: 0.4, ..Look::default() }, fly(1.1)));
    }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        r.water = [t, 9.0, 2.0];
        waves(t as f64, &mut self.sea.waves);
        r.set_sea(Some(&self.sea));
        let dt = (t - self.last).clamp(0.0, 0.1);
        self.last = t;
        r.advance_particles(dt);
        for b in &mut self.buf { b.clear(); }
        for f in &mut self.feet {
            let h = self.sea.height(f.at[0], f.at[1]);
            let rise = if dt > 0.0 { (h - f.was) / dt } else { 0.0 };
            f.was = h;
            f.rest -= dt;
            // A crest running up the rock fast enough: throw it into the air, once
            if h > 0.15 && rise > 0.45 && f.rest <= 0.0 && dt > 0.0 {
                f.rest = 1.5;
                let hard = ((rise - 0.4) * 0.8).min(1.6) * self.rng.range(0.5, 1.2);
                for k in 0..90 {
                    let side = self.rng.range(-1.4, 1.4);
                    let away = self.rng.range(0.2, 1.9);
                    let up = (2.6 + 4.6 * self.rng.f().powi(2)) * hard;
                    let s = Spawn { pos: [f.at[0] - 0.5 * f.out[1] * side, f.at[1] + 0.5 * f.out[0] * side, h], vel: [f.out[0] * away - f.out[1] * side, f.out[1] * away + f.out[0] * side, up], life: 0.9 + 0.16 * up, size: self.rng.range(0.4, 1.6) };
                    self.buf[(k % 3 == 0) as usize].push(s);
                }
            }
        }
        if let (Some(d), Some(m)) = (self.drops, self.mist) { r.emit_particles(d, &self.buf[0]); r.emit_particles(m, &self.buf[1]); }
        let sway = (t * 0.2).sin();
        match self.view.as_str() {
            "cliff" => camera(r, Vec3::new(14.0, -44.0 + sway, 4.5), Vec3::new(-10.0, -66.0, 1.5), 60.0),
            "boulders" => camera(r, Vec3::new(4.0, 52.0 + sway, 3.2), Vec3::new(-6.0, 66.0, 0.0), 60.0),
            "above" => camera(r, Vec3::new(12.0, 0.0, 62.0), Vec3::new(13.0, 0.5, 0.0), 65.0),
            // A low pass along the shore
            "drone" => { let y = -80.0 + (t * 9.0) % 150.0; camera(r, Vec3::new(52.0, y, 11.0), Vec3::new(14.0, y + 26.0, 1.0), 75.0) }
            _ => camera(r, Vec3::new(56.0 + sway, -52.0, 9.0), Vec3::new(24.0, -9.0, 2.0), 55.0),
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let view = std::env::args().skip_while(|a| a != "--view").nth(1).unwrap_or_default();
    let water = std::env::args().skip_while(|a| a != "--water").nth(1).unwrap_or_default();
    let (salinity, organic) = match water.as_str() { "brackish" => (18.0, 0.6), "bloom" => (33.0, 1.0), "fresh" => (0.0, 0.1), _ => (35.0, 0.44) };
    let sea = Sea { whitecaps: 0.008, turbidity: 0.25, salinity, organic, ..Default::default() };
    run("trilit: rocky_shore", Rocky { sea, view, plain: std::env::args().any(|a| a == "--no-rocks"), stones: vec![], feet: vec![], drops: None, mist: None, rng: Rng::new(3), last: 0.0, buf: Default::default() })
}
