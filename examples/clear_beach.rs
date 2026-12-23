//! White sand under clear water, and round granite boulders at the water's edge. Waves grow steep on the shallow, break and leave a net of foam
//! that drifts ashore (`Sea::trails`), stays on the sand for a moment (`Material::sand`) and is carried out again from the boulders
//! (`Sea::rocks`). The colour of the water comes from its depth alone (`Sea::absorb`), and no wave is higher than the depth carries (`Sea::field`).
//!   cargo run --release --example clear_beach
//!   cargo run --release --example clear_beach -- --shot clear_beach.png [--view shore|edge|above|drone]
mod common;
use common::*;
use glam::{Mat4, Vec3};
use std::sync::Arc;
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};
use trilit::sea::{Sea, SeaField, SeaRocks, SeaWave};

/// Waterline of a bay between two points of rock, at x for each y; the sea lies toward +x
fn line(y: f32) -> f32 {
    let a = y.abs().min(120.0);
    0.0055 * a * a * (1.0 - 0.35 * a / 120.0) + 45.0 * (1.0 - (-(y.abs() - a) / 60.0).exp()) - 14.0 + 4.0 * (noise(5.1, y / 30.0) - 0.5)
}
/// Share of green on the land behind the beach
fn green(x: f32, y: f32) -> f32 { smooth(30.0, 48.0, line(y) - x + 16.0 * (fbm(x / 14.0, y / 14.0) - 0.5)) }
/// Height of the sand: a beach, a trough behind a bar, then slowly deeper
fn sand(x: f32, y: f32) -> f32 {
    let d = x - line(y);
    let bar = 0.8 * (-((d - 46.0 - 9.0 * (noise(y / 40.0, 8.0) - 0.5)) / 11.0).powi(2)).exp();
    let z = if d > 0.0 { -0.055 * d - 0.00012 * d * d + bar } else { (-0.085 * d).min(2.6 + 0.012 * -d) + 26.0 * smooth(35.0, 260.0, -d) * (0.35 + 1.3 * fbm(x / 90.0, y / 90.0)) };
    (z + 0.35 * (fbm(x / 17.0, y / 17.0) - 0.5) * smooth(4.0, 40.0, d.abs())).max(-22.0)
}
/// (x, y, radius, middle above the sand)
fn boulders() -> Vec<[f32; 4]> {
    let mut g = Rng::new(23);
    let mut v = vec![];
    // Heaps at both ends of the bay and a few alone in the water
    for (cy, n, wide) in [(-62.0f32, 30, 15.0f32), (66.0, 26, 14.0), (4.0, 5, 24.0)] {
        for _ in 0..n {
            let y = cy + g.range(-1.0, 1.0) * wide;
            let r = 0.8 + 3.6 * g.f().powi(2) * if n > 10 { 1.0 } else { 0.55 };
            v.push([line(y) + g.range(-9.0, 26.0) * if n > 10 { 1.0 } else { 0.7 }, y, r, r * g.range(0.15, 0.6)]);
        }
    }
    v
}
fn boulder(s: &[f32; 4], a: f32, up: f32) -> Vec3 {
    let d = Vec3::new(a.cos() * up.cos(), a.sin() * up.cos(), 0.85 * up.sin());
    let q = d * 1.2 + Vec3::new(s[0] * 3.0, s[1] * 3.0, 0.0);
    // Worn round, with a few wide faces and runnels down the sides
    let r = s[2] * (0.72 + 0.55 * noise(q.x + 0.6 * q.z, q.y - 0.6 * q.z) - 0.05 * smooth(0.55, 0.8, noise(a * 3.0 + s[0], s[1])) * up.cos());
    Vec3::new(s[0], s[1], sand(s[0], s[1]) + s[3]) + d * r
}
/// Height of the ground with the boulders as the waves meet them
fn ground(x: f32, y: f32, stones: &[[f32; 4]]) -> f32 {
    let z = sand(x, y);
    let mut top = z;
    for s in stones {
        let (dx, dy) = (x - s[0], y - s[1]);
        let r = dx.hypot(dy);
        if r > 1.6 * s[2] + 1.0 { continue; }
        let a = dy.atan2(dx);
        let edge = (0..16).map(|i| boulder(s, a, (i as f32 / 15.0 - 0.45) * 2.2)).filter(|p| p.z >= 0.0).map(|p| (p.x - s[0]).hypot(p.y - s[1])).fold(0.0, f32::max);
        if edge > 0.0 { top = top.max((3.0 * (edge - r)).clamp(z, 3.0)); }
    }
    top
}
fn waves(t: f64, out: &mut Vec<SeaWave>) {
    let mut g = Rng::new(9);
    out.clear();
    // A long low swell and the ripples of a light wind
    for i in 0..18 {
        let f = i as f64 / 17.0;
        let omega = std::f64::consts::TAU / (7.5 * (1.3f64 / 7.5).powf(f));
        let k = omega * omega / 9.81;
        let a = std::f64::consts::PI + 0.12 + g.range(-1.0, 1.0) as f64 * (0.16 + 0.6 * f);
        out.push(SeaWave::at([a.cos(), a.sin()], k, omega, (0.022 / k).min(0.17), g.range(0.0, 6.28) as f64, t, [0.0; 2]));
    }
}

struct Beach { sea: Sea, view: String }

impl Demo for Beach {
    fn options(&self) -> Options { let mut o = Options { vsync: true, ..Options::default() }; o.tune.post.tone_map = trilit::render::ToneMap::Aces; o.tune.post.exposure = 0.85; o }
    fn scene(&mut self) -> Scene {
        let stones = boulders();
        let mut sc = Scene::default();
        let (w, h, cell) = (601usize, 521usize, 0.5f32);
        let grid = |origin: [f32; 2], cell: f32, w: usize, h: usize, outer: bool| {
            let v: Vec<Vertex> = (0..w * h).map(|q| {
                let (x, y) = (origin[0] + (q % w) as f32 * cell, origin[1] + (q / w) as f32 * cell);
                let n = Vec3::new(sand(x - 0.4, y) - sand(x + 0.4, y), sand(x, y - 0.4) - sand(x, y + 0.4), 0.8).normalize();
                let g = green(x, y);
                let c = Vec3::new(0.72, 0.65, 0.53).lerp(Vec3::new(0.05, 0.095, 0.03) * (0.6 + 0.9 * fbm(x / 6.0, y / 6.0)), g);
                // The wide coarse sheet keeps below the fine one
                let under = outer && x > -88.0 && x < 208.0 && y.abs() < 128.0;
                Vertex { pos: [x, y, sand(x, y) - if under { 3.0 } else { 0.0 }], nrm: n.into(), uv: [0.0; 2], col: [c.x, c.y, c.z, 1.0], ext: [1.0 - g, 0.0, 0.0, 0.0] }
            }).collect();
            let mut idx = vec![];
            for j in 0..h - 1 { for i in 0..w - 1 { let a = (j * w + i) as u32; let b = a + w as u32; idx.extend([a, a + 1, b + 1, a, b + 1, b]); } }
            Part::new("sand", v, idx, Material { base: [1.0; 4], ground: true, sand: true, ..Default::default() }, vec![Mat4::IDENTITY])
        };
        sc.parts.push(grid([-90.0, -130.0], cell, w, h, false));
        sc.parts.push(grid([-700.0, -700.0], 8.0, 151, 176, true));
        for s in &stones {
            let (w, h) = (65usize, 33usize);
            let at = |i: usize, j: usize| boulder(s, i as f32 / (w - 1) as f32 * std::f32::consts::TAU, (j as f32 / (h - 1) as f32 - 0.5) * std::f32::consts::PI);
            let v: Vec<Vertex> = (0..w * h).map(|q| {
                let (i, j) = (q % w, q / w);
                let p = at(i, j);
                let n = (at((i + 1) % (w - 1), j) - at((i + w - 2) % (w - 1), j)).cross(at(i, (j + 1).min(h - 1)) - at(i, j.saturating_sub(1))).normalize_or(Vec3::Z * if j == 0 { -1.0 } else { 1.0 });
                // Pinkish granite, dark streaks where rain runs off, dark up to where the waves wet it
                let mut c = Vec3::new(0.40, 0.335, 0.285) * (0.75 + 0.5 * fbm(p.x * 1.1 + p.z, p.y * 1.1 - p.z));
                c *= 1.0 - 0.45 * smooth(0.5, 0.75, noise(i as f32 * 0.45 + s[0], s[1] + 0.05 * j as f32)) * smooth(0.1, 0.7, 1.0 - n.z.abs());
                let wet = 1.0 - smooth(0.35, 1.0, p.z + 0.7 * (fbm(p.x / 1.5, p.y / 1.5) - 0.5));
                c = c.lerp(c * Vec3::new(0.42, 0.42, 0.40), wet);
                Vertex { pos: p.into(), nrm: n.into(), uv: [0.0; 2], col: [c.x, c.y, c.z, 1.0], ext: [0.0; 4] }
            }).collect();
            let mut idx = vec![];
            for j in 0..h - 1 { for i in 0..w - 1 { let a = (j * w + i) as u32; let b = a + w as u32; idx.extend([a, a + 1, b + 1, a, b + 1, b]); } }
            sc.parts.push(Part::new("boulder", v, idx, Material { base: [1.0; 4], ..Default::default() }, vec![Mat4::IDENTITY]));
        }
        self.sea.rocks = Some(Arc::new(SeaRocks::from_ground([-60.0, -110.0], 1.0, 160, 220, 0.0, 0.5, |x, y| ground(x, y, &stones))));
        // About 0.6 of the depth is the highest sea it carries
        let (cols, rows) = (150u32, 131u32);
        let limit = (0..cols * rows).map(|q| (-0.6 * sand(-90.0 + (q % cols) as f32 * 2.0, -130.0 + (q / cols) as f32 * 2.0)).max(0.35)).collect();
        self.sea.field = Some(Arc::new(SeaField { origin: [-90.0, -130.0], cell: 2.0, cols, rows, height: vec![1.0; (cols * rows) as usize], limit }));
        let d = Vec3::new(0.30, -0.55, 0.78).normalize();
        sc.env = Some(Env { sun_dir: d.into(), sun: [3.7, 3.4, 3.0], ..Env::default() });
        sc
    }
    fn setup(&mut self, r: &mut Renderer) { r.set_scene_copy(true); }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        r.water = [t, 5.0, 2.0];
        waves(t as f64, &mut self.sea.waves);
        r.set_sea(Some(&self.sea));
        let sway = (t * 0.2).sin();
        match self.view.as_str() {
            "edge" => camera(r, Vec3::new(-14.0, 26.0 + sway, 1.8), Vec3::new(-9.0, 52.0, 0.3), 60.0),
            "above" => camera(r, Vec3::new(20.0, 0.0, 120.0), Vec3::new(21.0, 0.5, 0.0), 65.0),
            // Out over the shallows and back, low along the breakers
            "drone" => { let a = t * 0.22; camera(r, Vec3::new(26.0 + 12.0 * a.sin(), -70.0 * a.cos(), 7.0 + 3.0 * (0.7 * a).sin()), Vec3::new(2.0, -70.0 * a.cos() + 32.0 * a.sin().signum() * smooth(0.0, 0.25, a.sin().abs()), 0.0), 75.0) }
            _ => camera(r, Vec3::new(30.0 + sway, -30.0, 13.0), Vec3::new(4.0, 28.0, 0.0), 62.0),
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let view = std::env::args().skip_while(|a| a != "--view").nth(1).unwrap_or_default();
    // Clear water with little in it: the foam is soon gone
    let sea = Sea { whitecaps: 0.0005, turbidity: 0.04, absorb: Some([0.35, 0.05, 0.03]), organic: 0.35, ..Default::default() };
    run("trilit: clear_beach", Beach { sea, view })
}
