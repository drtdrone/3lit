//! Water and grass. A lake (water kind 1: wind ripples, sun glints, depth-tinted body) and a river
//! (kind 2: flowing ripples and foam streaks) use material mode 5; per-vertex colour carries the
//! water depth (x), flow velocity (y, z) and foam (w). The lawn near the camera is drawn by the
//! renderer's grass layer from one small clump mesh (`Renderer::set_grass`). Wind and time for
//! both come from `Renderer::water`.
//!   cargo run --release --example water_grass
//!   cargo run --release --example water_grass -- --shot water_grass.png
mod common;
use common::*;
use glam::{Mat4, Vec3};
use trilit::render::{Renderer, View};
use trilit::scene::{Env, GrassField, GrassMask, Material, Part, Scene, Vertex};

struct WaterGrass;

/// Water surface: a grid at height z with depth growing from the edges inwards, and optional flow.
fn water(size: (f32, f32), n: u32, at: Vec3, max_depth: f32, flow: [f32; 2]) -> (Vec<Vertex>, Vec<u32>) {
    let (mut v, i) = plane(n);
    for p in &mut v {
        let (u, w) = (p.uv[0], p.uv[1]);
        let edge = (u.min(1.0 - u).min(w.min(1.0 - w)) * 4.0).min(1.0); // 0 at the shore
        p.pos = [at.x + p.pos[0] * size.0, at.y + p.pos[1] * size.1, at.z];
        p.col = [max_depth * edge * edge, flow[0], flow[1], (1.0 - edge) * 0.5];
    }
    (v, i)
}

/// One grass clump: 9 blades, each a thin triangle. Positions are in the grass layer's own axes
/// (x, y up, z); `tb` = (position along the blade, keep order, phase, flutter).
fn clump() -> (Vec<f32>, Vec<u32>) {
    let mut rng = Rng::new(17);
    let (mut v, mut i) = (vec![], vec![]);
    for b in 0..9u32 {
        let (x, z) = (rng.range(-0.05, 0.05), rng.range(-0.05, 0.05));
        let a = rng.f() * std::f32::consts::TAU;
        let (dx, dz) = (a.cos() * 0.012, a.sin() * 0.012);
        let (nx, nz) = (-a.sin(), a.cos());
        let order = b as f32 / 9.0;
        let (ph, hgt) = (rng.f(), rng.range(1.5, 2.4));
        let dry = if rng.f() < 0.15 { 0.6 } else { 0.0 };
        for (px, py, pz, t) in [(x - dx, 0.0, z - dz, 0.0), (x + dx, 0.0, z + dz, 0.0), (x, hgt, z, 1.0)] {
            v.extend([px, py, pz, nx, 0.3, nz, t, order, ph, 0.5, 1.0, 1.0, 1.0, dry]);
        }
        i.extend([b * 3, b * 3 + 1, b * 3 + 2]);
    }
    (v, i)
}

impl Demo for WaterGrass {
    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default();
        let (pv, pi) = plane(1);
        sc.parts.push(Part::new("ground", pv, pi, Material { base: rgb(0x55663a), ..Default::default() }, vec![Mat4::from_scale(Vec3::new(3000.0, 3000.0, 1.0))]));
        // Water sits a little above the ground plane so the depth tint shows; the shore fades out.
        let lake_mat = Material { base: rgb(0x3f5e52), blend: true, double: true, mode: 5, swap: [1.0, 0.0], imp: [0.45, 0.5, 0.38, 0.7], layer: 1, ..Default::default() };
        let (lv, li) = water((180.0, 100.0), 64, Vec3::new(30.0, 50.0, 0.05), 6.0, [0.0, 0.0]);
        sc.parts.push(Part::new("lake", lv, li, lake_mat.clone(), vec![Mat4::IDENTITY]));
        let river_mat = Material { swap: [2.0, 0.0], ..lake_mat };
        let (rv, ri) = water((12.0, 400.0), 48, Vec3::new(-20.0, 150.0, 0.05), 1.5, [0.0, 1.8]);
        sc.parts.push(Part::new("river", rv, ri, river_mat, vec![Mat4::IDENTITY]));
        // A low sun ahead of the camera, so the lake shows a path of sun glints.
        let d = Vec3::new(0.15, 1.0, 0.36).normalize();
        sc.env = Some(Env { sun_dir: d.into(), sun: [3.2, 2.8, 2.3], ..Env::default() });
        sc
    }
    fn setup(&mut self, r: &mut Renderer) {
        let (clump_verts, clump_idx) = clump();
        // No grass in the water: a 1 m mask where 1 = bare. The grass layer's ground axes are (x, -y).
        let (w, h, origin) = (200u32, 420u32, [-60.0f32, -370.0]);
        let inside = |x: f32, y: f32, c: (f32, f32), half: (f32, f32)| (x - c.0).abs() < half.0 - 1.5 && (y - c.1).abs() < half.1 - 1.5;
        let data = (0..h).flat_map(|j| (0..w).map(move |i| (i, j))).map(|(i, j)| {
            let (x, y) = (origin[0] + i as f32 + 0.5, -(origin[1] + j as f32 + 0.5));
            if inside(x, y, (30.0, 50.0), (90.0, 50.0)) || inside(x, y, (-20.0, 150.0), (6.0, 200.0)) { 255 } else { 0 }
        }).collect();
        let mask = GrassMask { data, w, h, origin, size: [w as f32, h as f32] };
        r.set_grass(Some(&GrassField { clump_verts, clump_idx, ground: 0.0, mask: Some(mask), strip: None, height: None, mesh: None }));
    }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        r.water = [t, 3.0, 1.5]; // time [s], wind east and north [m/s]
        let eye = Vec3::new(-6.0 + (t * 0.1).sin() * 3.0, -7.0, 1.4);
        camera(r, eye, Vec3::new(10.0, 45.0, -3.0), 60.0)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> { run("trilit: water_grass", WaterGrass) }
