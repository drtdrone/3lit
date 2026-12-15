//! Many copies of one part: 20 000 cubes share one mesh and are moved every frame by rewriting
//! their instance matrices (`update_instances`). Per-instance colours come from `Part::icol`.
//! Frustum and small-object culling run on the CPU before drawing.
//!   cargo run --release --example instancing
//!   cargo run --release --example instancing -- --shot instancing.png
mod common;
use common::*;
use glam::{Mat4, Quat, Vec3};
use trilit::render::{Renderer, View};
use trilit::scene::{Material, Part, Scene};
use trilit::world::PartId;

const N: usize = 20_000;

struct Swarm { id: Option<PartId>, seeds: Vec<[f32; 4]>, mats: Vec<Mat4> }

impl Demo for Swarm {
    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default();
        let (pv, pi) = plane(1);
        sc.parts.push(Part::new("ground", pv, pi, Material { base: rgb(0x55604a), ..Default::default() }, vec![Mat4::from_scale(Vec3::new(2000.0, 2000.0, 1.0))]));
        let mut rng = Rng::new(11);
        self.seeds = (0..N).map(|_| [rng.range(8.0, 90.0), rng.f() * std::f32::consts::TAU, rng.range(2.0, 40.0), rng.range(0.2, 1.0)]).collect();
        let cols: Vec<[f32; 3]> = self.seeds.iter().map(|s| { let k = s[0] / 90.0; [1.0 - k * 0.7, 0.4 + k * 0.3, 0.2 + k * 0.8] }).collect();
        self.mats = vec![Mat4::IDENTITY; N];
        let (cv, ci) = cube();
        let mut p = Part::new("swarm", cv, ci, Material { base: [1.0; 4], ..Default::default() }, self.mats.clone());
        p.icol = Some(cols);
        sc.parts.push(p);
        sc
    }
    fn setup(&mut self, r: &mut Renderer) { self.id = r.part("swarm"); }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        // Each cube orbits the centre at its own radius, height and speed (no allocation per frame).
        for (m, s) in self.mats.iter_mut().zip(&self.seeds) {
            let a = s[1] + t * s[3] * 12.0 / s[0];
            let p = Vec3::new(a.cos() * s[0], a.sin() * s[0], s[2] + (t * s[3] + s[1]).sin() * 2.0);
            *m = Mat4::from_scale_rotation_translation(Vec3::splat(0.8), Quat::from_rotation_z(a * 3.0), p);
        }
        if let Some(id) = self.id { r.update_instances(id, 0, &self.mats); }
        orbit(r, Vec3::new(0.0, 0.0, 15.0), 130.0, 45.0, 60.0, t)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> { run("trilit: instancing", Swarm { id: None, seeds: vec![], mats: vec![] }) }
