//! Dynamic point and spot lights at dusk (`Renderer::set_lights`): six coloured lamps circle a yard of
//! columns and a flashlight sweeps across it. Lights are set every frame; small glowing balls mark the lamps.
//!   cargo run --release --example lights
//!   cargo run --release --example lights -- --shot lights.png
mod common;
use common::*;
use glam::{Mat4, Quat, Vec3};
use trilit::render::{Renderer, View};
use trilit::scene::{Env, Light, Material, Part, Scene, Spot};
use trilit::world::PartId;

const LAMPS: usize = 6;
const COLS: [[f32; 3]; LAMPS] = [[1.0, 0.45, 0.2], [0.3, 0.6, 1.0], [0.4, 1.0, 0.5], [1.0, 0.3, 0.6], [1.0, 0.85, 0.5], [0.6, 0.4, 1.0]];

struct Lights { marks: Option<PartId>, lights: Vec<Light>, mats: Vec<Mat4> }

fn dusk() -> Env {
    let d = Vec3::new(-0.6, 0.7, 0.05).normalize();
    Env { sun_dir: d.into(), sun: [0.08, 0.05, 0.04], hemi_sky: [0.03, 0.04, 0.08], hemi_ground: [0.01, 0.01, 0.012], shadow: false,
        zenith: [0.01, 0.015, 0.04], horizon: [0.08, 0.06, 0.08], sun_disc: [0.5, 0.3, 0.2], ..Env::default() }
}

impl Demo for Lights {
    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default();
        sc.env = Some(dusk());
        let (pv, pi) = plane(1);
        sc.parts.push(Part::new("ground", pv, pi, Material { base: rgb(0x8c8a84), ..Default::default() }, vec![Mat4::from_scale(Vec3::new(200.0, 200.0, 1.0))]));
        let (cv, ci) = cube();
        let mut cols = vec![];
        for y in -3..=3 { for x in -3..=3 {
            if (x + y) % 2 != 0 { continue; }
            cols.push(Mat4::from_scale_rotation_translation(Vec3::new(0.8, 0.8, 4.0), Quat::IDENTITY, Vec3::new(x as f32 * 4.0, y as f32 * 4.0, 2.0)));
        } }
        sc.parts.push(Part::new("columns", cv.clone(), ci.clone(), Material { base: rgb(0xd6d0c4), ..Default::default() }, cols));
        sc.parts.push(Part::new("wall", cv, ci, Material { base: rgb(0xb8b2a8), ..Default::default() }, vec![Mat4::from_scale_rotation_translation(Vec3::new(30.0, 0.5, 6.0), Quat::IDENTITY, Vec3::new(0.0, 16.0, 3.0))]));
        let (sv, si) = sphere(16);
        sc.parts.push(Part::new("ball", sv.clone(), si.clone(), Material { base: rgb(0xe8e4dc), ..Default::default() }, vec![Mat4::from_scale_rotation_translation(Vec3::splat(2.0), Quat::IDENTITY, Vec3::new(2.0, -2.0, 1.0))]));
        // Lamp markers: unlit, coloured per instance, moved every frame.
        let mut m = Part::new("marks", sv, si, Material { base: [1.0; 4], unlit: true, ..Default::default() }, vec![Mat4::IDENTITY; LAMPS]);
        m.icol = Some(COLS.to_vec());
        sc.parts.push(m);
        sc
    }
    fn setup(&mut self, r: &mut Renderer) { self.marks = r.part("marks"); }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        self.lights.clear(); self.mats.clear();
        for (k, c) in COLS.iter().enumerate() {
            let a = t * 0.4 + k as f32 * std::f32::consts::TAU / LAMPS as f32;
            let rad = 6.0 + 3.0 * (t * 0.3 + k as f32).sin();
            let p = Vec3::new(a.cos() * rad, a.sin() * rad, 1.2 + 0.6 * (t + k as f32).sin());
            self.lights.push(Light { pos: p.into(), color: *c, intensity: 12.0, range: 14.0, spot: None, shadow: false });
            self.mats.push(Mat4::from_scale_rotation_translation(Vec3::splat(0.25), Quat::IDENTITY, p));
        }
        // Flashlight held at head height on the near side, sweeping left and right.
        let sweep = (t * 0.5).sin() * 0.7;
        let dir = Vec3::new(sweep.sin(), sweep.cos(), -0.25);
        self.lights.push(Light { pos: [0.0, -14.0, 1.7], color: [1.0, 0.95, 0.85], intensity: 400.0, range: 45.0, spot: Some(Spot { dir: dir.into(), inner: 0.12, outer: 0.28 }), shadow: true });
        r.set_lights(&self.lights);
        if let Some(id) = self.marks { r.update_instances(id, 0, &self.mats); }
        camera(r, Vec3::new(-9.0, -22.0, 9.0), Vec3::new(1.0, 2.0, 0.5), 55.0)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> { run("trilit: lights", Lights { marks: None, lights: vec![], mats: vec![] }) }
