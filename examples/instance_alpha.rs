//! Per-instance alpha (`update_instance_alpha`): instances of one part fade in and out on their own, without
//! extra parts. Front ring: blended discs (a spinning prop's motion disc), alpha multiplies. Back ring: alpha-cut
//! blades, alpha becomes a per-pixel dither. Each instance fades on its own phase; below half alpha an instance
//! stops casting shadows. Only alpha changes per frame (matrices stay as uploaded), and nothing is allocated per frame.
//! Front strip: thin white marks at 0.35 alpha, blended in linear space on the left and in display space (`Material::display`,
//! as WebGL / three.js blend) on the right; the display-space ones read fainter, matching the web build.
//!   cargo run --release --example instance_alpha
//!   cargo run --release --example instance_alpha -- --shot instance_alpha.png
mod common;
use common::*;
use glam::{Mat4, Quat, Vec3};
use trilit::render::{Renderer, View};
use trilit::scene::{Material, Part, Scene};
use trilit::world::PartId;

const N: usize = 8;

struct Fades { discs: Option<PartId>, blades: Option<PartId>, alpha: [f32; N] }

fn ring(r: f32, y: f32, s: Vec3) -> Vec<Mat4> {
    (0..N).map(|k| { let a = k as f32 / N as f32 * std::f32::consts::TAU; Mat4::from_scale_rotation_translation(s, Quat::from_rotation_z(a), Vec3::new(a.cos() * r, a.sin() * r * 0.5 + y, 1.6)) }).collect()
}

impl Demo for Fades {
    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default();
        let (pv, pi) = plane(1);
        sc.parts.push(Part::new("ground", pv, pi, Material { base: rgb(0x6a6f63), ..Default::default() }, vec![Mat4::from_scale(Vec3::new(400.0, 400.0, 1.0))]));
        let (sv, si) = sphere(24);
        let (cv, ci) = cube();
        sc.parts.push(Part::new("discs", sv, si, Material { base: [0.75, 0.8, 0.85, 1.0], blend: true, ..Default::default() }, ring(5.0, -2.0, Vec3::new(1.8, 1.8, 0.06))));
        sc.parts.push(Part::new("blades", cv.clone(), ci.clone(), Material { base: rgb(0x2f6fd8), cut: 0.5, ..Default::default() }, ring(5.0, 5.0, Vec3::new(2.4, 0.3, 0.08))));
        let marks = |x0: f32| (0..6).map(|k| Mat4::from_scale_rotation_translation(Vec3::new(0.12, 2.0, 0.02), Quat::IDENTITY, Vec3::new(x0 + k as f32 * 0.6, -5.0, 0.05))).collect::<Vec<_>>();
        let mark = |display: bool| Material { base: [1.0, 1.0, 1.0, 0.35], blend: true, unlit: true, display, ..Default::default() };
        sc.parts.push(Part::new("marks-linear", cv.clone(), ci.clone(), mark(false), marks(-5.0)));
        sc.parts.push(Part::new("marks-display", cv.clone(), ci.clone(), mark(true), marks(1.8)));
        sc.parts.push(Part::new("posts", cv, ci, Material { base: rgb(0xd8c9a8), ..Default::default() }, (0..2).map(|k| Mat4::from_scale_rotation_translation(Vec3::new(0.4, 0.4, 3.2), Quat::IDENTITY, Vec3::new(0.0, k as f32 * 7.0 - 2.0, 1.6))).collect()));
        sc
    }
    fn setup(&mut self, r: &mut Renderer) { self.discs = r.part("discs"); self.blades = r.part("blades"); }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        for (k, a) in self.alpha.iter_mut().enumerate() { *a = 0.5 + 0.5 * (t * 1.3 + k as f32 * 0.8).sin(); }
        for id in [self.discs, self.blades].into_iter().flatten() { r.update_instance_alpha(id, 0, &self.alpha); }
        camera(r, Vec3::new(0.0, -13.0, 9.0), Vec3::new(0.0, 2.0, 1.0), 50.0)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> { run("trilit: instance alpha", Fades { discs: None, blades: None, alpha: [1.0; N] }) }
