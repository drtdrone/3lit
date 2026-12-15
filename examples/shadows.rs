//! Sun shadows in two cascades: a sharp near map around the camera and a coarse far map beside it
//! (`Env::shadow_half2`) so that tall buildings far away still cast shadows. The sun turns slowly.
//!   cargo run --release --example shadows
//!   cargo run --release --example shadows -- --shot shadows.png
mod common;
use common::*;
use glam::{Mat4, Quat, Vec3};
use trilit::render::{Renderer, View};
use trilit::scene::{Env, Material, Part, Scene};

struct Shadows { env: Env }

impl Demo for Shadows {
    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default();
        sc.env = Some(Env { shadow_half: 40.0, shadow_far: 600.0, shadow_half2: 600.0, ..self.env.clone() });
        let (pv, pi) = plane(1);
        sc.parts.push(Part::new("ground", pv, pi, Material { base: rgb(0x9a9a92), ..Default::default() }, vec![Mat4::from_scale(Vec3::new(3000.0, 3000.0, 1.0))]));
        let (cv, ci) = cube();
        // Small objects near the camera (near cascade) and a city block of towers further out (far cascade).
        let mut rng = Rng::new(3);
        let mut near = vec![];
        for k in 0..40 {
            let p = Vec3::new(rng.range(-30.0, 30.0), rng.range(0.0, 40.0), 0.0);
            let s = rng.range(1.2, 3.0);
            near.push(Mat4::from_scale_rotation_translation(Vec3::splat(s), Quat::from_rotation_z(k as f32), p + Vec3::Z * s * 0.5));
        }
        sc.parts.push(Part::new("near", cv.clone(), ci.clone(), Material { base: rgb(0x3c6fb0), ..Default::default() }, near));
        let mut far = vec![];
        for y in 0..10 { for x in 0..10 {
            let h = rng.range(30.0, 140.0);
            far.push(Mat4::from_scale_rotation_translation(Vec3::new(30.0, 30.0, h), Quat::IDENTITY, Vec3::new(x as f32 * 70.0 - 315.0, y as f32 * 70.0 + 150.0, h * 0.5)));
        } }
        sc.parts.push(Part::new("towers", cv, ci, Material { base: rgb(0xd8d2c4), ..Default::default() }, far));
        let (sv, si) = sphere(32);
        sc.parts.push(Part::new("ball", sv, si, Material { base: rgb(0xc8402c), metal: 0.0, ..Default::default() }, vec![Mat4::from_scale_rotation_translation(Vec3::splat(5.0), Quat::IDENTITY, Vec3::new(4.0, 18.0, 2.5))]));
        sc
    }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        let az = t * 0.15 - 0.6;
        let d = Vec3::new(az.cos() * 0.8, az.sin() * 0.8, 0.45).normalize();
        self.env.sun_dir = d.into();
        r.set_lighting(&self.env);
        camera(r, Vec3::new(-22.0, -30.0, 22.0), Vec3::new(5.0, 60.0, 0.0), 60.0)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> { run("trilit: shadows", Shadows { env: Env::default() }) }
