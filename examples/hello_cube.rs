//! The smallest windowed program: a ground plane and a spinning cube.
//!   cargo run --release --example hello_cube
//!   cargo run --release --example hello_cube -- --shot hello_cube.png
mod common;
use common::*;
use glam::{Mat4, Quat, Vec3};
use trilit::render::{Renderer, View};
use trilit::scene::{Material, Part, Scene};
use trilit::world::PartId;

struct Hello { cube: Option<PartId> }

impl Demo for Hello {
    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default(); // clear daytime sky, sun and shadows
        let (pv, pi) = plane(1);
        let grass = Material { base: rgb(0x6f8f4e), ..Default::default() };
        sc.parts.push(Part::new("ground", pv, pi, grass, vec![Mat4::from_scale(Vec3::new(200.0, 200.0, 1.0))]));
        let (cv, ci) = cube();
        let orange = Material { base: rgb(0xe0752d), ..Default::default() };
        sc.parts.push(Part::new("cube", cv, ci, orange, vec![Mat4::IDENTITY]));
        sc
    }
    fn setup(&mut self, r: &mut Renderer) { self.cube = r.part("cube"); }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        // Move a part by rewriting its instance matrices.
        if let Some(id) = self.cube {
            let m = Mat4::from_scale_rotation_translation(Vec3::splat(2.0), Quat::from_rotation_z(t * 0.8) * Quat::from_rotation_x(0.3), Vec3::new(0.0, 0.0, 2.0));
            r.update_instances(id, 0, &[m]);
        }
        camera(r, Vec3::new(6.0, -8.0, 4.0), Vec3::new(0.0, 0.0, 1.5), 55.0)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> { run("trilit: hello_cube", Hello { cube: None }) }
