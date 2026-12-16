//! Opens a glTF 2.0 file (`.glb` or `.gltf`, feature `gltf`) and orbits it under an evening sky.
//! Without a file it opens the bundled `examples/assets/demo.gltf` (crates, a glass pyramid, a spot and a point light).
//! Lights from `KHR_lights_punctual` are used as dynamic lights; the first spot casts shadows.
//!   cargo run --release --example gltf_view -- path/to/model.glb
//!   cargo run --release --example gltf_view -- --shot gltf.png
mod common;
use common::*;
use glam::{Mat4, Vec3};
use trilit::render::{Renderer, View};
use trilit::scene::{Env, Light, Scene};

struct Viewer { lights: Vec<Light>, center: Vec3, radius: f32 }

impl Demo for Viewer {
    fn scene(&mut self) -> Scene {
        let path = args().file.unwrap_or_else(|| concat!(env!("CARGO_MANIFEST_DIR"), "/examples/assets/demo.gltf").into());
        let model = match trilit::gltf::load(&path) { Ok(m) => m, Err(e) => { eprintln!("{e}"); std::process::exit(1) } };
        for w in &model.warnings { eprintln!("note: {w}"); }
        // Frame the camera on the bounds of every placed vertex.
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for p in &model.parts { for m in &p.instances { for pr in &p.prims { for v in &pr.verts {
            let q = m.transform_point3(v.pos.into()); lo = lo.min(q); hi = hi.max(q);
        } } } }
        if lo.x > hi.x { lo = Vec3::ZERO; hi = Vec3::ZERO; }
        self.center = (lo + hi) * 0.5;
        self.radius = ((hi - lo).length() * 0.5).max(0.5);
        self.lights = model.lights.clone();
        if let Some(s) = self.lights.iter_mut().find(|l| l.spot.is_some()) { s.shadow = true; }
        let mut sc = Scene::default();
        let d = Vec3::new(-0.5, 0.6, 0.35).normalize();
        sc.env = Some(Env { sun_dir: d.into(), sun: [0.35, 0.3, 0.26], hemi_sky: [0.12, 0.15, 0.22], hemi_ground: [0.04, 0.04, 0.045],
            zenith: [0.05, 0.08, 0.2], horizon: [0.35, 0.3, 0.32], sun_disc: [2.0, 1.6, 1.2], ..Env::default() });
        model.add_to(&mut sc, Mat4::IDENTITY);
        sc
    }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        r.set_lights(&self.lights);
        orbit(r, self.center, self.radius * 1.5, self.radius * 0.8, 40.0, t)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> { run("trilit: glTF viewer", Viewer { lights: vec![], center: Vec3::ZERO, radius: 1.0 }) }
