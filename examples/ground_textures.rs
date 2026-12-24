//! The ground textures in `assets/ground` side by side: base colour and normal map on standard materials
//! (`Material::image`, `normal_map`), repeated at their real size. The sun circles low so that the relief shows.
//!   cargo run --release --example ground_textures
//!   cargo run --release --example ground_textures -- --view near --shot ground.png
//! `--view all|near|<name>` (a name from the table below), `--flat` leaves the normal maps out for an A/B.
mod common;
use common::*;
use glam::{Mat4, Vec3};
use trilit::render::{Renderer, View};
use trilit::scene::{Env, Image, Material, Part, Scene};

/// Name, size of one tile \[m\], roughness
const GROUND: [(&str, f32, f32); 16] = [
    ("turf", 2.0, 0.95), ("litter", 2.4, 0.9), ("dirt", 2.4, 0.95), ("rock", 4.0, 0.85),
    ("gravel", 2.0, 0.85), ("asphalt", 1.6, 0.85), ("concrete", 2.4, 0.8), ("mud", 3.0, 0.35),
    ("sandflat", 3.0, 0.6), ("coralline", 1.6, 0.8), ("rubble", 1.6, 0.8), ("coral_rock", 1.2, 0.85),
    // Skins of corals, one tile is 2 to 4 cm: shown fifty times too large here
    ("coral_cups", 2.0, 0.7), ("coral_fine", 1.5, 0.7), ("coral_soft", 1.2, 0.6), ("stone", 1.6, 0.8),
];
/// Side of a field, and from one field to the next \[m\]
const SIDE: f32 = 6.0;
const STEP: f32 = 6.4;

struct Ground { env: Env, view: String, flat: bool }

fn centre(k: usize) -> Vec3 { Vec3::new(((k % 4) as f32 - 1.5) * STEP, (1.5 - (k / 4) as f32) * STEP, 0.0) }

fn load(file: String) -> Image {
    let path = format!("{}/assets/ground/{file}", env!("CARGO_MANIFEST_DIR"));
    let im = image::open(&path).unwrap_or_else(|e| panic!("{path}: {e}")).to_rgba8();
    Image { w: im.width(), h: im.height(), rgba: im.into_raw() }
}

impl Demo for Ground {
    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default();
        sc.env = Some(self.env.clone());
        let (cv, ci) = cube();
        let floor = Mat4::from_scale_rotation_translation(Vec3::new(400.0, 400.0, 1.0), Default::default(), Vec3::new(0.0, 0.0, -0.51));
        sc.parts.push(Part::new("floor", cv.clone(), ci.clone(), Material { base: rgb(0x4a4d50), ..Default::default() }, vec![floor]));
        for (k, &(name, tile, roughness)) in GROUND.iter().enumerate() {
            sc.images.push(load(format!("{name}_diff.jpg")));
            sc.images.push(load(format!("{name}_nor_gl.jpg")));
            // Texture coordinates in tiles, v up the picture's own way (image rows run down)
            let (mut v, i) = plane(1);
            for p in &mut v { p.uv = [p.pos[0] * SIDE / tile, -p.pos[1] * SIDE / tile]; }
            let mat = Material { base: [1.0; 4], roughness, image: Some(2 * k), normal_map: (!self.flat).then_some(2 * k + 1), ..Default::default() };
            sc.parts.push(Part::new(name, v, i, mat, vec![Mat4::from_translation(centre(k)) * Mat4::from_scale(Vec3::new(SIDE, SIDE, 1.0))]));
        }
        sc
    }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        let a = 2.4 + t * 0.2;
        self.env.sun_dir = Vec3::new(a.cos() * 0.85, a.sin() * 0.85, 0.5).normalize().into();
        r.set_lighting(&self.env);
        match GROUND.iter().position(|g| g.0 == self.view) {
            Some(k) => camera(r, centre(k) + Vec3::new(0.0, -3.6, 1.7), centre(k) + Vec3::new(0.0, -0.4, 0.0), 50.0),
            None if self.view == "near" => camera(r, Vec3::new(-10.0 + (t * 0.1).sin() * 6.0, -15.0, 2.6), Vec3::new(0.0, 0.0, 0.0), 60.0),
            None => camera(r, Vec3::new(0.0, -14.0, 23.0), Vec3::new(0.0, -0.6, 0.0), 54.0),
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let view = std::env::args().skip_while(|a| a != "--view").nth(1).unwrap_or_default();
    let flat = std::env::args().any(|a| a == "--flat");
    run("trilit: ground textures", Ground { env: Env::default(), view, flat })
}
