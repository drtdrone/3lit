//! Billboard parts (`Material::billboard`): instanced quads that face the camera, at dusk.
//! Lamp glow sprites (`Billboard::Face`, additive, radial falloff from vertex alpha) sit on a row of posts; a beacon flare on the mast
//! blinks through instance alpha; smoke cards (`Billboard::Axis`) stay upright and only turn about their own Z axis, so they read as
//! plumes from the side and vanish edge-on from straight above. The camera orbits; nothing is rebuilt per frame.
//!   cargo run --release --example billboards
//!   cargo run --release --example billboards -- --shot billboards.png
mod common;
use common::*;
use glam::{Mat4, Quat, Vec3};
use trilit::render::{Renderer, View};
use trilit::scene::{Billboard, Env, Material, Part, Scene, Vertex};
use trilit::world::PartId;

/// Disc in the XZ plane facing −Y: centre alpha 1, rim alpha 0 (glow falloff through vertex colour)
fn glow_disc(seg: u32) -> (Vec<Vertex>, Vec<u32>) {
    let mut v = vec![Vertex { pos: [0.0; 3], nrm: [0.0, -1.0, 0.0], uv: [0.5, 0.5], col: [1.0; 4], ext: [0.0; 4] }];
    for k in 0..seg {
        let a = k as f32 / seg as f32 * std::f32::consts::TAU;
        v.push(Vertex { pos: [a.cos() * 0.5, 0.0, a.sin() * 0.5], nrm: [0.0, -1.0, 0.0], uv: [0.5 + a.cos() * 0.5, 0.5 + a.sin() * 0.5], col: [1.0, 1.0, 1.0, 0.0], ext: [0.0; 4] });
    }
    let i = (0..seg).flat_map(|k| [0, 1 + k, 1 + (k + 1) % seg]).collect();
    (v, i)
}

/// Upright card from z = 0 to 1 in the XZ plane: alpha fades toward the top and the sides
fn smoke_card(rows: u32) -> (Vec<Vertex>, Vec<u32>) {
    let mut v = vec![];
    for j in 0..=rows {
        let z = j as f32 / rows as f32;
        for (x, side) in [(-0.5, 0.0), (0.0, 1.0), (0.5, 0.0)] {
            let a = side * (1.0 - z) * (z * 6.0).min(1.0);
            v.push(Vertex { pos: [x * (0.5 + z), 0.0, z], nrm: [0.0, -1.0, 0.0], uv: [x + 0.5, z], col: [1.0, 1.0, 1.0, a], ext: [0.0; 4] });
        }
    }
    let mut i = vec![];
    for j in 0..rows { for c in 0..2 { let k = j * 3 + c; i.extend([k, k + 1, k + 4, k, k + 4, k + 3]); } }
    (v, i)
}

struct Sprites { flare: Option<PartId> }

impl Demo for Sprites {
    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default();
        let d = Vec3::new(-0.6, 0.4, 0.08).normalize();
        sc.env = Some(Env { sun_dir: d.into(), sun: [0.08, 0.05, 0.04], hemi_sky: [0.03, 0.04, 0.08], hemi_ground: [0.01, 0.01, 0.012], shadow: false,
            zenith: [0.01, 0.015, 0.04], horizon: [0.08, 0.06, 0.08], sun_disc: [0.5, 0.3, 0.2], ..Env::default() });
        let (pv, pi) = plane(1);
        sc.parts.push(Part::new("ground", pv, pi, Material { base: rgb(0x3a3d38), ..Default::default() }, vec![Mat4::from_scale(Vec3::new(400.0, 400.0, 1.0))]));
        let (cv, ci) = cube();
        let lamps: Vec<Vec3> = (0..7).map(|k| Vec3::new(k as f32 * 5.0 - 15.0, -4.0, 4.7)).collect();
        sc.parts.push(Part::new("posts", cv.clone(), ci.clone(), Material { base: rgb(0x55575a), ..Default::default() },
            lamps.iter().map(|p| Mat4::from_scale_rotation_translation(Vec3::new(0.15, 0.15, 4.2), Quat::IDENTITY, Vec3::new(p.x, p.y, 2.1))).collect()));
        sc.parts.push(Part::new("mast", cv, ci, Material { base: rgb(0x8a8c90), ..Default::default() }, vec![Mat4::from_scale_rotation_translation(Vec3::new(0.4, 0.4, 14.0), Quat::IDENTITY, Vec3::new(0.0, 8.0, 7.0))]));
        let (gv, gi) = glow_disc(32);
        let glow = |col: [f32; 4]| Material { base: col, add: true, unlit: true, billboard: Billboard::Face, no_cast: true, ..Default::default() };
        sc.parts.push(Part::new("lamp-glow", gv.clone(), gi.clone(), glow([1.0, 0.72, 0.38, 0.9]), lamps.iter().map(|p| Mat4::from_scale_rotation_translation(Vec3::splat(1.6), Quat::IDENTITY, *p)).collect()));
        sc.parts.push(Part::new("flare", gv, gi, glow([1.0, 0.12, 0.08, 1.0]), vec![Mat4::from_scale_rotation_translation(Vec3::splat(3.0), Quat::IDENTITY, Vec3::new(0.0, 8.0, 14.3))]));
        let (sv, si) = smoke_card(8);
        let mut rng = Rng::new(7);
        sc.parts.push(Part::new("smoke", sv, si, Material { base: [0.75, 0.76, 0.8, 0.6], emissive: [0.05, 0.05, 0.06], blend: true, billboard: Billboard::Axis, no_cast: true, double: true, ..Default::default() },
            (0..5).map(|k| Mat4::from_scale_rotation_translation(Vec3::new(rng.range(2.5, 4.0), 1.0, rng.range(6.0, 9.0)), Quat::IDENTITY, Vec3::new(k as f32 * 1.2 + 8.0, 10.0 + rng.range(-1.0, 1.0), 0.0))).collect()));
        sc
    }
    fn setup(&mut self, r: &mut Renderer) { self.flare = r.part("flare"); }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        if let Some(id) = self.flare { r.update_instance_alpha(id, 0, &[if (t * 1.5).fract() < 0.18 { 1.0 } else { 0.0 }]); }
        orbit(r, Vec3::new(0.0, 2.0, 3.0), 26.0, 7.0, 40.0, t)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> { run("trilit: billboards", Sprites { flare: None }) }
