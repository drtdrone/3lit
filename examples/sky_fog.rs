//! Time of day and weather: the sun moves from morning to evening while the sky and the fog
//! change with it. `Renderer::set_lighting` changes these values without reloading the scene.
//!   cargo run --release --example sky_fog
//!   cargo run --release --example sky_fog -- --shot sky_fog.png --frames 300
mod common;
use common::*;
use glam::{Mat4, Quat, Vec3};
use trilit::render::{Renderer, View};
use trilit::scene::{Env, Material, Part, Scene};

struct SkyFog;

fn mix3(a: [f32; 3], b: [f32; 3], k: f32) -> [f32; 3] { [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k] }

/// Light for a sun elevation `el` (radians) and azimuth `az`, with exponential fog.
fn env_at(el: f32, az: f32) -> Env {
    let mut e = Env::default();
    let d = Vec3::new(az.cos() * el.cos(), az.sin() * el.cos(), el.sin());
    e.sun_dir = d.into();
    let day = (el / 0.6).clamp(0.0, 1.0); // 0 at the horizon, 1 above ~35°
    e.sun = mix3([2.4, 1.1, 0.5], [3.0, 2.9, 2.7], day);
    e.hemi_sky = mix3([0.35, 0.33, 0.4], [0.55, 0.65, 0.85], day);
    e.zenith = mix3([0.08, 0.12, 0.3], [0.12, 0.3, 0.7], day);
    e.horizon = mix3([0.85, 0.55, 0.35], [0.55, 0.7, 0.88], day);
    e.sun_disc = mix3([14.0, 7.0, 3.0], [12.0, 11.0, 10.0], day);
    e.fog_mode = 2; // exponential
    e.fog_a = 0.004;
    e.fog = e.horizon;
    e
}

impl Demo for SkyFog {
    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default();
        sc.env = Some(env_at(0.3, 1.0));
        let (pv, pi) = plane(1);
        sc.parts.push(Part::new("ground", pv, pi, Material { base: rgb(0x7a8a5a), ..Default::default() }, vec![Mat4::from_scale(Vec3::new(4000.0, 4000.0, 1.0))]));
        // Rows of towers that fade into the fog with distance.
        let (cv, ci) = cube();
        let mut rng = Rng::new(7);
        let towers: Vec<Mat4> = (0..400).map(|k| {
            let (x, y) = ((k % 20) as f32 * 40.0 - 380.0, (k / 20) as f32 * 40.0 + 30.0);
            let h = rng.range(8.0, 60.0);
            Mat4::from_scale_rotation_translation(Vec3::new(14.0, 14.0, h), Quat::IDENTITY, Vec3::new(x, y, h * 0.5))
        }).collect();
        sc.parts.push(Part::new("towers", cv, ci, Material { base: rgb(0xb8b4ac), ..Default::default() }, towers));
        sc
    }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        // One day every 20 s: the sun rises in the east and sets in the west.
        let k = (t / 20.0).fract();
        let el = (k * std::f32::consts::PI).sin() * 0.9 + 0.03;
        let az = -0.3 + k * std::f32::consts::PI * 1.2;
        r.set_lighting(&env_at(el, az));
        camera(r, Vec3::new(0.0, -40.0, 25.0), Vec3::new(0.0, 200.0, 10.0), 60.0)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> { run("trilit: sky_fog", SkyFog) }
