//! GPU particles (`Renderer::add_particles`): a water jet arcs onto a yard and throws up mist where it lands,
//! and sparks drift off a brazier in the wind. The example only decides where particles are born
//! (the jet nozzle, the landing spot worked out from the ballistic arc); the GPU moves and draws them.
//!   cargo run --release --example particles
//!   cargo run --release --example particles -- --shot particles.png
//!   cargo run --release --example particles -- --scale 4     (4x the slots and spawn rates)
mod common;
use common::*;
use glam::{Mat4, Quat, Vec3};
use trilit::particles::{Forces, Look, ParticlesId, Spawn};
use trilit::render::{Renderer, View};
use trilit::scene::{Material, Part, Scene};

const G: f32 = 9.81;
const NOZZLE: Vec3 = Vec3::new(-8.0, 0.0, 1.2);
const JET_SPEED: f32 = 11.0;

struct Demo1 { jet: Option<ParticlesId>, mist: Option<ParticlesId>, sparks: Option<ParticlesId>, rng: Rng, last: f32, buf: Vec<Spawn>, scale: f32 }

impl Demo1 {
    /// Jet direction at time t: slow sweep left and right, 35° up
    fn aim(t: f32) -> Vec3 { let a = (t * 0.35).sin() * 0.35; Vec3::new(a.cos() * 0.82, a.sin() * 0.82, 0.57).normalize() }
}

impl Demo for Demo1 {
    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default();
        let (pv, pi) = plane(1);
        sc.parts.push(Part::new("ground", pv, pi, Material { base: rgb(0x7d7a72), ..Default::default() }, vec![Mat4::from_scale(Vec3::new(200.0, 200.0, 1.0))]));
        let (cv, ci) = cube();
        sc.parts.push(Part::new("wall", cv.clone(), ci.clone(), Material { base: rgb(0xb4aea2), ..Default::default() },
            vec![Mat4::from_scale_rotation_translation(Vec3::new(0.6, 24.0, 5.0), Quat::IDENTITY, Vec3::new(12.0, 0.0, 2.5))]));
        sc.parts.push(Part::new("nozzle", cv.clone(), ci.clone(), Material { base: rgb(0x3a4048), metal: 0.8, ..Default::default() },
            vec![Mat4::from_scale_rotation_translation(Vec3::new(0.3, 0.3, 1.2), Quat::IDENTITY, NOZZLE - Vec3::Z * 0.6)]));
        sc.parts.push(Part::new("brazier", cv, ci, Material { base: rgb(0x2a2622), ..Default::default() },
            vec![Mat4::from_scale_rotation_translation(Vec3::new(0.8, 0.8, 0.6), Quat::IDENTITY, Vec3::new(-2.0, -7.0, 0.3))]));
        sc
    }
    fn setup(&mut self, r: &mut Renderer) {
        let floor = Some((0.0, 0.0));
        let c = |n: f32| (n * self.scale) as u32;
        self.jet = Some(r.add_particles(c(8192.0), Look { size: [0.05, 0.09], color: [[0.85, 0.9, 0.95, 0.55], [0.85, 0.9, 0.95, 0.35]], stretch: 0.03, lit: 1.0, additive: false },
            Forces { drag: 0.15, floor, ..Forces::default() }));
        self.mist = Some(r.add_particles(c(16384.0), Look { size: [0.15, 0.9], color: [[0.9, 0.93, 0.96, 0.07], [0.9, 0.93, 0.96, 0.0]], stretch: 0.0, lit: 1.0, additive: false },
            Forces { accel: [0.0, 0.0, -2.0], wind: [1.2, 0.4, 0.0], drag: 2.5, floor: Some((0.0, 0.2)) }));
        self.sparks = Some(r.add_particles(c(4096.0), Look { size: [0.04, 0.01], color: [[4.0, 1.6, 0.4, 1.0], [1.5, 0.3, 0.05, 0.0]], stretch: 0.02, lit: 0.0, additive: true },
            Forces { accel: [0.0, 0.0, 1.5], wind: [1.5, 0.6, 0.4], drag: 1.2, floor: None }));
    }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        let dt = (t - self.last).clamp(0.0, 0.1);
        self.last = t;
        r.advance_particles(dt);
        let k = self.scale;
        let n = |rate: f32, rng: &mut Rng| { let x = rate * k * dt; x.floor() as usize + (rng.f() < x.fract()) as usize };
        // Jet: drops leave the nozzle along the aim with a little spread
        let (aim, rng) = (Self::aim(t), &mut self.rng);
        self.buf.clear();
        for _ in 0..n(3000.0, rng) {
            let d = (aim + Vec3::new(rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)) * 0.015).normalize();
            let v = d * JET_SPEED * rng.range(0.97, 1.03);
            self.buf.push(Spawn { pos: (NOZZLE + v * rng.range(0.0, dt)).into(), vel: v.into(), life: 3.0, size: rng.range(0.7, 1.3) });
        }
        if let Some(id) = self.jet { r.emit_particles(id, &self.buf); }
        // Mist where the arc meets the ground (time of flight from z = NOZZLE.z to 0)
        let v0 = aim * JET_SPEED;
        let tf = (v0.z + (v0.z * v0.z + 2.0 * G * NOZZLE.z).sqrt()) / G;
        let hit = NOZZLE + Vec3::new(v0.x * tf, v0.y * tf, 0.0);
        self.buf.clear();
        for _ in 0..n(2500.0, rng) {
            let a = rng.range(0.0, std::f32::consts::TAU);
            let s = rng.range(0.5, 3.5);
            let v = Vec3::new(a.cos() * s + v0.x * 0.25, a.sin() * s + v0.y * 0.25, rng.range(1.0, 4.0));
            self.buf.push(Spawn { pos: (hit + Vec3::new(rng.range(-0.3, 0.3), rng.range(-0.3, 0.3), 0.05)).into(), vel: v.into(), life: rng.range(1.0, 2.5), size: rng.range(0.6, 1.4) });
        }
        if let Some(id) = self.mist { r.emit_particles(id, &self.buf); }
        // Sparks off the brazier
        self.buf.clear();
        for _ in 0..n(400.0, rng) {
            let v = Vec3::new(rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(2.0, 5.0));
            self.buf.push(Spawn { pos: [-2.0 + rng.range(-0.3, 0.3), -7.0 + rng.range(-0.3, 0.3), 0.65], vel: v.into(), life: rng.range(0.8, 2.2), size: rng.range(0.6, 1.4) });
        }
        if let Some(id) = self.sparks { r.emit_particles(id, &self.buf); }
        camera(r, Vec3::new(-14.0, -16.0, 6.0), Vec3::new(2.0, 0.0, 1.5), 55.0)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let scale = a.iter().position(|k| k == "--scale").and_then(|i| a.get(i + 1)?.parse().ok()).unwrap_or(1.0f32);
    run("trilit: particles", Demo1 { jet: None, mist: None, sparks: None, rng: Rng::new(3), last: 0.0, buf: Vec::with_capacity(512), scale })
}
