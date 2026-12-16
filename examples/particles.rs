//! GPU particles (`Renderer::add_particles`): a water jet sweeps across a wall. Where it hits, splash drops fly back and
//! fall; where they land, mist rises. The jet and the drops are clear water that bends the scene behind them
//! (`Look::refract`, needs the scene copy) and catch the sun. The example only decides where the jet is born; the GPU moves
//! the particles, finds the hits (`set_particle_planes`) and spawns the splash and the mist (`set_particle_splash`).
//!   cargo run --release --example particles
//!   cargo run --release --example particles -- --shot particles.png
//!   cargo run --release --example particles -- --sun behind      (sun behind the camera: front glints and the rainbow)
//!   cargo run --release --example particles -- --scale 4         (4x the slots and spawn rate)
mod common;
use common::*;
use glam::{Mat4, Quat, Vec3};
use trilit::particles::{Forces, Look, ParticlesId, Plane, Spawn, Splash};
use trilit::render::{Renderer, View};
use trilit::scene::{Env, Material, Part, Scene};

const NOZZLE: Vec3 = Vec3::new(-6.0, 0.0, 3.0);
const WALL_X: f32 = 4.0;
const JET_SPEED: f32 = 14.0;

struct Spray { jet: Option<ParticlesId>, rng: Rng, last: f32, buf: Vec<Spawn>, scale: f32, behind: bool }

impl Spray {
    /// Jet direction at time t: sweeps left and right across the wall, a little upward
    fn aim(t: f32) -> Vec3 { let a = (t * 0.5).sin() * 0.45; Vec3::new(a.cos(), a.sin(), 0.12).normalize() }
}

impl Demo for Spray {
    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default();
        // Sun ahead of the camera (drops lit from behind) or behind it (front glints, rainbow opposite the sun)
        let d = if self.behind { Vec3::new(-0.45, -0.55, 0.45) } else { Vec3::new(0.5, 0.75, 0.35) };
        sc.env = Some(Env { sun_dir: d.normalize().into(), ..Env::default() });
        let (pv, pi) = plane(1);
        sc.parts.push(Part::new("ground", pv, pi, Material { base: rgb(0x7d7a72), ..Default::default() }, vec![Mat4::from_scale(Vec3::new(200.0, 200.0, 1.0))]));
        let (cv, ci) = cube();
        sc.parts.push(Part::new("wall", cv.clone(), ci.clone(), Material { base: rgb(0x8a9aa6), metal: 0.3, ..Default::default() },
            vec![Mat4::from_scale_rotation_translation(Vec3::new(0.4, 24.0, 6.0), Quat::IDENTITY, Vec3::new(WALL_X + 0.2, 0.0, 3.0))]));
        // Mullions: the background the water bends
        let mut m = vec![];
        for k in -6..=6 { m.push(Mat4::from_scale_rotation_translation(Vec3::new(0.1, 0.12, 6.0), Quat::IDENTITY, Vec3::new(WALL_X - 0.05, k as f32 * 1.8, 3.0))); }
        for z in [1.0, 2.5, 4.0, 5.5] { m.push(Mat4::from_scale_rotation_translation(Vec3::new(0.1, 24.0, 0.1), Quat::IDENTITY, Vec3::new(WALL_X - 0.05, 0.0, z))); }
        sc.parts.push(Part::new("mullions", cv.clone(), ci.clone(), Material { base: rgb(0x2b2f33), ..Default::default() }, m));
        sc.parts.push(Part::new("nozzle", cv, ci, Material { base: rgb(0x3a4048), metal: 0.8, ..Default::default() },
            vec![Mat4::from_scale_rotation_translation(Vec3::new(0.3, 0.3, 3.0), Quat::IDENTITY, NOZZLE - Vec3::new(0.3, 0.0, 1.5))]));
        sc
    }
    fn setup(&mut self, r: &mut Renderer) {
        r.set_scene_copy(true);
        let c = |n: f32| (n * self.scale) as u32;
        let clear = |tint: f32| [[0.92 * tint, 0.96 * tint, 1.0 * tint, 1.0], [0.92 * tint, 0.96 * tint, 1.0 * tint, 1.0]];
        let jet = r.add_particles(c(8192.0), Look { size: [0.06, 0.08], color: clear(1.0), stretch: 0.02, refract: 1.0, ..Look::default() }, Forces { drag: 0.1, ..Forces::default() });
        let drops = r.add_particles(c(16384.0), Look { size: [0.035, 0.03], color: clear(0.97), stretch: 0.015, refract: 0.8, ..Look::default() }, Forces { drag: 0.4, ..Forces::default() });
        let mist = r.add_particles(c(16384.0), Look { size: [0.2, 1.0], color: [[0.9, 0.93, 0.96, 0.02], [0.9, 0.93, 0.96, 0.0]], soft: 0.4, ..Look::default() },
            Forces { accel: [0.0, 0.0, -0.5], wind: [0.6, 0.3, 0.2], drag: 2.5, floor: None, drag_quad: 0.0, breakup: None });
        let wall = Plane { point: [WALL_X, 0.0, 3.0], normal: [-1.0, 0.0, 0.0], bounce: 0.0, friction: 0.0, rect: Some(([0.0, 1.0, 0.0], 12.0, 3.0)), splash: true };
        let floor = |splash| Plane { point: [0.0; 3], normal: [0.0, 0.0, 1.0], bounce: 0.0, friction: 0.0, rect: None, splash };
        r.set_particle_planes(jet, &[wall, floor(false)]);
        r.set_particle_splash(jet, &[Splash { count: 2.4, speed: [0.15, 0.3], spread: 0.9, life: [0.8, 2.0], size: [0.6, 1.4], ..Splash::new(drops) }]);
        r.set_particle_planes(drops, &[floor(true)]);
        r.set_particle_splash(drops, &[Splash { count: 0.5, speed: [0.2, 0.4], spread: 1.2, life: [1.0, 2.5], size: [0.6, 1.4], ..Splash::new(mist) }]);
        self.jet = Some(jet);
    }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        let dt = (t - self.last).clamp(0.0, 0.1);
        self.last = t;
        r.advance_particles(dt);
        let (aim, rng, k) = (Self::aim(t), &mut self.rng, self.scale);
        let x = 3000.0 * k * dt;
        let n = x.floor() as usize + (rng.f() < x.fract()) as usize;
        self.buf.clear();
        for _ in 0..n {
            let d = (aim + Vec3::new(rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)) * 0.012).normalize();
            let v = d * JET_SPEED * rng.range(0.97, 1.03);
            self.buf.push(Spawn { pos: (NOZZLE + v * rng.range(0.0, dt)).into(), vel: v.into(), life: 3.0, size: rng.range(0.7, 1.3) });
        }
        if let Some(id) = self.jet { r.emit_particles(id, &self.buf); }
        camera(r, Vec3::new(-3.5, -4.5, 2.6), Vec3::new(2.5, 0.8, 2.8), 55.0)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let val = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned());
    let scale = val("--scale").and_then(|v| v.parse().ok()).unwrap_or(1.0f32);
    let behind = val("--sun").is_some_and(|v| v == "behind");
    run("trilit: particles", Spray { jet: None, rng: Rng::new(3), last: 0.0, buf: Vec::with_capacity(512), scale, behind })
}
