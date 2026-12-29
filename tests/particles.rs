//! GPU particle checks through rendered images: a single glowing particle must be drawn where its
//! analytic trajectory puts it (gravity, drag toward the wind, floor bounce, death at end of life).
//!   cargo test --release --test particles
use glam::{Mat4, Vec3};
use std::sync::Mutex;
use trilit::particles::{Breakup, Forces, Look, ParticlesId, Plane, Spawn, Splash};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};

const W: u32 = 480;
const H: u32 = 320;
const DT: f32 = 1.0 / 60.0;
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn view() -> View {
    let (eye, at) = (Vec3::new(0.0, -20.0, 4.0), Vec3::new(0.0, 0.0, 3.0));
    let fov_y = 50f32.to_radians();
    let proj = Mat4::perspective_infinite_reverse_rh(fov_y, W as f32 / H as f32, 0.05);
    View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y }
}

/// Dark ground under a dim sky, so the red glow stands out
fn scene() -> Scene {
    let v = |x: f32, y: f32| Vertex { pos: [x, y, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] };
    let mut sc = Scene::default();
    sc.parts.push(Part::new("ground", vec![v(-100.0, -100.0), v(100.0, -100.0), v(100.0, 100.0), v(-100.0, 100.0)], vec![0, 1, 2, 0, 2, 3],
        Material { base: [0.05, 0.05, 0.05, 1.0], ..Default::default() }, vec![Mat4::IDENTITY]));
    sc.env = Some(Env { sun: [0.05; 3], hemi_sky: [0.02; 3], hemi_ground: [0.01; 3], zenith: [0.02; 3], horizon: [0.03; 3], sun_disc: [0.0; 3], shadow: false, ..Env::default() });
    sc
}

/// Renders `frames` frames after one spawn and returns the centroid of red pixels (None if none)
fn glow_after(spawn: Spawn, forces: Forces, frames: u32) -> Option<(f32, f32)> { glow_with(spawn, forces, frames, |_, _, _| {}).0 }

/// Centroid of the green (splash) pixels
static GREEN_AT: Mutex<Option<(f32, f32)>> = Mutex::new(None);

/// Same, with `setup(renderer, red system, green system)` before the spawn; also returns the number of green pixels
fn glow_with(spawn: Spawn, forces: Forces, frames: u32, setup: impl FnOnce(&mut Renderer, ParticlesId, ParticlesId)) -> (Option<(f32, f32)>, usize) {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    glow_inner(spawn, forces, frames, setup)
}

/// glow_with without taking the one-renderer lock (the caller holds it)
fn glow_inner(spawn: Spawn, forces: Forces, frames: u32, setup: impl FnOnce(&mut Renderer, ParticlesId, ParticlesId)) -> (Option<(f32, f32)>, usize) {
    let out = std::env::temp_dir().join(format!("trilit_particles_{}.png", std::process::id()));
    let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    r.set_scene(&scene());
    let look = Look { size: [0.4, 0.4], color: [[30.0, 0.0, 0.0, 1.0], [30.0, 0.0, 0.0, 1.0]], stretch: 0.0, lit: 0.0, additive: true, soft: 0.0, refract: 0.0 };
    let id = r.add_particles(16, look, forces);
    let green = r.add_particles(256, Look { color: [[0.0, 30.0, 0.0, 1.0], [0.0, 30.0, 0.0, 1.0]], ..look }, Forces { accel: [0.0; 3], ..Forces::default() });
    setup(&mut r, id, green);
    let v = view();
    r.frame(Some(&v), None, None).expect("frame");
    r.emit_particles(id, &[spawn]);
    for k in 0..frames { r.advance_particles(DT); r.frame(Some(&v), None, (k + 1 == frames).then_some(out.as_path())).expect("frame"); }
    let img = image::open(&out).expect("shot").to_rgba8();
    let (mut sx, mut sy, mut n, mut g, mut gx, mut gy) = (0.0, 0.0, 0.0, 0, 0.0, 0.0);
    for (x, y, p) in img.enumerate_pixels() {
        if p[0] > 150 && p[1] < 80 { sx += x as f32; sy += y as f32; n += 1.0; }
        if p[1] > 150 && p[0] < 80 { g += 1; gx += x as f32; gy += y as f32; }
    }
    *GREEN_AT.lock().unwrap_or_else(|e| e.into_inner()) = (g > 0).then(|| (gx / g as f32, gy / g as f32));
    ((n > 0.0).then(|| (sx / n, sy / n)), g)
}

fn project(p: Vec3) -> (f32, f32) {
    let c = view().view_proj * p.extend(1.0);
    ((c.x / c.w * 0.5 + 0.5) * W as f32, (0.5 - c.y / c.w * 0.5) * H as f32)
}

fn near(got: Option<(f32, f32)>, want: Vec3, what: &str) {
    let (g, w) = (got.unwrap_or_else(|| panic!("{what}: particle not drawn")), project(want));
    let d = ((g.0 - w.0).powi(2) + (g.1 - w.1).powi(2)).sqrt();
    eprintln!("{what}: drawn at ({:.1}, {:.1}), expected ({:.1}, {:.1}), {d:.2} px", g.0, g.1, w.0, w.1);
    assert!(d < 2.5, "{what}: {d:.2} px from the analytic position");
}

#[test]
fn ballistic_arc() {
    // 1 s of flight: the integrator is semi-implicit Euler, so after n steps z = z0 + vz t − g dt² n(n+1)/2
    let (n, g) = (60u32, 9.81);
    let t = n as f32 * DT;
    let want = Vec3::new(-4.0 + 5.0 * t, 0.0, 1.0 + 8.0 * t - g * DT * DT * (n * (n + 1)) as f32 / 2.0);
    near(glow_after(Spawn { pos: [-4.0, 0.0, 1.0], vel: [5.0, 0.0, 8.0], life: 5.0, size: 1.0 }, Forces::default(), n), want, "ballistic");
}

#[test]
fn drag_toward_wind() {
    // No gravity, drag 2/s toward a 3 m/s wind: v_n = w + (v0 − w) e^{−k dt n}, position sums the per-step velocities
    let (n, k, w, v0) = (60u32, 2.0f32, 3.0f32, -2.0f32);
    let x: f32 = (1..=n).map(|i| (w + (v0 - w) * (-k * DT * i as f32).exp()) * DT).sum();
    let f = Forces { accel: [0.0; 3], wind: [w, 0.0, 0.0], drag: k, floor: None, drag_quad: 0.0, breakup: None };
    near(glow_after(Spawn { pos: [0.0, 0.0, 3.0], vel: [v0, 0.0, 0.0], life: 5.0, size: 1.0 }, f, n), Vec3::new(x, 0.0, 3.0), "drag");
}

#[test]
fn floor_kills_and_life_ends() {
    let f = Forces { floor: Some((0.5, 0.0)), ..Forces::default() };
    assert!(glow_after(Spawn { pos: [0.0, 0.0, 1.0], vel: [0.0; 3], life: 5.0, size: 1.0 }, f, 60).is_none(), "a particle that reaches a killing floor must vanish");
    assert!(glow_after(Spawn { pos: [0.0, 0.0, 3.0], vel: [0.0; 3], life: 0.5, size: 1.0 }, Forces { accel: [0.0; 3], ..Forces::default() }, 60).is_none(), "a particle past its life must vanish");
    assert!(glow_after(Spawn { pos: [0.0, 0.0, 3.0], vel: [0.0; 3], life: 2.0, size: 1.0 }, Forces { accel: [0.0; 3], ..Forces::default() }, 60).is_some(), "a living particle must be drawn");
}

#[test]
fn floor_bounce() {
    // Dropped from 2 m with full bounce: it must stay above the floor and still be drawn after 2 s
    let f = Forces { floor: Some((0.0, 1.0)), ..Forces::default() };
    let p = glow_after(Spawn { pos: [0.0, 0.0, 2.0], vel: [0.0; 3], life: 5.0, size: 1.0 }, f, 120).expect("bouncing particle drawn");
    assert!(p.1 <= project(Vec3::new(0.0, 0.0, 0.0)).1 + 2.0, "bouncing particle went below the floor");
}

/// A wall at x = 2 facing −x, 2 m wide (y) and 2 m tall around z = 3
fn wall(bounce: f32, splash: bool) -> Plane {
    Plane { point: [2.0, 0.0, 3.0], normal: [-1.0, 0.0, 0.0], bounce, friction: 0.0, rect: Some(([0.0, 1.0, 0.0], 1.0, 1.0)), splash }
}
const NO_G: Forces = Forces { accel: [0.0; 3], wind: [0.0; 3], drag: 0.0, floor: None, drag_quad: 0.0, breakup: None };

#[test]
fn wall_kills_inside_its_rectangle_only() {
    let hit = Spawn { pos: [0.0, 0.0, 3.0], vel: [4.0, 0.0, 0.0], life: 5.0, size: 1.0 };
    let (p, _) = glow_with(hit, NO_G, 60, |r, id, _| r.set_particle_planes(id, &[wall(0.0, false)]));
    assert!(p.is_none(), "a particle flying into the wall must vanish");
    // Passing beside the rectangle (y = 1.5) it flies on to x = 4
    let miss = Spawn { pos: [0.0, 1.5, 3.0], vel: [4.0, 0.0, 0.0], life: 5.0, size: 1.0 };
    let (p, _) = glow_with(miss, NO_G, 60, |r, id, _| r.set_particle_planes(id, &[wall(0.0, false)]));
    near(p, Vec3::new(4.0, 1.5, 3.0), "beside the wall");
}

#[test]
fn wall_bounce_reflects() {
    // 4 m/s toward the wall 2 m away, full bounce: after 1 s it is back at x = 0 (0.5 s each way)
    let s = Spawn { pos: [0.0, 0.0, 3.0], vel: [4.0, 0.0, 0.0], life: 5.0, size: 1.0 };
    let (p, _) = glow_with(s, NO_G, 60, |r, id, _| r.set_particle_planes(id, &[wall(1.0, false)]));
    near(p, Vec3::new(0.0, 0.0, 3.0), "bounced");
}

#[test]
fn splash_spawns_into_the_target() {
    let s = Spawn { pos: [0.0, 0.0, 3.0], vel: [4.0, 0.0, 0.0], life: 5.0, size: 1.0 };
    let splash = |into| Splash { count: 8.0, speed: [0.25, 0.5], life: [3.0, 3.0], ..Splash::new(into) };
    let (p, g) = glow_with(s, NO_G, 60, |r, id, green| { r.set_particle_planes(id, &[wall(0.0, true)]); r.set_particle_splash(id, &[splash(green)]); });
    assert!(p.is_none(), "the hitting particle must vanish");
    assert!(g > 50, "splash particles must be drawn ({g} green pixels)");
    // Without the splash flag on the plane nothing is thrown
    let (_, g) = glow_with(s, NO_G, 60, |r, id, green| { r.set_particle_planes(id, &[wall(0.0, false)]); r.set_particle_splash(id, &[splash(green)]); });
    assert_eq!(g, 0, "a plane without splash must not throw particles");
}

/// Two kinds of splash into one system: both arrive (small and far apart, so the pixels count the particles)
#[test]
fn two_splashes_into_the_same_target() {
    let s = Spawn { pos: [0.0, 0.0, 3.0], vel: [4.0, 0.0, 0.0], life: 5.0, size: 1.0 };
    let thrown = |counts: &[f32]| glow_with(s, NO_G, 45, |r, id, green| {
        r.set_particle_planes(id, &[wall(0.0, true)]);
        let k: Vec<Splash> = counts.iter().map(|c| Splash { count: *c, spread: 1.2, speed: [0.5, 1.0], life: [3.0, 3.0], size: [0.4, 0.4], ..Splash::new(green) }).collect();
        r.set_particle_splash(id, &k);
    }).1;
    let (one, two) = (thrown(&[4.0]), thrown(&[4.0, 12.0]));
    eprintln!("one splash {one}, two splashes {two} green pixels");
    assert!(one > 0 && two > one * 2, "the second splash must add particles ({one} then {two} green pixels)");
}

#[test]
fn quadratic_drag_after_breakup() {
    // No gravity, 10 m/s along x, k = 0.5/m. No drag until 2 m flown (before = 0, no kick), then v ← v / (1 + k v dt)
    let (k, brk, n) = (0.5f32, 2.0f32, 60u32);
    let (mut x, mut v, mut d) = (-4.0f32, 10.0f32, 0.0f32);
    for _ in 0..n {
        if d >= brk { v /= 1.0 + k * v * DT; }
        d += v * DT; x += v * DT;
    }
    let f = Forces { accel: [0.0; 3], drag_quad: k, breakup: Some(Breakup { distance: brk, before: 0.0, kick: 0.0 }), ..Forces::default() };
    near(glow_after(Spawn { pos: [-4.0, 0.0, 3.0], vel: [10.0, 0.0, 0.0], life: 5.0, size: 1.0 }, f, n), Vec3::new(x, 0.0, 3.0), "quadratic drag");
}

#[test]
fn crown_splash_stays_on_the_surface() {
    // Thrown along the wall only (no speed off it, no gravity): the splash spreads around the hit point, its centroid stays there
    let s = Spawn { pos: [0.0, 0.0, 3.0], vel: [4.0, 0.0, 0.0], life: 5.0, size: 1.0 };
    let crown = |into| Splash { count: 24.0, speed: [0.2, 0.3], along: 1.0, life: [3.0, 3.0], size: [0.4, 0.4], ..Splash::new(into) };
    // Seen along +y the wall plane is edge-on: a crown that stays in it draws as a short vertical line at x = 1.99
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (_, g) = glow_inner(s, NO_G, 45, |r, id, green| { r.set_particle_planes(id, &[wall(0.0, true)]); r.set_particle_splash(id, &[crown(green)]); });
    assert!(g > 10, "crown particles must be drawn ({g} green pixels)");
    let at = *GREEN_AT.lock().unwrap_or_else(|e| e.into_inner());
    near(at, Vec3::new(1.99, 0.0, 3.0), "crown centroid");
}
