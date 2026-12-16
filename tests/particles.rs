//! GPU particle checks through rendered images: a single glowing particle must be drawn where its
//! analytic trajectory puts it (gravity, drag toward the wind, floor bounce, death at end of life).
//!   cargo test --release --test particles
use glam::{Mat4, Vec3};
use std::sync::Mutex;
use trilit::particles::{Forces, Look, Spawn};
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
fn glow_after(spawn: Spawn, forces: Forces, frames: u32) -> Option<(f32, f32)> {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let out = std::env::temp_dir().join(format!("trilit_particles_{}.png", std::process::id()));
    let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    r.set_scene(&scene());
    let look = Look { size: [0.4, 0.4], color: [[30.0, 0.0, 0.0, 1.0], [30.0, 0.0, 0.0, 1.0]], stretch: 0.0, lit: 0.0, additive: true };
    let id = r.add_particles(16, look, forces);
    let v = view();
    r.frame(Some(&v), None, None).expect("frame");
    r.emit_particles(id, &[spawn]);
    for k in 0..frames { r.advance_particles(DT); r.frame(Some(&v), None, (k + 1 == frames).then_some(out.as_path())).expect("frame"); }
    let img = image::open(&out).expect("shot").to_rgba8();
    let (mut sx, mut sy, mut n) = (0.0, 0.0, 0.0);
    for (x, y, p) in img.enumerate_pixels() {
        if p[0] > 150 && p[1] < 80 { sx += x as f32; sy += y as f32; n += 1.0; }
    }
    (n > 0.0).then(|| (sx / n, sy / n))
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
    let f = Forces { accel: [0.0; 3], wind: [w, 0.0, 0.0], drag: k, floor: None };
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
