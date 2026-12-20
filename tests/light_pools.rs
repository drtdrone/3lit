//! Light pools (`Renderer::add_light_pools`): a camera 30 m above a black floor looking straight down.
//! - the falloff follows `max((exp(−2.2 (r/R)²) − 0.11) / 0.89, 0)`: half brightness at about 0.52 R from the centre, dark past R
//! - a pool lying a little under the surface (3 cm) is still drawn (pulled toward the camera), an object above it hides it
//! - a channel at gain 0 draws nothing (the frame is the same as without the batch), gain and per-pool intensity scale it
//!   cargo test --release --test light_pools
use glam::{Mat4, Vec3};
use trilit::lightpools::LightPool;
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Material, Part, Scene, Vertex};

const W: u32 = 320;
const H: u32 = 320;
const FOV: f32 = 0.9;
const EYE: f32 = 30.0;
const R: f32 = 5.0;

fn quad(name: &str, a: Vec3, u: Vec3, v: Vec3, m: Material) -> Part {
    let n = u.cross(v).normalize();
    let vs = [a, a + u, a + u + v, a + v].iter().map(|p| Vertex { pos: (*p).into(), nrm: n.into(), uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] }).collect();
    Part::new(name, vs, vec![0, 1, 2, 0, 2, 3], m, vec![Mat4::IDENTITY])
}

fn black() -> Material { Material { base: [0.0, 0.0, 0.0, 1.0], unlit: true, ..Default::default() } }

/// Black floor at z = 0; with `cover`, a black board 10 m up over x > 2 m (seen from 30 m up it covers floor points past x = 3 m)
fn scene(cover: bool) -> Scene {
    let mut sc = Scene::default();
    sc.parts.push(quad("floor", Vec3::new(-500.0, -500.0, 0.0), Vec3::X * 1000.0, Vec3::Y * 1000.0, black()));
    if cover { sc.parts.push(quad("board", Vec3::new(2.0, -50.0, 10.0), Vec3::X * 50.0, Vec3::Y * 100.0, black())); }
    sc
}

/// Straight down, image up = +y, image right = +x
fn view() -> View {
    let eye = Vec3::new(0.0, 0.0, EYE);
    let fwd = -Vec3::Z;
    let proj = Mat4::perspective_infinite_reverse_rh(FOV, W as f32 / H as f32, 0.1);
    View { view_proj: proj * Mat4::look_to_rh(eye, fwd, Vec3::Y), eye, fwd, focus: Vec3::ZERO, fov_y: FOV }
}
/// Pixels per metre on the floor
fn ppm() -> f32 { H as f32 / (2.0 * (FOV * 0.5).tan()) / EYE }

/// Linear red per pixel
fn shot(r: &mut Renderer, name: &str) -> Vec<f64> {
    let out = std::env::temp_dir().join(format!("trilit_lightpools_{name}.png"));
    r.frame(Some(&view()), None, Some(&out)).expect("frame");
    let img = image::open(&out).expect("read shot").to_rgba8();
    let lin = |v: u8| { let c = v as f64 / 255.0; if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) } };
    img.pixels().map(|p| { assert!(p[0] < 250, "clipped at 8 bits"); lin(p[0]) }).collect()
}
/// Mean linear red in a 3x3 block around floor point (x, y) [m]
fn at(img: &[f64], x: f32, y: f32) -> f64 {
    let (cx, cy) = ((W as f32 / 2.0 + x * ppm()) as i32, (H as f32 / 2.0 - y * ppm()) as i32);
    let mut s = 0.0;
    for dy in -1..=1 { for dx in -1..=1 { s += img[((cy + dy) as u32 * W + (cx + dx) as u32) as usize]; } }
    s / 9.0
}
fn sum(img: &[f64]) -> f64 { img.iter().sum() }

fn renderer(cover: bool) -> Renderer {
    let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    r.set_scene(&scene(cover));
    r
}
fn red(z: f32) -> LightPool { LightPool { pos: [0.0, 0.0, z], normal: [0.0, 0.0, 1.0], radius: R, color: [0.5, 0.0, 0.0], intensity: 1.0 } }

#[test]
fn gaussian_falloff() {
    let mut r = renderer(false);
    assert_eq!(sum(&shot(&mut r, "base")), 0.0, "background not black");
    r.add_light_pools(&[red(0.0)], 0);
    let img = shot(&mut r, "falloff");
    let c = at(&img, 0.0, 0.0);
    let f = |t: f64| ((-2.2 * t * t).exp() - 0.11) / 0.89;
    assert!((c - 0.5).abs() < 0.03, "centre {c}");
    for t in [0.3f64, 0.5, 0.7] {
        let v = at(&img, 0.0, t as f32 * R) / c;
        assert!((v - f(t)).abs() < 0.04, "at {t} R: {v} (want {})", f(t));
        let v = at(&img, -(t as f32) * R, 0.0) / c;
        assert!((v - f(t)).abs() < 0.04, "at -{t} R on x: {v}");
    }
    for (x, y) in [(1.1 * R, 0.0), (0.0, -1.1 * R), (0.8 * R, 0.8 * R)] { assert!(at(&img, x, y) < 1e-3, "light past the edge at ({x}, {y})"); }
}

#[test]
fn pulled_over_surface_and_hidden_by_objects() {
    let mut r = renderer(true);
    // 5 cm below the floor (3 cm after the 2 cm lift): only the pull toward the camera keeps it visible
    r.add_light_pools(&[red(-0.05)], 0);
    let img = shot(&mut r, "pull");
    assert!(at(&img, -1.0, 0.0) > 0.3, "pool under the surface not pulled over it: {}", at(&img, -1.0, 0.0));
    // The board hides the pool beyond floor x = 3 m (its edge at x = 2 m, 10 m up, projects there from 30 m)
    assert!(at(&img, 3.4, 0.0) < 1e-3, "pool drawn over the board: {}", at(&img, 3.4, 0.0));
    assert!(at(&img, 2.6, 0.0) > 1e-3, "pool before the board edge missing");
}

#[test]
fn channel_gain_and_intensity() {
    let mut r = renderer(false);
    let base = shot(&mut r, "ch_base");
    let id = r.add_light_pools(&[red(0.0), LightPool { pos: [-12.0, 0.0, 0.0], ..red(0.0) }], 5);
    let one = at(&shot(&mut r, "ch_on"), 0.0, 0.0);
    r.set_glow_gain(5, 0.0);
    assert_eq!(shot(&mut r, "ch_off"), base, "channel at gain 0 still drawn");
    r.set_glow_gain(5, 0.5);
    let half = at(&shot(&mut r, "ch_half"), 0.0, 0.0);
    assert!((half / one - 0.5).abs() < 0.03, "gain 0.5: {}", half / one);
    r.set_glow_gain(5, 1.0);
    assert!(r.update_light_pool_intensity(id, 1, &[0.25]));
    assert!(!r.update_light_pool_intensity(id, 1, &[1.0, 1.0]), "range past the end accepted");
    let img = shot(&mut r, "ch_int");
    assert!((at(&img, 0.0, 0.0) / one - 1.0).abs() < 0.03, "first pool changed");
    assert!((at(&img, -12.0, 0.0) / one - 0.25).abs() < 0.03, "second pool intensity: {}", at(&img, -12.0, 0.0) / one);
    r.remove_light_pools(id);
    assert_eq!(shot(&mut r, "ch_removed"), base, "removed batch still drawn");
}
