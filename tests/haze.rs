//! `Env::haze`: far ground melts into the sky behind it in every bearing, the edge of the drawn world does not show, and fog that thins
//! with height matches the integral along the ray; without it (or with its default) the picture stays the same.
//!   cargo test --release --test haze
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Haze, Material, NightSky, Part, Scene, Vertex};

const W: u32 = 320;
const H: u32 = 240;
/// Half size of the drawn world [m]
const EDGE: f32 = 8000.0;

fn quad(a: Vec3, u: Vec3, v: Vec3) -> (Vec<Vertex>, Vec<u32>) {
    let n = u.cross(v).normalize();
    ([a, a + u, a + u + v, a + v].iter().map(|p| Vertex { pos: (*p).into(), nrm: n.into(), uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] }).collect(), vec![0, 1, 2, 0, 2, 3])
}
fn dark() -> Material { Material { base: [0.02, 0.05, 0.02, 1.0], unlit: true, ..Default::default() } }
/// Dark ground out to EDGE, or a dark board `at` m ahead (+y)
fn ground() -> Part { let (v, i) = quad(Vec3::new(-EDGE, -EDGE, 0.0), Vec3::X * 2.0 * EDGE, Vec3::Y * 2.0 * EDGE); Part::new("ground", v, i, dark(), vec![Mat4::IDENTITY]) }
fn board(at: f32, z: f32) -> Part { let (v, i) = quad(Vec3::new(-at, at, z - at), Vec3::X * 2.0 * at, Vec3::Z * 2.0 * at); Part::new("board", v, i, Material { base: [0.0, 0.0, 0.0, 1.0], double: true, ..dark() }, vec![Mat4::IDENTITY]) }
/// Low sun toward +y
fn env(haze: Option<Haze>) -> Env {
    Env { sun_dir: Vec3::new(0.0, 1.0, 0.08).normalize().into(), shadow: false, fog_mode: 2, fog: [0.55, 0.7, 0.88], fog_a: 1.0e-4, haze,
          night: Some(NightSky { night_w: 0.6, glow: [0.9, 0.35, 0.1], city_glow: [0.1, 0.06, 0.03], stars: 0.0, milky_way: 0.0, ..NightSky::default() }), ..Env::default() }
}
fn shot(env: Env, part: Part, eye: Vec3, yaw: f32, pitch: f32, tag: &str) -> image::RgbaImage {
    let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    r.set_scene(&Scene { env: Some(env), parts: vec![part], ..Default::default() });
    let fwd = Vec3::new(yaw.sin() * pitch.cos(), yaw.cos() * pitch.cos(), pitch.sin());
    let v = View { view_proj: Mat4::perspective_infinite_reverse_rh(0.6, W as f32 / H as f32, 0.1) * Mat4::look_to_rh(eye, fwd, Vec3::Z), eye, fwd, focus: eye + fwd * 30.0, fov_y: 0.6 };
    let out = std::env::temp_dir().join(format!("trilit_haze_{tag}.png"));
    r.frame(Some(&v), None, Some(&out)).expect("frame");
    image::open(&out).expect("read shot").to_rgba8()
}
fn lin(v: u8) -> f32 { let c = v as f32 / 255.0; if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) } }
/// Largest step between neighbouring rows from the horizon down to where the ground is EDGE away (0..255): the edge of the world is a
/// line in there. `eye` m above the ground, pitch as in `shot`
fn step(img: &image::RgbaImage, eye: f32, pitch: f32) -> i32 {
    let row = |down: f32| 0.5 * H as f32 + 0.5 * H as f32 / 0.3f32.tan() * (down + pitch).tan();
    let (y0, y1) = (row(0.0) as u32 - 1, row((eye / EDGE).atan()) as u32 + 1);
    (0..W).step_by(16).flat_map(|x| (y0..=y1).map(move |y| (x, y))).map(|(x, y)| { let (a, b) = (img.get_pixel(x, y - 1), img.get_pixel(x, y)); (0..3).map(|c| (a[c] as i32 - b[c] as i32).abs()).max().unwrap() }).max().unwrap()
}

#[test]
fn default_changes_nothing() {
    let eye = Vec3::new(0.0, 0.0, 300.0);
    assert!(shot(env(None), ground(), eye, 0.0, -0.05, "none") == shot(env(Some(Haze::default())), ground(), eye, 0.0, -0.05, "default"));
}

#[test]
fn the_edge_of_the_world_melts_into_the_sky() {
    let eye = Vec3::new(0.0, 0.0, 300.0);
    // toward the low sun, across it, away from it: the sky at the horizon has a different colour in each
    for (k, yaw) in [0.0f32, 1.2, std::f32::consts::PI].into_iter().enumerate() {
        let flat = step(&shot(env(None), ground(), eye, yaw, -0.02, &format!("flat{k}")), 300.0, -0.02);
        let hazy = step(&shot(env(Some(Haze { sky: 1.0, end: EDGE, ..Default::default() })), ground(), eye, yaw, -0.02, &format!("hazy{k}")), 300.0, -0.02);
        eprintln!("bearing {yaw:.1}: largest row step {flat} without, {hazy} with haze");
        assert!(flat > 12, "the edge should show without haze ({flat})");
        assert!(hazy <= 6, "a line shows at the horizon ({hazy})");
    }
}

/// A black board: what shows is the fog alone, white fog so the share reads directly
#[test]
fn density_falls_with_height() {
    let (sigma, hs, base, at) = (4.0e-4f32, 500.0f32, 50.0f32, 2000.0f32);
    for (k, (z, pitch)) in [(50.0f32, 0.0f32), (1000.0, 0.0), (1000.0, -0.3), (200.0, 0.25)].into_iter().enumerate() {
        let e = Env { fog: [1.0; 3], fog_a: sigma, night: None, haze: Some(Haze { height: hs, base, ..Default::default() }), ..env(None) };
        let img = shot(e, board(at, z), Vec3::new(0.0, 0.0, z), 0.0, pitch, &format!("height{k}"));
        let got = lin(img.get_pixel(W / 2, H / 2)[0]);
        // numeric integral along the ray through the picture centre
        let len = at / pitch.cos();
        let n = 2000;
        let tau: f32 = (0..n).map(|i| { let s = (i as f32 + 0.5) / n as f32 * len; sigma * (-(z + s * pitch.sin() - base) / hs).exp() }).sum::<f32>() * len / n as f32;
        let want = 1.0 - (-tau).exp();
        eprintln!("eye {z} m, pitch {pitch}: fog {got:.3}, integral {want:.3}");
        assert!((got - want).abs() < 0.012, "eye {z} m, pitch {pitch}: fog {got:.3}, integral {want:.3}");
    }
}
