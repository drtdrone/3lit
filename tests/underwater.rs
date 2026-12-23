//! View from below the water: Snell's window is as wide as the critical angle, light is lost along the line of sight as given, the open sea
//! turns the view by itself, and from above (or inside a dry hull) nothing changes.
//!   cargo test --release --test underwater
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};
use trilit::sea::{Sea, SeaHole};
use trilit::underwater::Underwater;

const W: u32 = 800;

fn look(eye: Vec3, fwd: Vec3, up: Vec3, fov: f32) -> View {
    let fov = fov.to_radians();
    View { view_proj: Mat4::perspective_infinite_reverse_rh(fov, 1.0, 0.05) * Mat4::look_to_rh(eye, fwd, up), eye, fwd, focus: eye, fov_y: fov }
}
/// White and black unlit plates side by side, `d` metres north of the origin at 2 m depth
fn scene(d: f32) -> Scene {
    let plate = |name: &str, x: f32, c: f32| {
        let v = |a: f32, b: f32| Vertex { pos: [x + a, d, -2.0 + b], nrm: [0.0, -1.0, 0.0], uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] };
        Part::new(name, vec![v(-0.5, -0.5), v(0.5, -0.5), v(0.5, 0.5), v(-0.5, 0.5)], vec![0, 1, 2, 0, 2, 3], Material { base: [c, c, c, 1.0], unlit: true, double: true, ..Default::default() }, vec![Mat4::IDENTITY])
    };
    Scene { env: Some(Env::default()), parts: vec![plate("white", -0.5, 0.8), plate("black", 0.5, 0.0)], ..Default::default() }
}
fn renderer(sc: &Scene) -> Renderer {
    let mut opt = Options::default();
    opt.tune.msaa = Some(false);
    let mut r = Renderer::new_headless((W, W), &opt).expect("renderer");
    r.water = [3.0, 0.0, 0.0];
    r.set_scene(sc);
    r
}
fn shoot(r: &mut Renderer, v: &View, tag: &str) -> image::RgbaImage {
    let out = std::env::temp_dir().join(format!("trilit_underwater_{tag}.png"));
    r.frame(Some(v), None, None).expect("frame");
    r.frame(Some(v), None, Some(out.as_path())).expect("frame");
    image::open(&out).expect("read shot").to_rgba8()
}
fn linear(c: u8) -> f32 { let x = c as f32 / 255.0; if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) } }
/// Mean linear colour of a square of 2 `r` + 1 pixels
fn mean(img: &image::RgbaImage, x: u32, y: u32, r: u32) -> [f32; 3] {
    let mut s = [0.0; 3];
    for j in y - r..=y + r { for i in x - r..=x + r { for k in 0..3 { s[k] += linear(img.get_pixel(i, j)[k]); } } }
    s.map(|v| v / ((2 * r + 1) * (2 * r + 1)) as f32)
}
fn differs(a: &image::RgbaImage, b: &image::RgbaImage) -> usize { a.pixels().zip(b.pixels()).filter(|(a, b)| (0..3).any(|k| a[k].abs_diff(b[k]) > 1)).count() }

#[test]
fn window_has_the_critical_angle() {
    let mut r = renderer(&scene(500.0));
    r.set_sea(Some(&Sea { turbidity: 0.0, ..Default::default() }));
    // Straight up from 1 m: brightness by angle from the vertical, halfway between the window and the mirrored deep
    let img = shoot(&mut r, &look(Vec3::new(0.0, 0.0, -1.0), Vec3::Z, Vec3::Y, 130.0), "window");
    let f = W as f32 * 0.5 / 65f32.to_radians().tan();
    let ring = |deg: f32| (0..180).map(|a| {
        let (s, c) = (a as f32 * 2.0).to_radians().sin_cos();
        let q = f * deg.to_radians().tan();
        linear(img.get_pixel((W as f32 * 0.5 + q * c) as u32, (W as f32 * 0.5 + q * s) as u32)[2])
    }).sum::<f32>() / 180.0;
    let (inside, outside) = (ring(38.0), ring(58.0));
    assert!(inside > 2.0 * outside, "window {inside}, deep {outside}");
    let edge = (380..580).map(|d| d as f32 * 0.1).find(|&d| ring(d) < 0.5 * (inside + outside)).expect("edge");
    assert!((edge - 48.6).abs() < 2.5, "rim of the window at {edge} degrees");
}

#[test]
fn light_is_lost_along_the_view() {
    let w = Underwater { level: 0.0, waves: 0.0, attenuation: [0.5, 0.2, 0.1], scatter: [0.0, 0.1, 0.1], shafts: 0.0 };
    for d in [2.0f32, 6.0] {
        let mut r = renderer(&scene(d));
        r.set_underwater(Some(w));
        let v = look(Vec3::new(0.0, 0.0, -2.0), Vec3::Y, Vec3::Z, 50.0);
        let img = shoot(&mut r, &v, "loss");
        let px = |x: f32| { let q = v.view_proj * Vec3::new(x, d, -2.0).extend(1.0); ((q.x / q.w * 0.5 + 0.5) * W as f32) as u32 };
        let (a, b) = (mean(&img, px(-0.5), W / 2, 8), mean(&img, px(0.5), W / 2, 8));
        // The light the water adds is the same in front of both
        for k in 0..3 {
            let want = 0.8 * (-w.attenuation[k] * d).exp();
            assert!((a[k] - b[k] - want).abs() < 0.02, "{d} m, channel {k}: {} instead of {want}", a[k] - b[k]);
        }
        assert!(b[1] > 0.005, "water without a glow: {b:?}");
    }
}

#[test]
fn nothing_changes_above_or_in_a_hull() {
    let v = look(Vec3::new(0.0, 0.0, 1.5), Vec3::new(0.0, 1.0, -0.2).normalize(), Vec3::Z, 60.0);
    let mut r = renderer(&scene(6.0));
    let dry = shoot(&mut r, &v, "dry");
    r.set_underwater(Some(Underwater::lake(0.0, 0.5)));
    assert_eq!(differs(&dry, &shoot(&mut r, &v, "above")), 0, "water below the camera changed the picture");
    r.set_underwater(Some(Underwater::lake(2.0, 0.5)));
    assert!(differs(&dry, &shoot(&mut r, &v, "in")) > 10_000, "no water over the camera");
    r.set_underwater(None);
    // The open sea by itself, and a hull around the camera that keeps it dry
    let deep = look(Vec3::new(0.0, 0.0, -2.0), Vec3::Y, Vec3::Z, 60.0);
    let dry = shoot(&mut r, &deep, "dry2");
    let mut sea = Sea::default();
    r.set_sea(Some(&sea));
    assert!(differs(&dry, &shoot(&mut r, &deep, "sea")) > 10_000, "the sea did not turn the view");
    sea.holes.push(SeaHole { center: [0.0, 0.0], half: [2000.0, 2000.0], yaw: 0.3, foam: 0.0, foam_width: 1.0 });
    r.set_sea(Some(&sea));
    let hull = shoot(&mut r, &deep, "hull");
    assert!(mean(&dry, 200, 600, 8)[1] == mean(&hull, 200, 600, 8)[1], "water inside the hull");
}

/// The surface ends some kilometres off, a hair above the horizon: no sky shows in the gap
#[test]
fn no_sky_at_the_horizon() {
    let mut r = renderer(&scene(500.0));
    for depth in [3.0f32, 7.0, 25.0] {
        r.set_sea(Some(&Sea { turbidity: 0.05, ..Default::default() }));
        let img = shoot(&mut r, &look(Vec3::new(0.0, 0.0, -depth), Vec3::new(0.0, 1.0, 0.01).normalize(), Vec3::Z, 40.0), "horizon");
        for x in [40u32, 400, 760] {
            let lum = |y: u32| mean(&img, x, y, 0).iter().sum::<f32>();
            for y in 300..500 { assert!(lum(y) < 1.5 * lum(y - 4).min(lum(y + 4)) + 0.02, "bright row {y} at {x}, {depth} m down"); }
        }
    }
}
