//! Open sea (`set_sea`): the drawn surface is the one `Sea::height` gives, to a centimetre within 50 m of the camera, also far from the
//! world origin and on a curved earth; holes stay dry; the sea survives a new scene and goes away again.
//!   cargo test --release --test open_sea
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};
use trilit::sea::{Sea, SeaHole, SeaWave};

const W: u32 = 1600;

/// Small red plate lying in the surface at (x, y), `up` metres above it
fn plate(s: &Sea, x: f32, y: f32, up: f32) -> Mat4 {
    let (d, z) = (0.05, s.height(x, y));
    let n = Vec3::new(s.height(x - d, y) - s.height(x + d, y), s.height(x, y - d) - s.height(x, y + d), 2.0 * d).normalize();
    let a = Vec3::Y.cross(n).normalize();
    Mat4::from_cols((a * 0.3).extend(0.0), (n.cross(a) * 0.3).extend(0.0), n.extend(0.0), (Vec3::new(x, y, z) + n * up).extend(1.0))
}
fn scene(plates: Vec<Mat4>) -> Scene {
    let q = |x: f32, y: f32| Vertex { pos: [x, y, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] };
    let mat = Material { base: [1.0, 0.0, 0.0, 1.0], unlit: true, double: true, ..Default::default() };
    let part = Part::new("plates", vec![q(-0.5, -0.5), q(0.5, -0.5), q(0.5, 0.5), q(-0.5, 0.5)], vec![0, 1, 2, 0, 2, 3], mat, plates);
    Scene { env: Some(Env::default()), parts: vec![part], ..Default::default() }
}
/// Looking straight down from 60 m
fn down(at: [f32; 2], sea: &Sea) -> View {
    let eye = Vec3::new(at[0], at[1], sea.height(at[0], at[1]) + 60.0);
    let fov = 84f32.to_radians();
    View { view_proj: Mat4::perspective_infinite_reverse_rh(fov, 1.0, 0.1) * Mat4::look_to_rh(eye, -Vec3::Z, Vec3::Y), eye, fwd: -Vec3::Z, focus: eye, fov_y: fov }
}
fn renderer() -> Renderer {
    let mut opt = Options::default();
    opt.tune.msaa = Some(false);
    Renderer::new_headless((W, W), &opt).expect("renderer")
}
fn red(img: &image::RgbaImage, v: &View, p: Vec3) -> bool {
    let q = v.view_proj * p.extend(1.0);
    let c = img.get_pixel(((q.x / q.w * 0.5 + 0.5) * W as f32) as u32, ((0.5 - q.y / q.w * 0.5) * W as f32) as u32);
    c[0] as i32 > c[1] as i32 + 60
}
fn shoot(r: &mut Renderer, v: &View, tag: &str) -> image::RgbaImage {
    let out = std::env::temp_dir().join(format!("trilit_open_sea_{tag}.png"));
    r.frame(Some(v), None, None).expect("frame");
    r.frame(Some(v), None, Some(out.as_path())).expect("frame");
    image::open(&out).expect("read shot").to_rgba8()
}
/// 21 waves from 90 m down to 2.25 m, at time `t` in a world whose origin lies at `o`
fn sea(t: f64, o: [f64; 2]) -> Sea {
    let mut s = Sea::default();
    s.set_mean(2.0, [7.85e-8, 0.0, 7.85e-8], o);
    for i in 0..21 {
        let len = 90.0 * (2.25f64 / 90.0).powf(i as f64 / 20.0);
        let k = std::f64::consts::TAU / len;
        let a = i as f64 * 0.7;
        s.waves.push(SeaWave::at([a.cos(), a.sin()], k, (9.81 * k).sqrt(), (0.05 / k).min(0.4), i as f64 * 1.9, t, o));
    }
    s
}

#[test]
fn surface_is_where_the_formula_puts_it() {
    let mut r = renderer();
    // At the origin, and in a world drawn 25 km from it after an hour
    for (tag, at, t, o) in [("near", [0.0f32, 0.0f32], 3.0, [0.0, 0.0]), ("far", [20_000.0, -15_000.0], 3600.0, [31_000.0, 4_000.0])] {
        let s = sea(t, o);
        let (mut mats, mut pts) = (vec![], vec![]);
        for i in 0..160 {
            let (a, d) = (i as f32 * 2.399963, 50.0 * ((i as f32 + 0.5) / 160.0).sqrt());
            let (x, y) = (at[0] + d * a.cos(), at[1] + d * a.sin());
            let up = if i % 2 == 0 { 0.01 } else { -0.01 };
            let m = plate(&s, x, y, up);
            pts.push((m.w_axis.truncate(), up > 0.0));
            mats.push(m);
        }
        r.set_scene(&scene(mats));
        r.set_sea(Some(&s));
        let v = down(at, &s);
        let img = shoot(&mut r, &v, tag);
        let wrong: Vec<_> = pts.iter().filter(|(p, above)| red(&img, &v, *p) != *above).collect();
        assert!(wrong.is_empty(), "{tag}: {} of {} plates on the wrong side: {:?}", wrong.len(), pts.len(), &wrong[..wrong.len().min(6)]);
    }
}

#[test]
fn holes_are_dry_and_the_sea_can_go() {
    let mut r = renderer();
    let mut s = sea(1.0, [0.0; 2]);
    let (a, b) = (Vec3::new(10.0, 4.0, 0.0), Vec3::new(-10.0, 4.0, 0.0));
    let floor = |p: Vec3| Mat4::from_translation(Vec3::new(p.x, p.y, -3.0));
    // `a` lies near the end of the turned hole, where the hole turned the other way would miss it
    s.holes.push(SeaHole { center: [8.0, 2.0], half: [4.0, 1.0], yaw: std::f32::consts::FRAC_PI_4, foam: 0.5, foam_width: 1.0 });
    r.set_sea(Some(&s));
    for turn in 0..2 {
        r.set_scene(&scene(vec![floor(a), floor(b)]));
        let v = down([0.0; 2], &s);
        let img = shoot(&mut r, &v, "hole");
        assert!(red(&img, &v, floor(a).w_axis.truncate()), "scene {turn}: water in the hole");
        assert!(!red(&img, &v, floor(b).w_axis.truncate()), "scene {turn}: no water beside it");
    }
    r.set_sea(None);
    let v = down([0.0; 2], &s);
    let img = shoot(&mut r, &v, "gone");
    assert!(red(&img, &v, floor(b).w_axis.truncate()), "the sea is still there");
}
