//! Lake water (`Material::mode` 5) roughens with the wind of `Renderer::water`: still air leaves a mirror, and the harder it blows the more
//! its ripples break up what the camera sees close by. Foam along a bank grows with the wind, most where the wind blows onto the bank.
//!   cargo test --release --test lake_wind
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};

const W: u32 = 320;
const H: u32 = 240;

/// Mean step in brightness between neighbouring pixels of the near water, in a wind of `speed` m/s
fn roughness(speed: f32) -> f32 {
    let q = |x: f32, y: f32| Vertex { pos: [x, y, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.0; 2], col: [8.0, 0.0, 0.0, 0.0], ext: [0.0; 4] };
    let mat = Material { base: [0.01, 0.02, 0.03, 1.0], blend: true, double: true, mode: 5, swap: [1.0, 0.0], imp: [0.01, 0.02, 0.03, 0.7], layer: 1, ..Default::default() };
    let lake = Part::new("lake", vec![q(-60.0, -5.0), q(60.0, -5.0), q(60.0, 200.0), q(-60.0, 200.0)], vec![0, 1, 2, 0, 2, 3], mat, vec![Mat4::IDENTITY]);
    let mut opt = Options::default();
    opt.tune.msaa = Some(false);
    let mut r = Renderer::new_headless((W, H), &opt).expect("renderer");
    r.set_scene(&Scene { env: Some(Env::default()), parts: vec![lake], ..Default::default() });
    let (eye, fwd) = (Vec3::new(0.0, 0.0, 2.0), Vec3::new(0.0, 1.0, -0.35).normalize());
    let fov = 50f32.to_radians();
    let v = View { view_proj: Mat4::perspective_infinite_reverse_rh(fov, W as f32 / H as f32, 0.05) * Mat4::look_to_rh(eye, fwd, Vec3::Z), eye, fwd, focus: eye, fov_y: fov };
    let out = std::env::temp_dir().join(format!("trilit_lake_wind_{speed}.png"));
    r.water = [5.0, speed, 0.0];
    for _ in 0..4 { r.frame(Some(&v), None, None).expect("frame"); }
    r.frame(Some(&v), None, Some(out.as_path())).expect("frame");
    let img = image::open(&out).expect("read shot").to_luma8();
    let (mut sum, mut n) = (0.0, 0.0);
    for y in H / 2..H { for x in 1..W { sum += (img.get_pixel(x, y)[0] as f32 - img.get_pixel(x - 1, y)[0] as f32).abs(); n += 1.0; } }
    sum / n
}

#[test]
fn ripples_grow_with_the_wind() {
    let [still, light, fresh] = [0.0, 2.5, 8.0].map(roughness);
    eprintln!("step between neighbours: still {still:.3}, 2.5 m/s {light:.3}, 8 m/s {fresh:.3}");
    assert!(still < 0.5, "still air leaves a mirror");
    assert!(light > 3.0 * still && fresh > 1.3 * light);
}

/// Mean brightness of the shallow strip along a dark bank that rises away from the camera, in a wind of `wind` m/s along +y (onto the bank)
fn bank(wind: f32) -> f32 {
    let q = |p: [f32; 3], n: Vec3, d: f32| Vertex { pos: p, nrm: n.into(), uv: [0.0; 2], col: [d, 0.0, 0.0, 0.0], ext: [0.0; 4] };
    let idx = || vec![0, 1, 2, 0, 2, 3];
    // The bed meets the surface at y = 8 and is 0.25 deep per metre before it
    let n = Vec3::new(0.0, -0.25, 1.0).normalize();
    let g = |x: f32, y: f32| { let mut v = q([x, y, (y - 8.0) * 0.25], n, 1.0); v.col = [1.0; 4]; v };
    let ground = Part::new("bank", vec![g(-40.0, -10.0), g(40.0, -10.0), g(40.0, 30.0), g(-40.0, 30.0)], idx(), Material { base: [0.01, 0.01, 0.01, 1.0], ..Default::default() }, vec![Mat4::IDENTITY]);
    let mat = Material { base: [0.01, 0.02, 0.03, 1.0], blend: true, double: true, mode: 5, swap: [1.0, 0.0], imp: [0.01, 0.02, 0.03, 0.7], layer: 1, ..Default::default() };
    let w = |x: f32, y: f32| q([x, y, 0.0], Vec3::Z, ((8.0 - y) * 0.25).max(0.0));
    let lake = Part::new("lake", vec![w(-40.0, -10.0), w(40.0, -10.0), w(40.0, 8.0), w(-40.0, 8.0)], idx(), mat, vec![Mat4::IDENTITY]);
    let mut opt = Options::default();
    opt.tune.msaa = Some(false);
    let mut r = Renderer::new_headless((W, H), &opt).expect("renderer");
    r.set_scene_copy(true);
    r.set_scene(&Scene { env: Some(Env::default()), parts: vec![ground, lake], ..Default::default() });
    // Straight down on the last 1.6 m of water: shallower than 0.4 m
    let (eye, fov) = (Vec3::new(0.0, 7.2, 3.0), 30f32.to_radians());
    let v = View { view_proj: Mat4::perspective_infinite_reverse_rh(fov, W as f32 / H as f32, 0.05) * Mat4::look_to_rh(eye, -Vec3::Z, Vec3::Y), eye, fwd: -Vec3::Z, focus: eye, fov_y: fov };
    let mut sum = 0.0;
    for k in 0..6 {
        let out = std::env::temp_dir().join(format!("trilit_lake_bank_{wind}_{k}.png"));
        r.water = [5.0 + 0.7 * k as f32, 0.0, wind];
        for _ in 0..4 { r.frame(Some(&v), None, None).expect("frame"); }
        r.frame(Some(&v), None, Some(out.as_path())).expect("frame");
        let img = image::open(&out).expect("read shot").to_luma8();
        sum += img.pixels().map(|p| p[0] as f32).sum::<f32>() / (W * H) as f32;
    }
    sum / 6.0
}

#[test]
fn foam_on_the_bank_follows_the_wind() {
    let [still, onto, off] = [0.0, 8.0, -8.0].map(bank);
    eprintln!("brightness of the shallows: still {still:.1}, 8 m/s onto the bank {onto:.1}, off the bank {off:.1}");
    assert!(onto > still + 5.0, "wind raises foam");
    assert!(onto > off + 5.0, "more of it on the side the wind blows against");
}
