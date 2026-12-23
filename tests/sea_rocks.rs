//! Rocks in the sea (`Sea::rocks`): the grid made from the height of the ground, foam round the rock and nowhere else, and how much of it there
//! is in salt, brackish and fresh water (`Sea::salinity`, `Sea::organic`).
//!   cargo test --release --test sea_rocks
use glam::{Mat4, Vec3};
use std::sync::Arc;
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};
use trilit::sea::{Sea, SeaPlume, SeaRocks, SeaWave};

const W: u32 = 320;
/// A round rock of 5 m in water 12 m deep, a beach far to the left
fn ground(x: f32, y: f32) -> f32 { let r = x.hypot(y); (3.0 * (5.0 - r)).clamp(-12.0, 4.0).max(-0.1 * (x + 60.0)) }
fn rocks() -> SeaRocks { SeaRocks::from_ground([-80.0, -50.0], 1.0, 140, 101, 0.0, 0.5, ground) }

#[test]
fn distances_from_the_ground() {
    let r = rocks();
    assert!(r.ok());
    for a in 0..12 {
        let (s, c) = (a as f32 * 0.52).sin_cos();
        for d in [0.5, 2.0, 7.0, 15.0] {
            let got = r.distance(c * (5.0 + d), s * (5.0 + d));
            assert!((got - d).abs() < 0.35, "{got} at {d}");
        }
        assert!(r.distance(c * 3.0, s * 3.0) < -1.0, "inside the rock");
    }
    // The beach is no rock, on either side of the waterline
    assert_eq!(r.distance(-58.0, 30.0), SeaRocks::REACH);
    assert_eq!(r.distance(-62.0, -30.0), SeaRocks::REACH);
}

fn scene() -> Scene {
    let (n, half) = (160u32, 40.0f32);
    let (mut v, mut idx) = (vec![], vec![]);
    for j in 0..=n { for i in 0..=n {
        let (x, y) = (-half + i as f32 * 0.5, -half + j as f32 * 0.5);
        let e = Vec3::new(ground(x - 0.2, y) - ground(x + 0.2, y), ground(x, y - 0.2) - ground(x, y + 0.2), 0.4).normalize();
        v.push(Vertex { pos: [x, y, ground(x, y)], nrm: e.into(), uv: [0.0; 2], col: [0.1, 0.09, 0.08, 1.0], ext: [0.0; 4] });
    } }
    for j in 0..n { for i in 0..n { let a = j * (n + 1) + i; let b = a + n + 1; idx.extend([a, a + 1, b + 1, a, b + 1, b]); } }
    Scene { env: Some(Env { shadow: false, sun_dir: [0.6, 0.0, 0.8], ..Default::default() }), parts: vec![Part::new("rock", v, idx, Material { base: [1.0; 4], ..Default::default() }, vec![Mat4::IDENTITY])], ..Default::default() }
}
fn sea(t: f64) -> Sea {
    let waves = (0..6).map(|i| { let k = 0.08 + 0.05 * i as f64; let a = 3.0 + 0.1 * i as f64; SeaWave::at([a.cos(), a.sin()], k, (9.81 * k).sqrt(), 0.22, i as f64, t, [0.0; 2]) }).collect();
    Sea { waves, ..Default::default() }
}
/// Straight down on the rock from 60 m, 60 m of water across
fn shoot(r: &mut Renderer, sea: &Sea) -> image::RgbImage {
    let eye = Vec3::new(0.0, 0.0, 60.0);
    let fov = 53.13f32.to_radians();
    let v = View { view_proj: Mat4::perspective_infinite_reverse_rh(fov, 1.0, 0.1) * Mat4::look_to_rh(eye, -Vec3::Z, Vec3::Y), eye, fwd: -Vec3::Z, focus: eye, fov_y: fov };
    let out = std::env::temp_dir().join(format!("trilit_sea_rocks_{}.png", std::thread::current().name().unwrap_or("main")));
    r.set_sea(Some(sea));
    r.frame(Some(&v), None, None).expect("frame");
    r.frame(Some(&v), None, Some(out.as_path())).expect("frame");
    image::open(&out).expect("read shot").to_rgb8()
}
fn white(img: &image::RgbImage) -> usize { img.pixels().filter(|p| p.0.iter().all(|&c| c > 150)).count() }

#[test]
fn foam_round_the_rock_as_the_water_makes_it() {
    let mut opt = Options::default();
    opt.tune.msaa = Some(false);
    let mut r = Renderer::new_headless((W, W), &opt).expect("renderer");
    r.set_scene(&scene());
    r.set_scene_copy(true);
    r.water = [3.0, 1.0, 0.0];
    let rk = Arc::new(rocks());
    // Over several moments, so that no single wave decides
    let mut sum = |f: &dyn Fn(&mut Sea)| (0..6).map(|i| { let mut s = sea(3.0 + 1.3 * i as f64); f(&mut s); white(&shoot(&mut r, &s)) }).sum::<usize>();
    let none = sum(&|_| {});
    let ocean = sum(&|s| s.rocks = Some(rk.clone()));
    let brackish = sum(&|s| { s.rocks = Some(rk.clone()); s.salinity = 20.0; });
    let fresh = sum(&|s| { s.rocks = Some(rk.clone()); s.salinity = 0.0; });
    let clean = sum(&|s| { s.rocks = Some(rk.clone()); s.organic = 0.0; });
    let bloom = sum(&|s| { s.rocks = Some(rk.clone()); s.organic = 1.0; });
    // River water spreading over the salt makes it fresh, however clear it is
    let river = SeaPlume { mouth: [-40.0, 0.0], dir: [1.0, 0.0], half_width: 200.0, reach: 5000.0, amount: 0.01, ..Default::default() };
    let mouth = sum(&|s| { s.rocks = Some(rk.clone()); s.plume = Some(river); });
    println!("white pixels: none {none}, ocean {ocean}, brackish {brackish}, fresh {fresh}, clean {clean}, bloom {bloom}, river mouth {mouth}");
    assert!(ocean > none + 3000, "{none} {ocean}");
    // Compared with the same sea without a rock, whose bright pixels are glints of the sun and the rock itself
    let more = |n: usize| (n as f64 - none as f64) / (ocean - none) as f64;
    assert!(more(brackish) > 1.15, "{}", more(brackish));
    assert!(more(fresh) < 0.5 && more(mouth) < 0.5, "{} {}", more(fresh), more(mouth));
    assert!(more(clean) < 0.8 && more(bloom) > 1.15, "{} {}", more(clean), more(bloom));
    // Out of reach nothing changes, and a flat sea makes no foam
    let far = |a: &image::RgbImage, b: &image::RgbImage| (0..W).flat_map(|y| (0..W).map(move |x| (x, y))).filter(|&(x, y)| {
        let d = ((x as f32 - 160.0).hypot(y as f32 - 160.0)) * 60.0 / W as f32;
        d > 28.0 && a.get_pixel(x, y).0.iter().zip(b.get_pixel(x, y).0).any(|(p, q)| p.abs_diff(q) > 6)
    }).count();
    let (a, b) = (shoot(&mut r, &sea(5.0)), shoot(&mut r, &Sea { rocks: Some(rk.clone()), ..sea(5.0) }));
    assert_eq!(far(&a, &b), 0, "changed far from the rock");
    let flat = |rocks| Sea { rocks, waves: vec![], ..Default::default() };
    let (a, b) = (white(&shoot(&mut r, &flat(None))), white(&shoot(&mut r, &flat(Some(rk)))));
    assert!(a.abs_diff(b) < 20, "foam on a flat sea: {a} {b}");
}
