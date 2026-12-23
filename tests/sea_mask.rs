//! Still water next to the sea (`Sea::mask`): far up the river the picture is that of the river alone, out at sea that of the sea alone,
//! and in between the waves die down without the sea showing through the river in patches. `Sea::height` follows.
//!   cargo test --release --test sea_mask
use glam::{Mat4, Vec3};
use std::sync::Arc;
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Prim, Scene, Vertex};
use trilit::sea::{Sea, SeaMask, SeaWave};

const W: u32 = 300;
/// The river comes from the left and ends at x = 0, 0.15 m above the sea; `deep` metres of water in it
fn river(deep: f32) -> Scene {
    let v = |x: f32, y: f32| Vertex { pos: [x, y, 0.15], nrm: [0.0, 0.0, 1.0], col: [deep, 0.1, 0.0, 0.0], ..bytemuck::Zeroable::zeroed() };
    let mat = Material { base: [0.06, 0.16, 0.13, 1.0], blend: true, mode: 5, swap: [2.0, 0.0], imp: [0.2, 0.3, 0.25, 0.45], ..Default::default() };
    let part = Part { name: "river".into(), prims: vec![Prim { verts: vec![v(-600.0, -300.0), v(0.0, -300.0), v(0.0, 300.0), v(-600.0, 300.0)], idx: vec![0, 1, 2, 0, 2, 3], mat }], instances: vec![Mat4::IDENTITY], icol: None, lods: vec![], lod_auto: false, lod_shape: 0 };
    Scene { env: Some(Env { shadow: false, ..Default::default() }), parts: vec![part], ..Default::default() }
}
fn sea(mask: Option<Arc<SeaMask>>) -> Sea {
    let waves = (0..6).map(|i| { let k = 0.12 + 0.07 * i as f64; let a = 2.6 + 0.2 * i as f64; SeaWave::at([a.cos(), a.sin()], k, (9.81 * k).sqrt(), 0.25, i as f64, 5.0, [0.0; 2]) }).collect();
    Sea { waves, mask, ..Default::default() }
}
/// 160 m of water straight below, centred on x
fn shoot(r: &mut Renderer, sea: Option<&Sea>, x: f32) -> image::RgbImage {
    let eye = Vec3::new(x, 0.0, 80.0);
    let fov = 90f32.to_radians();
    let v = View { view_proj: Mat4::perspective_infinite_reverse_rh(fov, 1.0, 0.1) * Mat4::look_to_rh(eye, -Vec3::Z, Vec3::Y), eye, fwd: -Vec3::Z, focus: eye, fov_y: fov };
    let out = std::env::temp_dir().join(format!("trilit_sea_mask_{}.png", std::thread::current().name().unwrap_or("main"))) /* tests run at the same time */;
    r.set_sea(sea);
    r.frame(Some(&v), None, None).expect("frame");
    r.frame(Some(&v), None, Some(out.as_path())).expect("frame");
    image::open(&out).expect("read shot").to_rgb8()
}
fn differ(a: &image::RgbImage, b: &image::RgbImage) -> usize { a.pixels().zip(b.pixels()).filter(|(a, b)| (0..3).any(|k| a[k].abs_diff(b[k]) > 3)).count() }

#[test]
fn the_river_hands_over_to_the_sea() {
    let (cols, rows, cell) = (90u32, 70u32, 10.0f32);
    let mask = Arc::new(SeaMask { origin: [-700.0, -350.0], cell, cols, rows, dist: (0..cols * rows).map(|i| -700.0 + (i % cols) as f32 * cell).collect(), fade: 100.0, level: 0.15 });
    let (open, calm) = (sea(None), sea(Some(mask.clone())));
    // On the formula: sea outside, level of the river inside
    assert!((mask.distance(-33.0, 12.0) + 33.0).abs() < 1e-3 && mask.distance(5000.0, 0.0) == 190.0);
    for y in [0.0, 17.0, -41.0] {
        assert_eq!(calm.height(40.0, y), open.height(40.0, y));
        assert!((calm.height(-60.0, y) - 0.15).abs() < 1e-5);
    }
    let mut opt = Options::default();
    opt.tune.msaa = Some(false);
    let mut r = Renderer::new_headless((W, W), &opt).expect("renderer");
    r.set_scene(&river(6.0));
    r.water = [3.0, 1.0, 0.0];
    let alone = shoot(&mut r, None, -300.0);
    let through = differ(&shoot(&mut r, Some(&open), -300.0), &alone);
    assert!(through > 5000, "without the mask the crests come up through the river: {through}");
    assert_eq!(differ(&shoot(&mut r, Some(&calm), -300.0), &alone), 0, "the sea shows in the river");
    assert_eq!(differ(&shoot(&mut r, Some(&calm), 200.0), &shoot(&mut r, Some(&open), 200.0)), 0, "the open sea changed");
    // On a calm day, whose sea has no bright and dark sides of waves: the colour runs on without a line where the river ends
    let mut step = |sea: Sea| {
        let img = shoot(&mut r, Some(&Sea { waves: vec![], ..sea }), -40.0);
        let col: Vec<f64> = (0..W).map(|x| (0..W).map(|y| img.get_pixel(x, y)[1] as f64).sum::<f64>() / W as f64).collect();
        col.windows(6).map(|w| (w[5] - w[0]).abs()).fold(0.0, f64::max)
    };
    let (with, without) = (step(calm), step(open));
    println!("greatest step in 6 pixels {with:.1}, without the mask {without:.1}");
    assert!(with < 0.35 * without, "{with} {without}");
    // Taken away with the sea, the river is whole again
    assert_eq!(differ(&shoot(&mut r, None, -300.0), &alone), 0);
    let end = shoot(&mut r, None, -90.0);
    r.set_scene(&river(6.0));
    assert_eq!(differ(&shoot(&mut r, None, -90.0), &end), 0);
}

/// Where the sea ends under a shallow river, which one sees through, its edge must not show: the colour changes over many metres
#[test]
fn no_edge_of_the_sea_under_the_river() {
    let (cols, rows, cell) = (90u32, 70u32, 10.0f32);
    let mask = Arc::new(SeaMask { origin: [-700.0, -350.0], cell, cols, rows, dist: (0..cols * rows).map(|i| -700.0 + (i % cols) as f32 * cell).collect(), fade: 100.0, level: 0.15 });
    let mut opt = Options::default();
    opt.tune.msaa = Some(false);
    let mut r = Renderer::new_headless((W, W), &opt).expect("renderer");
    r.set_scene(&river(0.8));
    r.water = [3.0, 1.0, 0.0];
    let img = shoot(&mut r, Some(&Sea { waves: vec![], ..sea(Some(mask)) }), -150.0);
    let col: Vec<f64> = (0..W).map(|x| (0..W).map(|y| img.get_pixel(x, y).0.iter().map(|&c| c as f64).sum::<f64>()).sum::<f64>() / (3 * W) as f64).collect();
    let whole = (col[W as usize - 30] - col[10]).abs();
    let step = col.windows(5).map(|w| (w[4] - w[0]).abs()).fold(0.0, f64::max);
    assert!(whole > 4.0, "the sea under the river makes no difference here: {whole:.1}");
    assert!(step < 0.25 * whole, "a step of {step:.1} within 2 m, {whole:.1} in all");
}
