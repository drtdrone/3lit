//! Clouds seen from above lie in front of what is below them: water and other see-through parts on the ground do not show through a closed
//! cloud deck, nor do lamps (light points) and particles, while those above the clouds, near the camera, stay in front of it.
//!   cargo test --release --test clouds_above
use glam::{Mat4, Vec3};
use trilit::lightpoints::LightPoint;
use trilit::particles::{Forces, Look, Spawn};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{CloudNoise, Env, Material, Part, Scene, Vertex};

const W: u32 = 160;
const H: u32 = 120;

fn sheet(half: f32) -> (Vec<Vertex>, Vec<u32>) {
    ([[-half, -half], [half, -half], [half, half], [-half, half]].iter().map(|p| Vertex { pos: [p[0], p[1], 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] }).collect(), vec![0, 1, 2, 0, 2, 3])
}
fn glass(base: [f32; 4]) -> Material { Material { base, blend: true, unlit: true, double: true, ..Default::default() } }
/// Dark ground; optionally a red see-through sheet on it (20 km wide, so its bounding sphere reaches far above the clouds)
/// and a green one 10 m below the camera, which looks straight down from 2500 m
fn shot(low: bool, high: bool, copy: bool, tag: &str) -> image::RgbaImage { shot_with(Env::default(), &[], &[], low, high, copy, tag) }
fn shot_with(env: Env, lamps: &[LightPoint], puffs: &[(Spawn, bool)], low: bool, high: bool, copy: bool, tag: &str) -> image::RgbaImage {
    let mut sc = Scene { env: Some(Env { cover: 1.0, ..env }), ..Default::default() };
    let mut add = |name: &str, half: f32, z: f32, m: Material| { let (v, i) = sheet(half); sc.parts.push(Part::new(name, v, i, m, vec![Mat4::from_translation(Vec3::Z * z)])); };
    add("ground", 10_000.0, 0.0, Material { base: [0.05, 0.05, 0.05, 1.0], ..Default::default() });
    if low { add("low", 10_000.0, 1.0, glass([1.0, 0.0, 0.0, 0.8])); }
    if high { add("high", 2.0, 2490.0, glass([0.0, 1.0, 0.0, 0.8])); }
    let mut opt = Options::default();
    opt.quality = "high".into();
    let mut r = Renderer::new_headless((W, H), &opt).expect("renderer");
    r.set_scene_copy(copy);
    r.set_scene(&sc);
    // closed deck: full weather map, solid shape noise
    r.set_clouds(Some(&CloudNoise { weather: vec![255; 512 * 512], shape: vec![255; 64 * 64 * 64], threshold: 0.0 }));
    if !lamps.is_empty() { r.add_light_points(lamps, 0); }
    for &(p, half_res) in puffs {
        let red = [3.0, 0.0, 0.0, 1.0];
        let id = r.add_particles(4, Look { size: [1.0; 2], color: [red; 2], stretch: 0.0, lit: 0.0, additive: false, soft: 0.0, refract: 0.0 }, Forces { accel: [0.0; 3], ..Forces::default() });
        r.set_particle_half_res(id, half_res);
        r.emit_particles(id, &[p]);
    }
    let eye = Vec3::new(0.0, 0.0, 2500.0);
    let v = View { view_proj: Mat4::perspective_infinite_reverse_rh(0.9, W as f32 / H as f32, 0.1) * Mat4::look_to_rh(eye, Vec3::NEG_Z, Vec3::Y), eye, fwd: Vec3::NEG_Z, focus: eye, fov_y: 0.9 };
    let out = std::env::temp_dir().join(format!("trilit_clouds_above_{tag}{copy}.png"));
    for _ in 0..8 { r.advance_particles(1.0 / 60.0); r.frame(Some(&v), None, None).expect("frame"); }
    r.frame(Some(&v), None, Some(&out)).expect("frame");
    image::open(&out).expect("read shot").to_rgba8()
}

#[test]
fn a_cloud_deck_hides_see_through_parts_below_it_only() {
    for copy in [false, true] {
        let none = shot(false, false, copy, "none");
        let m = none.get_pixel(W / 2, H / 2);
        assert!(m[0] > 100, "the test needs a closed deck, centre {m:?}");
        let low = shot(true, false, copy, "low");
        let worst = low.pixels().zip(none.pixels()).map(|(a, b)| (0..3).map(|c| (a[c] as i32 - b[c] as i32).abs()).max().unwrap()).max().unwrap();
        eprintln!("scene copy {copy}: deck {m:?}, largest change from the sheet below it {worst}");
        assert!(worst <= 3, "the sheet on the ground shows through the clouds ({worst})");
        let high = shot(true, true, copy, "high");
        let p = high.get_pixel(W / 2, H / 2);
        assert!(p[1] as i32 > p[0] as i32 + 60, "the sheet above the clouds is hidden by them: {p:?}");
    }
}

/// Pixels redder than without the thing under test, in columns x0..x1
fn red(img: &image::RgbaImage, base: &image::RgbaImage, x0: u32, x1: u32) -> usize {
    img.enumerate_pixels().zip(base.pixels()).filter(|((x, _, p), b)| *x >= x0 && *x < x1 && p[0] as i32 > b[0] as i32 + 20).count()
}
fn night() -> Env { Env { sun: [0.0; 3], sun_visible: 0.0, hemi_sky: [0.02; 3], hemi_ground: [0.01; 3], zenith: [0.0; 3], horizon: [0.0; 3], shadow: false, ..Env::default() } }

#[test]
fn a_cloud_deck_hides_lamps_below_it_only() {
    // left half on the ground, right half just below the camera, both 6 px or more wide on screen
    let lamp = |x: f32, z: f32| LightPoint { pos: [x, 0.0, z], color: [4.0, 0.0, 0.0], min_px: 6.0, far_min: 1.0, ..Default::default() };
    let (ground, near) = (lamp(-600.0, 5.0), lamp(3.0, 2490.0));
    for copy in [false, true] {
        let none = shot_with(night(), &[], &[], false, false, copy, "dark");
        let img = shot_with(night(), &[ground, near], &[], false, false, copy, "lamps");
        let (l, h) = (red(&img, &none, 0, W / 2), red(&img, &none, W / 2, W));
        eprintln!("scene copy {copy}: red pixels from the lamp below the clouds {l}, above {h}");
        assert_eq!(l, 0, "a lamp on the ground shines through the clouds");
        assert!(h > 20, "the lamp above the clouds is hidden by them");
    }
}

#[test]
fn a_cloud_deck_hides_particles_below_it_only() {
    // left half 200 m wide near the ground, right half 1 m wide just below the camera
    let puff = |x: f32, z: f32, size: f32| Spawn { pos: [x, 0.0, z], vel: [0.0; 3], life: 100.0, size };
    let (ground, near) = (puff(-600.0, 300.0, 200.0), puff(3.0, 2490.0, 1.0));
    for (copy, half) in [(false, false), (true, false), (true, true)] {
        let none = shot_with(night(), &[], &[], false, false, copy, "dark_p");
        let img = shot_with(night(), &[], &[(ground, half), (near, half)], false, false, copy, "puffs");
        let (l, h) = (red(&img, &none, 0, W / 2), red(&img, &none, W / 2, W));
        eprintln!("scene copy {copy}, half resolution {half}: red pixels from the puff below the clouds {l}, above {h}");
        assert_eq!(l, 0, "a puff near the ground shows through the clouds");
        assert!(h > 20, "the puff above the clouds is hidden by them");
    }
}

/// Share of pixels that jump back and forth (by more than `jump`/255 of green) over eight frames of a still camera, looking 20° down
fn flicker(sc: &Scene, noise: Option<&CloudNoise>, height: f32, jump: i32, tag: &str) -> f64 {
    let mut opt = Options::default();
    opt.quality = "high".into();
    let mut r = Renderer::new_headless((W * 2, H * 2), &opt).expect("renderer");
    r.set_scene(sc);
    r.set_clouds(noise);
    let eye = Vec3::new(0.0, 0.0, height);
    let fwd = Vec3::new(0.0, 1.0, -0.36).normalize();
    let v = View { view_proj: Mat4::perspective_infinite_reverse_rh(0.9, W as f32 / H as f32, 0.1) * Mat4::look_to_rh(eye, fwd, Vec3::Z), eye, fwd, focus: eye, fov_y: 0.9 };
    let shots: Vec<_> = (0..48).filter_map(|k| {
        r.water = [k as f32 / 15.0, 3.0, 0.0];
        let out = std::env::temp_dir().join(format!("trilit_clouds_flicker_{tag}.png"));
        r.frame(Some(&v), None, (k >= 40).then_some(out.as_path())).expect("frame");
        (k >= 40).then(|| image::open(&out).expect("read shot").to_rgba8())
    }).collect();
    let g = |i: usize, p: usize| shots[i].as_raw()[p * 4 + 1] as i32;
    let n = (W * H * 4) as usize;
    let bad = (1..shots.len() - 1).map(|i| (0..n).filter(|&p| (g(i - 1, p) - 2 * g(i, p) + g(i + 1, p)).abs() > jump).count()).sum::<usize>();
    bad as f64 / (n * (shots.len() - 2)) as f64 * 100.0
}

#[test]
fn cloud_edges_over_the_ground_do_not_flicker() {
    // scattered clouds: round weather patches, smooth lumps in the shape noise
    let weather = (0..512 * 512).map(|k| { let (x, y) = ((k % 512) as f32, (k / 512) as f32); (127.0 + 127.0 * (x * 0.196).sin() * (y * 0.196).cos()) as u8 }).collect();
    let wave = |k: usize, n: f32| (k as f32 / 64.0 * n * std::f32::consts::TAU).sin();
    let shape = (0..64 * 64 * 64).map(|k| (150.0 + 100.0 * wave(k % 64, 3.0) * wave(k / 64 % 64, 4.0) * wave(k / 4096, 3.0)) as u8).collect();
    let noise = CloudNoise { weather, shape, threshold: 0.6 };
    let mut sc = Scene { env: Some(Env { cover: 0.4, ..Env::default() }), ..Default::default() };
    let (v, i) = sheet(40_000.0);
    sc.parts.push(Part::new("ground", v, i, Material { base: [0.02, 0.05, 0.02, 1.0], ..Default::default() }, vec![Mat4::IDENTITY]));
    // whole pixels switching between white cloud and dark ground, not the faint grain of the ray march
    let share = flicker(&sc, Some(&noise), 2200.0, 32, "edges");
    eprintln!("flickering pixels {share:.3} %");
    assert!(share < 0.05, "cloud edges flicker in front of the ground: {share:.3} %");
}

#[test]
fn water_far_below_does_not_sparkle_pixel_by_pixel() {
    let sea = |height: f32, tag: &str| {
        // sun ahead, so its glint lies in view
        let mut sc = Scene { env: Some(Env { sun_dir: Vec3::new(0.0, 1.0, 0.6).normalize().into(), ..Env::default() }), ..Default::default() };
        let (mut v, i) = sheet(40_000.0);
        for p in &mut v { p.col = [8.0, 0.0, 0.0, 0.0]; }
        let m = Material { base: [0.01, 0.02, 0.03, 1.0], blend: true, double: true, mode: 5, swap: [1.0, 0.0], imp: [0.01, 0.02, 0.03, 0.7], layer: 1, ..Default::default() };
        sc.parts.push(Part::new("sea", v, i, m, vec![Mat4::IDENTITY]));
        flicker(&sc, None, height, 8, tag)
    };
    let (low, high) = (sea(100.0, "low"), sea(2200.0, "high"));
    eprintln!("flickering pixels: from 100 m {low:.3} %, from 2200 m {high:.3} %");
    assert!(low > 0.3, "the sea sparkles near the camera ({low:.3} %)");
    assert!(high < 0.05, "the sea still sparkles from high above ({high:.3} %)");
}
