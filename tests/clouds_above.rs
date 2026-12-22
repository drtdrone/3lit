//! Clouds seen from above lie in front of what is below them: water and other see-through parts on the ground do not show through a closed
//! cloud deck, nor do lamps (light points), while those above the clouds, near the camera, stay in front of it.
//!   cargo test --release --test clouds_above
use glam::{Mat4, Vec3};
use trilit::lightpoints::LightPoint;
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
fn shot(low: bool, high: bool, copy: bool, tag: &str) -> image::RgbaImage { shot_with(Env::default(), &[], low, high, copy, tag) }
fn shot_with(env: Env, lamps: &[LightPoint], low: bool, high: bool, copy: bool, tag: &str) -> image::RgbaImage {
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
    let eye = Vec3::new(0.0, 0.0, 2500.0);
    let v = View { view_proj: Mat4::perspective_infinite_reverse_rh(0.9, W as f32 / H as f32, 0.1) * Mat4::look_to_rh(eye, Vec3::NEG_Z, Vec3::Y), eye, fwd: Vec3::NEG_Z, focus: eye, fov_y: 0.9 };
    let out = std::env::temp_dir().join(format!("trilit_clouds_above_{tag}{copy}.png"));
    for _ in 0..8 { r.frame(Some(&v), None, None).expect("frame"); }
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

#[test]
fn a_cloud_deck_hides_lamps_below_it_only() {
    let night = || Env { sun: [0.0; 3], sun_visible: 0.0, hemi_sky: [0.02; 3], hemi_ground: [0.01; 3], zenith: [0.0; 3], horizon: [0.0; 3], shadow: false, ..Env::default() };
    // left half on the ground, right half just below the camera, both 6 px or more wide on screen
    let lamp = |x: f32, z: f32| LightPoint { pos: [x, 0.0, z], color: [4.0, 0.0, 0.0], min_px: 6.0, far_min: 1.0, ..Default::default() };
    let (ground, near) = (lamp(-600.0, 5.0), lamp(3.0, 2490.0));
    let red = |img: &image::RgbaImage, base: &image::RgbaImage, x0: u32, x1: u32| img.enumerate_pixels().zip(base.pixels()).filter(|((x, _, p), b)| *x >= x0 && *x < x1 && p[0] as i32 > b[0] as i32 + 20).count();
    for copy in [false, true] {
        let none = shot_with(night(), &[], false, false, copy, "dark");
        let img = shot_with(night(), &[ground, near], false, false, copy, "lamps");
        let (l, h) = (red(&img, &none, 0, W / 2), red(&img, &none, W / 2, W));
        eprintln!("scene copy {copy}: red pixels from the lamp below the clouds {l}, above {h}");
        assert_eq!(l, 0, "a lamp on the ground shines through the clouds");
        assert!(h > 20, "the lamp above the clouds is hidden by them");
    }
}
