//! Shadows of small, low things: the near map's bias follows its texel size, and `Renderer::set_shadow_detail` adds a sharp map
//! around one spot (a small drone on its pad).
//!   cargo test --release --test shadow_detail
use glam::{Mat4, Quat, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};

const W: u32 = 400;
const H: u32 = 300;
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn cube() -> (Vec<Vertex>, Vec<u32>) {
    let (mut v, mut i) = (vec![], vec![]);
    for (n, a, b) in [
        (Vec3::X, Vec3::Y, Vec3::Z), (-Vec3::X, Vec3::Z, Vec3::Y),
        (Vec3::Y, Vec3::Z, Vec3::X), (-Vec3::Y, Vec3::X, Vec3::Z),
        (Vec3::Z, Vec3::X, Vec3::Y), (-Vec3::Z, Vec3::Y, Vec3::X),
    ] {
        let k = v.len() as u32;
        for (s, t) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            v.push(Vertex { pos: ((n + a * s + b * t) * 0.5).into(), nrm: n.into(), uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] });
        }
        i.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
    }
    (v, i)
}

/// A sun shining along +x at `elev`, a pad at z = 0, and boxes (center, size)
fn scene(elev: f32, boxes: &[([f32; 3], [f32; 3])]) -> Scene {
    let (v, i) = cube();
    let put = |c: Vec3, s: Vec3| Mat4::from_scale_rotation_translation(s, Quat::IDENTITY, c);
    let grey = Material { base: [0.5, 0.5, 0.5, 1.0], ..Default::default() };
    let mut sc = Scene::default();
    sc.parts.push(Part::new("ground", v.clone(), i.clone(), grey.clone(), vec![put(Vec3::new(0.0, 0.0, -0.5), Vec3::new(200.0, 200.0, 1.0))]));
    if !boxes.is_empty() { sc.parts.push(Part::new("boxes", v, i, grey, boxes.iter().map(|b| put(b.0.into(), b.1.into())).collect())); }
    let (s, c) = elev.to_radians().sin_cos();
    sc.env = Some(Env { sun_dir: [-c, 0.0, s], sun: [3.0; 3], hemi_sky: [0.2; 3], hemi_ground: [0.2; 3], shadow: true, shadow_half: 60.0, shadow_far: 600.0, shadow_size: 2048, ..Env::default() });
    sc
}

/// Straight down view of `span` m of height around `at`
fn shot(sc: &Scene, at: Vec3, span: f32, detail: Option<([f32; 3], f32)>, tag: &str) -> image::GrayImage {
    let mut r = Renderer::new_headless((W, H), &Options { quality: "high".into(), ..Default::default() }).expect("renderer");
    r.set_scene(sc);
    r.set_shadow_detail(detail);
    let fov_y = 0.4f32;
    let eye = at + Vec3::Z * (span * 0.5 / (fov_y * 0.5).tan());
    let v = View { view_proj: Mat4::perspective_infinite_reverse_rh(fov_y, W as f32 / H as f32, 0.05) * Mat4::look_at_rh(eye, at, Vec3::Y), eye, fwd: -Vec3::Z, focus: at, fov_y };
    let out = std::env::temp_dir().join(format!("trilit_shadow_detail_{tag}.png"));
    for k in 0..2 { r.frame(Some(&v), None, (k == 1).then_some(out.as_path())).expect("frame"); }
    image::open(&out).expect("read").to_luma8()
}
/// Mean brightness of a square of 5 pixels at the ground point (x, y) of a `span` m view around `at`
fn lum(img: &image::GrayImage, at: Vec3, span: f32, x: f32, y: f32) -> f32 {
    let k = H as f32 / span;
    let (u, v) = ((W as f32 * 0.5 + (x - at.x) * k) as i32, (H as f32 * 0.5 - (y - at.y) * k) as i32);
    let mut s = 0.0;
    for j in -2..=2 { for i in -2..=2 { s += img.get_pixel((u + i) as u32, (v + j) as u32)[0] as f32; } }
    s / 25.0
}

/// A plate 1 m wide, 15 cm above the pad: its shadow must not be lost to the bias of a 600 m deep map
#[test]
fn low_plate_casts_a_shadow() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let sc = scene(45.0, &[([0.0, 0.0, 0.15], [1.0, 1.0, 0.02])]);
    let img = shot(&sc, Vec3::ZERO, 3.0, None, "plate");
    // the shadow reaches 15 cm past the plate's far edge; measure 8 cm past it
    let (sh, lit) = (lum(&img, Vec3::ZERO, 3.0, 0.57, 0.0), lum(&img, Vec3::ZERO, 3.0, 1.2, 0.0));
    eprintln!("beside the plate {sh:.0}, lit pad {lit:.0}");
    assert!(sh < lit * 0.75, "the plate's shadow is missing");
}

/// Drone arms 2.5 cm wide, 10 cm above the pad: visible only with the detail map, wherever the detail spot is
#[test]
fn detail_map_draws_thin_arms() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for at in [Vec3::ZERO, Vec3::new(31.3, -17.7, 0.0)] {
        let sc = scene(45.0, &[([at.x, at.y, 0.10], [0.025, 0.6, 0.02])]);
        let depth = |d: Option<([f32; 3], f32)>, tag: &str| { let i = shot(&sc, at, 1.0, d, tag); lum(&i, at, 1.0, at.x + 0.10, at.y + 0.1) / lum(&i, at, 1.0, at.x + 0.3, at.y + 0.1) };
        let (off, on) = (depth(None, "arm_off"), depth(Some((at.into(), 1.0)), "arm_on"));
        eprintln!("shadow / lit under the arm: near map only {off:.2}, with the detail map {on:.2}");
        assert!(on < 0.6, "no arm shadow");
    }
}

/// No acne on open ground at any sun height, with and without the detail map, and no seam at its edge
#[test]
fn open_ground_stays_evenly_lit() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for elev in [12.0, 25.0, 45.0, 70.0, 88.0] {
        let sc = scene(elev, &[]);
        for (d, span) in [(None, 30.0), (Some(([0.0, 0.0, 0.0], 2.0)), 8.0)] {
            let img = shot(&sc, Vec3::ZERO, span, d, "open");
            let (lo, hi) = img.pixels().fold((255u8, 0u8), |(a, b), p| (a.min(p[0]), b.max(p[0])));
            eprintln!("sun {elev}°, detail {}: {lo} to {hi}", d.is_some());
            assert!(hi - lo <= 3, "acne or a seam on flat ground");
        }
    }
}

/// A tall wall far toward the sun still shades the ground inside the detail map
#[test]
fn detail_map_keeps_shadows_of_tall_things() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let sc = scene(45.0, &[([-50.0, 0.0, 40.0], [2.0, 40.0, 80.0])]);
    for d in [None, Some(([0.0, 0.0, 0.0], 2.0))] {
        let img = shot(&sc, Vec3::ZERO, 8.0, d, "wall");
        let lit = shot(&scene(45.0, &[]), Vec3::ZERO, 8.0, d, "wall_lit");
        let (a, b) = (lum(&img, Vec3::ZERO, 8.0, 0.0, 0.0), lum(&lit, Vec3::ZERO, 8.0, 0.0, 0.0));
        eprintln!("in the wall's shadow {a:.0}, without the wall {b:.0}");
        assert!(a < b * 0.6);
    }
}

/// Many casters inside every shadow view and the camera view: the visible-instance buffer has room for the detail map too
#[test]
fn detail_map_with_many_instances() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let boxes: Vec<_> = (0..400).map(|k| ([(k % 20) as f32 * 0.1 - 1.0, (k / 20) as f32 * 0.1 - 1.0, 0.1], [0.5, 0.5, 0.02])).collect();
    let mut sc = scene(45.0, &boxes);
    if let Some(e) = &mut sc.env { e.shadow_half2 = 100.0; e.shadow_half3 = 300.0; }
    // LOD levels put every view's instances into the buffer (a single-level part that is fully visible uses its own)
    for p in &mut sc.parts { let all = p.prims.iter().map(|q| q.idx.clone()).collect::<Vec<_>>(); p.lods = vec![(1e-4, all)]; }
    let img = shot(&sc, Vec3::ZERO, 3.0, Some(([0.0; 3], 3.0)), "many");
    assert!(img.pixels().any(|p| p[0] > 150), "nothing is drawn");
}
