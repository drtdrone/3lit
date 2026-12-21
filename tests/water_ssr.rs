//! Screen-space reflections on water: mirror images land where the planar pass puts them, at any water height, and cost nothing when off.
//!   cargo test --release --test water_ssr
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};

const W: u32 = 320;
const H: u32 = 240;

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

/// Deep water at height z, a red wall 8 m wide and 4 m high standing in it 20 m ahead, optionally a thin green post close to the camera
fn scene(z: f32, post: bool) -> Scene {
    let mut sc = Scene::default();
    let (cv, ci) = cube();
    let q = |x: f32, y: f32| Vertex { pos: [x, y, z], nrm: [0.0, 0.0, 1.0], uv: [0.0; 2], col: [8.0, 0.0, 0.0, 0.0], ext: [0.0; 4] };
    let water = Material { base: [0.01, 0.02, 0.03, 1.0], blend: true, double: true, mode: 5, swap: [1.0, 0.0], imp: [0.01, 0.02, 0.03, 0.7], layer: 1, ..Default::default() };
    sc.parts.push(Part::new("water", vec![q(-60.0, -5.0), q(60.0, -5.0), q(60.0, 60.0), q(-60.0, 60.0)], vec![0, 1, 2, 0, 2, 3], water, vec![Mat4::IDENTITY]));
    let lit = |c: [f32; 3]| Material { base: [c[0], c[1], c[2], 1.0], unlit: true, ..Default::default() };
    sc.parts.push(Part::new("wall", cv.clone(), ci.clone(), lit([0.9, 0.02, 0.02]),
        vec![Mat4::from_translation(Vec3::new(0.0, 20.0, z)) * Mat4::from_scale(Vec3::new(8.0, 0.5, 8.0))]));
    if post {
        sc.parts.push(Part::new("post", cv, ci, lit([0.02, 0.9, 0.02]),
            vec![Mat4::from_translation(Vec3::new(0.0, 3.0, z + 1.2)) * Mat4::from_scale(Vec3::new(0.25, 0.05, 0.6))]));
    }
    sc.env = Some(Env::default());
    sc
}

fn view(z: f32) -> View {
    let (eye, at) = (Vec3::new(0.0, 0.0, z + 1.5), Vec3::new(0.0, 20.0, z + 0.5));
    let fov_y = 50f32.to_radians();
    let proj = Mat4::perspective_infinite_reverse_rh(fov_y, W as f32 / H as f32, 0.05);
    View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y }
}

/// Picture of `scene(z, post)`; ssr = steps, plane = planar reflection height
fn shot(tag: &str, z: f32, post: bool, ssr: u32, plane: Option<f32>, msaa: bool) -> image::RgbaImage {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut opt = Options::default();
    opt.tune.msaa = Some(msaa);
    let mut r = Renderer::new_headless((W, H), &opt).expect("renderer");
    r.set_scene_copy(true);
    r.set_water_ssr(ssr);
    r.set_water_reflection(plane);
    r.set_scene(&scene(z, post));
    let out = std::env::temp_dir().join(format!("trilit_water_ssr_{tag}.png"));
    r.frame(Some(&view(z)), None, None).expect("frame");
    r.frame(Some(&view(z)), None, Some(out.as_path())).expect("frame");
    image::open(&out).expect("read shot").to_rgba8()
}
fn red(p: &image::Rgba<u8>) -> bool { p[0] as i32 > p[1] as i32 + 30 && p[0] as i32 > p[2] as i32 + 30 }
/// Water rows (below the wall's waterline at row 127) that show red in column x: (first, last, count)
fn red_rows(img: &image::RgbaImage, x: u32) -> (u32, u32, u32) {
    let rows: Vec<u32> = (132..H).filter(|&y| red(img.get_pixel(x, y))).collect();
    (rows.first().copied().unwrap_or(0), rows.last().copied().unwrap_or(0), rows.len() as u32)
}

/// The wall's mirror image ends on the same row as in the planar mirror pass, without gaps; with 0 steps there is none
#[test]
fn mirror_image_matches_the_planar_pass() {
    let (off, planar, ssr) = (shot("off", 0.0, false, 0, None, false), shot("planar", 0.0, false, 0, Some(0.0), false), shot("ssr", 0.0, false, 32, None, false));
    let (o, p, s) = (red_rows(&off, 160), red_rows(&planar, 160), red_rows(&ssr, 160));
    eprintln!("red rows (first, last, count): off {o:?} planar {p:?} ssr {s:?}");
    assert_eq!(o.2, 0, "no reflection without the feature");
    assert!(p.2 > 20, "the planar pass shows the wall: {p:?}");
    assert!((s.1 as i32 - p.1 as i32).abs() <= 2, "mirror image ends where the planar one does: {s:?} {p:?}");
    assert_eq!(s.2, s.1 - s.0 + 1, "no gaps in the image: {s:?}");
    assert!(s.0 <= 134, "the image starts at the waterline: {s:?}");
}

/// One planar pass mirrors one height; water 30 m above it still reflects the wall, and water at its height keeps the planar image
#[test]
fn works_at_another_water_height() {
    let base = red_rows(&shot("base", 0.0, false, 32, None, false), 160);
    let high = red_rows(&shot("high", 30.0, false, 32, Some(0.0), false), 160);
    eprintln!("red rows: z 0 {base:?}, z 30 with the planar pass at 0 {high:?}");
    assert!(base.2 > 20 && (base.1 as i32 - high.1 as i32).abs() <= 1 && (base.2 as i32 - high.2 as i32).abs() <= 2);
    let (a, b) = (shot("plane_a", 0.0, false, 0, Some(0.0), false), shot("plane_b", 0.0, false, 32, Some(0.0), false));
    assert!(a == b, "water at the planar height is unchanged");
}

/// A post near the camera hides part of the ray's way on screen: the water must not pick up the post's colour nor lose the wall
#[test]
fn a_nearer_object_in_the_way_is_not_reflected() {
    let (without, with) = (shot("nopost", 0.0, false, 32, None, false), shot("post", 0.0, true, 32, None, false));
    let green = |p: &image::Rgba<u8>| p[1] as i32 > p[0] as i32 + 20 && p[1] as i32 > p[2] as i32 + 20;
    let mut bad = 0;
    for y in 164..176 { for x in 155..166 {
        let (a, b) = (without.get_pixel(x, y), with.get_pixel(x, y));
        if green(b) || red(a) != red(b) { bad += 1; }
    } }
    eprintln!("wrong pixels under the post: {bad} of {}", 12 * 11);
    assert_eq!(bad, 0);
}

/// Same image with MSAA (the depth copy is resolved from 4 samples)
#[test]
fn works_with_msaa() {
    let (a, b) = (red_rows(&shot("ms1", 0.0, false, 32, None, false), 160), red_rows(&shot("ms4", 0.0, false, 32, None, true), 160));
    eprintln!("red rows: no MSAA {a:?}, MSAA {b:?}");
    assert!(b.2 > 20 && (a.1 as i32 - b.1 as i32).abs() <= 1);
}
