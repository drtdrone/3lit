//! Screen-space reflections on glossy opaque surfaces: a polished floor mirrors what stands on it where a mirror puts it, also while
//! the camera moves, indoors and outdoors; rough floors, disabled reflections and the first frame stay as without them.
//!   cargo test --release --test glossy_ssr
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};

const W: u32 = 320;
const H: u32 = 240;
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn quad(a: Vec3, u: Vec3, v: Vec3) -> (Vec<Vertex>, Vec<u32>) {
    let n = u.cross(v).normalize();
    ([a, a + u, a + u + v, a + v].iter().map(|p| Vertex { pos: (*p).into(), nrm: n.into(), uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] }).collect(), vec![0, 1, 2, 0, 2, 3])
}
/// Metal floor of the given roughness; a red board 6 m wide, 3 m high stands on it 12 m ahead
fn scene(rough: f32) -> Scene {
    let mut sc = Scene::default();
    let (v, i) = quad(Vec3::new(-40.0, -5.0, 0.0), Vec3::X * 80.0, Vec3::Y * 80.0);
    sc.parts.push(Part::new("floor", v, i, Material { base: [0.9, 0.9, 0.9, 1.0], metal: 1.0, roughness: rough, ..Default::default() }, vec![Mat4::IDENTITY]));
    let (v, i) = quad(Vec3::new(-3.0, 12.0, 0.0), Vec3::X * 6.0, Vec3::Z * 3.0);
    sc.parts.push(Part::new("board", v, i, Material { base: [0.9, 0.02, 0.02, 1.0], unlit: true, ..Default::default() }, vec![Mat4::IDENTITY]));
    sc.env = Some(Env::default());
    sc
}
fn view(x: f32) -> View {
    let (eye, at) = (Vec3::new(x, 0.0, 1.7), Vec3::new(x, 12.0, 0.6));
    let proj = Mat4::perspective_infinite_reverse_rh(0.9, W as f32 / H as f32, 0.05);
    View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y: 0.9 }
}
fn project(v: &View, p: Vec3) -> (f32, f32) { let q = v.view_proj * p.extend(1.0); ((q.x / q.w * 0.5 + 0.5) * W as f32, (0.5 - q.y / q.w * 0.5) * H as f32) }
fn red(p: &image::Rgba<u8>) -> bool { p[0] as i32 > p[1] as i32 + 40 && p[0] as i32 > p[2] as i32 + 40 }
fn renderer(sc: &Scene, steps: u32, msaa: bool) -> Renderer {
    let mut opt = Options::default();
    opt.tune.msaa = Some(msaa);
    let mut r = Renderer::new_headless((W, H), &opt).expect("renderer");
    r.set_scene_copy(true);
    r.set_glossy_ssr(steps);
    r.set_scene(sc);
    r
}
fn grab(r: &mut Renderer, v: &View, tag: &str) -> image::RgbaImage {
    let out = std::env::temp_dir().join(format!("trilit_glossy_ssr_{tag}.png"));
    r.frame(Some(v), None, Some(&out)).expect("frame");
    image::open(&out).expect("read shot").to_rgba8()
}
/// Red box on the floor (below the board's foot): (x0, x1, y0, y1, filled share)
fn image_box(img: &image::RgbaImage, v: &View) -> Option<(f32, f32, f32, f32, f32)> {
    let foot = project(v, Vec3::new(0.0, 12.0, 0.0)).1 + 2.0;
    let (mut x0, mut x1, mut y0, mut y1, mut n) = (u32::MAX, 0, u32::MAX, 0, 0);
    for (x, y, p) in img.enumerate_pixels() { if y as f32 > foot && red(p) { x0 = x0.min(x); x1 = x1.max(x); y0 = y0.min(y); y1 = y1.max(y); n += 1; } }
    (n > 0).then(|| (x0 as f32, x1 as f32 + 1.0, y0 as f32, y1 as f32 + 1.0, n as f32 / ((x1 - x0 + 1) * (y1 - y0 + 1)) as f32))
}
fn check(img: &image::RgbaImage, v: &View, what: &str) {
    let b = image_box(img, v).unwrap_or_else(|| panic!("{what}: the board does not show in the floor"));
    // mirror image: the board turned over below the floor
    let (l, r, low) = (project(v, Vec3::new(-3.0, 12.0, -3.0)).0, project(v, Vec3::new(3.0, 12.0, -3.0)).0, project(v, Vec3::new(0.0, 12.0, -3.0)).1);
    eprintln!("{what}: image x {:.0}..{:.0} (mirror {l:.1}..{r:.1}), foot row {:.0} (mirror {low:.1}), filled {:.3}", b.0, b.1, b.3, b.4);
    assert!((b.0 - l).abs() < 3.0 && (b.1 - r).abs() < 3.0, "{what}: sides {:.0}..{:.0}, a mirror gives {l:.1}..{r:.1}", b.0, b.1);
    assert!((b.3 - low).abs() < 4.0, "{what}: ends at row {:.0}, a mirror at {low:.1}", b.3);
    assert!(b.4 > 0.95, "{what}: holes in the reflection ({:.3} filled)", b.4);
}

#[test]
fn polished_floor_mirrors_what_stands_on_it() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for msaa in [false, true] {
        let mut r = renderer(&scene(0.05), 32, msaa);
        let v = view(0.0);
        assert!(image_box(&grab(&mut r, &v, "first"), &v).is_none(), "the first frame has no previous picture to read");
        check(&grab(&mut r, &v, "still"), &v, if msaa { "still, 4x MSAA" } else { "still" });
    }
}

/// The previous picture is read with the previous camera: the image stays under the board while the camera slides 0.3 m a frame (18 m/s)
#[test]
fn image_stays_put_while_the_camera_moves() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut r = renderer(&scene(0.05), 32, false);
    for k in 0..4 { r.frame(Some(&view(-1.2 + 0.3 * k as f32)), None, None).expect("frame"); }
    let v = view(0.0);
    let img = grab(&mut r, &v, "moving");
    check(&img, &v, "moving");
    // nothing red beside the board on the floor behind it, which the board covered a frame ago
    let (l, rr) = (project(&v, Vec3::new(-3.0, 12.0, 0.0)).0 - 3.0, project(&v, Vec3::new(3.0, 12.0, 0.0)).0 + 3.0);
    let n = img.enumerate_pixels().filter(|(x, _, p)| ((*x as f32) < l || *x as f32 > rr) && red(p)).count();
    assert_eq!(n, 0, "the board's last position shows beside it");
}

#[test]
fn off_rough_and_new_scene_leave_the_picture_alone() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let v = view(0.0);
    let shot = |rough: f32, steps: u32| { let mut r = renderer(&scene(rough), steps, false); for _ in 0..2 { r.frame(Some(&v), None, None).expect("frame"); } grab(&mut r, &v, "alone") };
    assert!(image_box(&shot(0.05, 0), &v).is_none(), "reflection although it is off");
    assert!(shot(0.6, 32) == shot(0.6, 0), "a rough floor changed");
    // a flat floor seen without the board mirrors only sky: rays must not hit the floor they start from
    let mut empty = scene(0.05);
    empty.parts.pop();
    let bare = |steps: u32| { let mut r = renderer(&empty, steps, false); for _ in 0..2 { r.frame(Some(&v), None, None).expect("frame"); } grab(&mut r, &v, &format!("bare{steps}")) };
    let (a, b) = (bare(32), bare(0));
    let n = a.pixels().zip(b.pixels()).filter(|(p, q)| p != q).count();
    assert_eq!(n, 0, "an empty floor reflects itself ({n} pixels)");
    // nothing of the old scene shows after a new one is set
    let mut r = renderer(&scene(0.05), 32, false);
    for _ in 0..3 { r.frame(Some(&v), None, None).expect("frame"); }
    r.set_scene(&empty);
    assert!(image_box(&grab(&mut r, &v, "swap"), &v).is_none(), "the old scene shows in the new one");
}
