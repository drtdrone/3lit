//! Exposure checks: exposure 1 without tone mapping keeps the post pass off and the picture bit-identical;
//! exposure scales the whole screen (sky included) linearly before tone mapping.
//!   cargo test --release --test exposure
use glam::{Mat4, Vec3};
use trilit::render::{Options, Post, Renderer, View};
use trilit::scene::{Material, Part, Scene, Vertex};

const W: u32 = 128;
const H: u32 = 96;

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

/// Daylight scene: default sky and sun, a grey ground slab and a red box, seen with the horizon in frame.
fn day_scene() -> Scene {
    let mut sc = Scene::default();
    let (v, i) = cube();
    sc.parts.push(Part::new("ground", v.clone(), i.clone(), Material { base: [0.35, 0.35, 0.33, 1.0], ..Default::default() },
        vec![Mat4::from_scale_rotation_translation(Vec3::new(40.0, 40.0, 0.2), glam::Quat::IDENTITY, Vec3::new(0.0, 0.0, -0.1))]));
    sc.parts.push(Part::new("box", v, i, Material { base: [0.7, 0.2, 0.15, 1.0], ..Default::default() },
        vec![Mat4::from_translation(Vec3::new(0.0, 0.0, 0.5))]));
    sc
}

fn view() -> View {
    let fov_y = 50f32.to_radians();
    let (eye, at) = (Vec3::new(2.0, -4.0, 1.6), Vec3::new(0.0, 0.0, 1.2));
    let proj = Mat4::perspective_infinite_reverse_rh(fov_y, W as f32 / H as f32, 0.05);
    View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y }
}

fn render(post: Post, later: &[Post], tag: &str) -> image::RgbaImage { render_as(post, later, tag, false, None) }

fn render_as(post: Post, later: &[Post], tag: &str, compact: bool, msaa: Option<bool>) -> image::RgbaImage {
    let mut opt = Options::default();
    opt.tune.post = post;
    opt.tune.compact_hdr = compact;
    opt.tune.msaa = msaa;
    let mut r = Renderer::new_headless((W, H), &opt).expect("renderer");
    for p in later { r.set_post(*p); }
    r.set_scene(&day_scene());
    let out = std::env::temp_dir().join(format!("trilit_exposure_{tag}.png"));
    for k in 0..3 { r.frame(Some(&view()), None, (k == 2).then_some(out.as_path())).expect("frame"); }
    image::open(&out).expect("read shot").to_rgba8()
}

fn lin(c: u8) -> f32 {
    let c = c as f32 / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// Exposure 1 with no tone mapping, bloom or FXAA leaves the post pass off: same picture, bit for bit.
#[test]
fn exposure_one_is_identity() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let one = Post { exposure: 1.0, ..Post::default() };
    assert!(!one.active() && !Post { exposure: 1.00005, ..one }.active(), "exposure 1 must not turn the post pass on");
    assert!(Post { exposure: 0.5, ..one }.active(), "exposure other than 1 must turn the post pass on");

    let base = render(Post::default(), &[], "default");
    let same = render(one, &[], "one");
    let near = render(Post { exposure: 1.00005, ..one }, &[], "near_one");
    let back = render(Post::default(), &[Post { exposure: 0.5, ..one }, one], "set_half_one");
    let mean = base.pixels().map(|p| p[0] as u32 + p[1] as u32 + p[2] as u32).sum::<u32>() as f32 / (3 * W * H) as f32;
    eprintln!("day picture mean {mean:.1}");
    assert!(mean > 40.0, "day picture must be lit (mean {mean:.1})");
    for (name, img) in [("explicit exposure 1", &same), ("exposure 1.00005", &near), ("set_post exposure 1", &back)] {
        let diff = base.pixels().zip(img.pixels()).filter(|(a, b)| a != b).count();
        assert_eq!(diff, 0, "{name}: {diff} pixels differ from the default picture");
    }
}

/// Exposure is a linear multiply on the whole HDR picture before tone mapping: sky and lit surfaces both halve at 0.5,
/// and forcing the post pass on at exposure 1 gives the same picture within rounding.
#[test]
fn exposure_scales_whole_screen_linearly() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // The post pass needs the HDR scene target, chosen when the renderer is made: start with post on.
    let on = Post { exposure: 1.0002, ..Post::default() };
    let full = render(on, &[], "hdr_one");
    let half = render(on, &[Post { exposure: 0.5, ..Post::default() }], "hdr_half");
    let base = render(Post::default(), &[], "ldr_one");

    let worst = base.pixels().zip(full.pixels()).flat_map(|(a, b)| (0..3).map(move |c| (a[c] as i32 - b[c] as i32).abs())).max().unwrap_or(0);
    eprintln!("post pass at exposure 1: largest channel difference {worst}");
    assert!(worst <= 1, "post pass at exposure 1 must match the plain picture within 1 step (got {worst})");

    let (mut sky, mut lit) = (Vec::new(), Vec::new());
    for (y, row) in full.rows().enumerate() {
        for (x, p) in row.enumerate() {
            let f = (0..3).map(|c| lin(p[c])).fold(0.0, f32::max);
            if f < 0.08 || f > 0.98 { continue; }
            let q = half.get_pixel(x as u32, y as u32);
            let h = (0..3).map(|c| lin(q[c])).fold(0.0, f32::max);
            if y < H as usize / 5 { sky.push(h / f) } else if y > H as usize * 3 / 5 { lit.push(h / f) }
        }
    }
    let avg = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
    eprintln!("exposure 0.5 ratio: sky {:.3} ({} px), ground {:.3} ({} px)", avg(&sky), sky.len(), avg(&lit), lit.len());
    assert!(sky.len() > 100 && lit.len() > 100, "need sky and ground samples ({} / {})", sky.len(), lit.len());
    for (name, v) in [("sky", &sky), ("ground", &lit)] {
        let a = avg(v);
        assert!((a - 0.5).abs() < 0.03, "{name}: exposure 0.5 should halve linear brightness (ratio {a:.3})");
    }
}

/// The small HDR format (`Tune::compact_hdr`) is close to the full one, with and without multisampling, and it is not what one gets
/// without asking for it: its coarse steps show
#[test]
fn compact_hdr_is_close_and_opt_in() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    assert!(!Options::default().tune.compact_hdr, "compact HDR must be asked for");
    let on = Post { exposure: 1.0002, ..Post::default() };
    for msaa in [false, true] {
        let full = render_as(on, &[], "full", false, Some(msaa));
        let small = render_as(on, &[], "compact", true, Some(msaa));
        let worst = full.pixels().zip(small.pixels()).flat_map(|(a, b)| (0..3).map(move |c| (a[c] as i32 - b[c] as i32).abs())).max().unwrap_or(0);
        eprintln!("compact HDR, msaa {msaa}: largest channel difference {worst}");
        assert!(worst <= 4, "compact HDR must stay within 4 steps of the full format (got {worst})");
    }
    // Without the post pass there is no HDR picture, and nothing changes
    let (a, b) = (render(Post::default(), &[], "ldr"), render_as(Post::default(), &[], "ldr_compact", true, None));
    assert!(a == b, "compact HDR must do nothing without the post pass");
}
