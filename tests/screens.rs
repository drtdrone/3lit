//! Live screens: CPU pixels, overlay drawing and a second camera fill a screen; a material, the main overlay and a read-back show it.
//!   cargo test --release --test screens
use glam::{Mat4, Vec3};
use trilit::overlay::{Draw, Frame, TexId, TexWrite, Vertex as UiVertex};
use trilit::render::{Options, Post, Renderer, View};
use trilit::scene::{Material, Part, Scene, Vertex};
use trilit::screens::ScreenId;

const W: u32 = 160;
const H: u32 = 120;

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

/// Unit panel in the x-z plane facing −y: u runs along +x, v down −z (texture top at the top edge)
fn panel() -> (Vec<Vertex>, Vec<u32>) {
    let n = [0.0, -1.0, 0.0];
    let v = [(-0.5, -0.5, 0.0, 1.0), (0.5, -0.5, 1.0, 1.0), (0.5, 0.5, 1.0, 0.0), (-0.5, 0.5, 0.0, 0.0)]
        .map(|(x, z, u, t)| Vertex { pos: [x, 0.0, z], nrm: n, uv: [u, t], col: [1.0; 4], ext: [0.0; 4] });
    (v.to_vec(), vec![0, 1, 2, 0, 2, 3])
}

/// Ground slab, a red box at the origin, and (with a screen) a 1.6 × 0.9 m panel 2 m in front of the main camera
fn scene(screen: Option<(ScreenId, bool)>) -> Scene {
    let mut sc = Scene::default();
    let (v, i) = cube();
    sc.parts.push(Part::new("ground", v.clone(), i.clone(), Material { base: [0.35, 0.35, 0.33, 1.0], ..Default::default() },
        vec![Mat4::from_scale_rotation_translation(Vec3::new(40.0, 40.0, 0.2), glam::Quat::IDENTITY, Vec3::new(0.0, 0.0, -0.1))]));
    sc.parts.push(Part::new("box", v, i, Material { base: [0.8, 0.1, 0.08, 1.0], ..Default::default() },
        vec![Mat4::from_translation(Vec3::new(0.0, 0.0, 0.5))]));
    if let Some((id, unlit)) = screen {
        let (pv, pi) = panel();
        let mat = if unlit { Material { base: [1.0; 4], unlit: true, double: true, screen: Some(id), ..Default::default() } }
            else { Material { base: [0.02, 0.02, 0.02, 1.0], emissive: [1.0; 3], double: true, screen: Some(id), ..Default::default() } };
        sc.parts.push(Part::new("panel", pv, pi, mat, vec![Mat4::from_scale_rotation_translation(Vec3::new(1.6, 1.0, 0.9), glam::Quat::IDENTITY, Vec3::new(0.0, -2.0, 1.2))]));
    }
    sc
}

fn look(eye: Vec3, at: Vec3, w: u32, h: u32) -> View {
    let fov_y = 50f32.to_radians();
    let proj = Mat4::perspective_infinite_reverse_rh(fov_y, w as f32 / h as f32, 0.05);
    View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y }
}
/// Main camera: straight at the panel (the panel fills the middle of the picture)
fn main_view() -> View { look(Vec3::new(0.0, -4.0, 1.2), Vec3::new(0.0, -2.0, 1.2), W, H) }
/// Screen camera: at the red box from the side, sky in the top rows
fn feed_view(w: u32, h: u32) -> View { look(Vec3::new(4.0, 2.5, 1.4), Vec3::new(0.0, 0.0, 0.9), w, h) }

fn shot(r: &mut Renderer, tag: &str, ui: Option<Frame>) -> image::RgbaImage {
    let out = std::env::temp_dir().join(format!("trilit_screens_{tag}.png"));
    r.frame(Some(&main_view()), ui, Some(out.as_path())).expect("frame");
    image::open(&out).expect("read shot").to_rgba8()
}
fn px(img: &image::RgbaImage, x: f32, y: f32) -> [u8; 3] { let p = img.get_pixel((x * img.width() as f32) as u32, (y * img.height() as f32) as u32); [p[0], p[1], p[2]] }
fn at(rgba: &[u8], w: u32, x: u32, y: u32) -> [u8; 3] { let k = ((y * w + x) * 4) as usize; [rgba[k], rgba[k + 1], rgba[k + 2]] }
fn near(a: [u8; 3], b: [u8; 3], tol: i32) -> bool { (0..3).all(|k| (a[k] as i32 - b[k] as i32).abs() <= tol) }

/// Panel x (0..1 across the panel) → main-picture x. The panel spans x ±0.8 m at 2 m (tan ±0.4) against a half-width tan(25°)·aspect
fn panel_x(u: f32) -> f32 { let half = 25f32.to_radians().tan() * W as f32 / H as f32; 0.5 + (u - 0.5) * 0.8 / (2.0 * half) }

/// Pixels written from the CPU show on a lit panel as its emissive image; before the write the panel is dark
#[test]
fn written_pixels_show_on_a_lit_panel() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    let id = r.add_screen([64, 32]);
    r.set_scene(&scene(Some((id, false))));
    let dark = shot(&mut r, "dark", None);
    let d = px(&dark, 0.5, 0.5);
    assert!(d.iter().all(|&c| c < 60), "a black screen leaves the panel dark: {d:?}");
    let mut rgba = vec![0u8; 64 * 32 * 4];
    for y in 0..32 { for x in 0..64 { let k = (y * 64 + x) * 4; rgba[k..k + 4].copy_from_slice(if x < 32 { &[20, 230, 40, 255] } else { &[30, 60, 240, 255] }); } }
    assert!(r.write_screen(id, [0, 0], [64, 32], &rgba));
    assert!(!r.write_screen(id, [40, 0], [32, 32], &rgba), "a rectangle past the edge is refused");
    let lit = shot(&mut r, "written", None);
    let (l, rt) = (px(&lit, panel_x(0.25), 0.5), px(&lit, panel_x(0.75), 0.5));
    eprintln!("panel left {l:?} right {rt:?}");
    assert!(l[1] > 200 && l[0] < 80 && l[2] < 90, "left half green: {l:?}");
    assert!(rt[2] > 210 && rt[0] < 80 && rt[1] < 110, "right half blue: {rt:?}");
}

/// The scene seen from a second camera fills the screen: read back it shows the red box under sky, and an unlit panel shows the same picture
#[test]
fn camera_feed_shows_on_the_panel_and_reads_back() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (sw, sh) = (96, 54);
    let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    let id = r.add_screen([sw, sh]);
    r.set_scene(&scene(Some((id, true))));
    shot(&mut r, "warm", None);
    assert!(r.render_screen(id, &feed_view(sw, sh)));
    let feed = r.read_screen(id).expect("read back");
    assert_eq!(feed.len(), (sw * sh * 4) as usize);
    let (mid, sky) = (at(&feed, sw, sw / 2, sh / 2 + 4), at(&feed, sw, sw / 2, 2));
    eprintln!("feed box {mid:?} sky {sky:?}");
    assert!(mid[0] as f32 > 1.6 * mid[1] as f32 && mid[0] > 60, "the box is red in the feed: {mid:?}");
    assert!(sky[2] > sky[0] && sky[2] > 100, "sky at the top of the feed: {sky:?}");
    let main = shot(&mut r, "feed", None);
    // Panel centre = screen centre; unlit panel colour = screen colour
    let (pc, sc) = (px(&main, 0.5, 0.5), at(&feed, sw, sw / 2, sh / 2));
    eprintln!("panel centre {pc:?} screen centre {sc:?}");
    assert!(near(pc, sc, 10), "panel shows the feed: {pc:?} vs {sc:?}");
}

/// Drawing the second camera does not change the main picture (it submits its own work and leaves the main view's state alone)
#[test]
fn camera_feed_leaves_the_main_view_unchanged() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let run = |feed: bool| {
        let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
        let id = r.add_screen([96, 54]);
        r.set_scene(&scene(None));
        let mut last = None;
        for k in 0..4 {
            if feed { assert!(r.render_screen(id, &feed_view(96, 54))); }
            let out = std::env::temp_dir().join(format!("trilit_screens_main_{feed}.png"));
            r.frame(Some(&look(Vec3::new(3.0, -4.0, 1.8), Vec3::new(0.0, 0.0, 0.6), W, H)), None, (k == 3).then_some(out.as_path())).expect("frame");
            if k == 3 { last = Some(image::open(&out).expect("read").to_rgba8()); }
        }
        last.expect("shot")
    };
    let (a, b) = (run(false), run(true));
    let diff = a.pixels().zip(b.pixels()).filter(|(p, q)| p != q).count();
    assert_eq!(diff, 0, "{diff} main-view pixels changed by drawing the feed");
}

/// The feed follows the main view's exposure (post pass on): exposure 0.5 halves the linear sky
#[test]
fn camera_feed_follows_exposure() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let feed = |exposure: f32| {
        let mut opt = Options::default();
        opt.tune.post = Post { exposure, ..Post::default() };
        let mut r = Renderer::new_headless((W, H), &opt).expect("renderer");
        let id = r.add_screen([96, 54]);
        r.set_scene(&scene(None));
        shot(&mut r, "exp", None);
        assert!(r.render_screen(id, &feed_view(96, 54)));
        r.read_screen(id).expect("read")
    };
    let lin = |c: u8| { let c = c as f32 / 255.0; if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) } };
    let (plain, one, half) = (feed(1.0), feed(1.0002), feed(0.5));
    let max = plain.iter().zip(&one).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap_or(0);
    assert!(max <= 2, "the post pass at exposure 1 matches the direct path (max channel diff {max})");
    let s = |f: &[u8]| { let p = at(f, 96, 48, 2); lin(p[2]) };
    let k = s(&half) / s(&plain);
    eprintln!("sky blue ratio at exposure 0.5: {k:.3}");
    assert!((k - 0.5).abs() < 0.04, "exposure 0.5 halves the sky: {k:.3}");
}

/// Overlay triangles draw into a screen (cleared, or over a camera feed as an OSD); a screen copies into another; the main overlay shows a screen
#[test]
fn overlay_draws_into_and_shows_a_screen() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    let (a, b) = (r.add_screen([64, 32]), r.add_screen([64, 32]));
    r.set_scene(&scene(None));
    shot(&mut r, "ov_warm", None);
    let white = TexId(7);
    let rect = |x0: f32, y0: f32, x1: f32, y1: f32, c: [u8; 4], uv: [f32; 4]| -> [UiVertex; 4] {
        [(x0, y0, uv[0], uv[1]), (x1, y0, uv[2], uv[1]), (x1, y1, uv[2], uv[3]), (x0, y1, uv[0], uv[3])].map(|(x, y, u, v)| UiVertex { pos: [x, y], uv: [u, v], color: c })
    };
    let verts = rect(0.0, 0.0, 32.0, 16.0, [255; 4], [0.5; 4]);
    let idx = [0u32, 1, 2, 0, 2, 3];
    let draws = [Draw { tex: white, clip: [0.0, 0.0, 64.0, 32.0], indices: 0..6, base_vertex: 0 }];
    let writes = [TexWrite { id: white, full: Some([1, 1]), pos: [0, 0], size: [1, 1], rgba: &[255; 4], linear: false }];
    assert!(r.draw_screen(a, Frame { verts: &verts, indices: &idx, draws: &draws, writes: &writes, free: &[], scale: 1.0 }, Some([0.0; 3])));
    let px_a = r.read_screen(a).expect("read");
    assert!(near(at(&px_a, 64, 8, 8), [255; 3], 1) && near(at(&px_a, 64, 48, 24), [0; 3], 1), "white quarter on black: {:?} {:?}", at(&px_a, 64, 8, 8), at(&px_a, 64, 48, 24));
    // OSD over a camera feed: the feed stays outside the drawn rectangle
    assert!(r.render_screen(b, &feed_view(64, 32)));
    let before = r.read_screen(b).expect("read");
    assert!(r.draw_screen(b, Frame { verts: &verts, indices: &idx, draws: &draws, writes: &[], free: &[], scale: 1.0 }, None));
    let after = r.read_screen(b).expect("read");
    assert!(near(at(&after, 64, 8, 8), [255; 3], 1), "OSD drawn over the feed");
    assert_eq!(at(&after, 64, 48, 24), at(&before, 64, 48, 24), "the feed is kept outside the OSD");
    // Copy (delay ring) and show in the main overlay
    assert!(r.copy_screen(a, b));
    assert_eq!(r.read_screen(b).expect("read"), px_a, "copied screen matches");
    assert!(r.screen_in_overlay(b, TexId(9)));
    let sv = rect(20.0, 20.0, 84.0, 52.0, [255; 4], [0.0, 0.0, 1.0, 1.0]);
    let sd = [Draw { tex: TexId(9), clip: [0.0, 0.0, W as f32, H as f32], indices: 0..6, base_vertex: 0 }];
    let main = shot(&mut r, "ov_main", Some(Frame { verts: &sv, indices: &idx, draws: &sd, writes: &[], free: &[], scale: 1.0 }));
    let (tl, br) = (main.get_pixel(28, 26), main.get_pixel(76, 46));
    assert!(near([tl[0], tl[1], tl[2]], [255; 3], 2) && near([br[0], br[1], br[2]], [0; 3], 2), "screen shown in the overlay rectangle: {tl:?} {br:?}");
}

/// With MSAA the feed resolves through the screen's own multisample target, directly and through the post pass, and matches the plain picture
#[test]
fn camera_feed_with_msaa() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let feed = |msaa: bool, exposure: f32| {
        let mut opt = Options::default();
        opt.tune.msaa = Some(msaa);
        opt.tune.post = Post { exposure, ..Post::default() };
        let mut r = Renderer::new_headless((W, H), &opt).expect("renderer");
        let id = r.add_screen([96, 54]);
        r.set_scene(&scene(Some((id, false))));
        shot(&mut r, "msaa", None);
        assert!(r.render_screen(id, &feed_view(96, 54)));
        r.read_screen(id).expect("read")
    };
    let plain = feed(false, 1.0);
    for (exposure, tag) in [(1.0, "direct"), (1.0002, "post")] {
        let ms = feed(true, exposure);
        // Edges differ by anti-aliasing; flat areas (box face, sky, ground) match
        for (x, y) in [(48, 31), (48, 2), (10, 50)] {
            assert!(near(at(&ms, 96, x, y), at(&plain, 96, x, y), 3), "MSAA {tag} feed at ({x},{y}): {:?} vs {:?}", at(&ms, 96, x, y), at(&plain, 96, x, y));
        }
    }
}
