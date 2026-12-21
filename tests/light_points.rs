//! Light points (`Renderer::add_light_points`): measured as the light a batch adds to the same frame without it.
//! - a far point smaller than `min_px` still covers about a disc of `min_px` pixels, dimmed by its true size but not below `far_min`
//! - a point behind an opaque wall adds nothing
//! - a directional point is dark behind its cone and follows `axis_min + (1 − axis_min)·f²` inside it
//! - per-point intensity and the batch's glow channel scale it from the next frame
//! - a flash star (`star > 0`) grows with its intensity and throws rays along the image axes, also with the camera rolled
//!   cargo test --release --test light_points
use glam::{Mat4, Vec3};
use trilit::lightpoints::{LightPoint, LightPointsId};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Material, Part, Scene, Vertex};

const W: u32 = 320;
const H: u32 = 240;
const FOV: f32 = 0.8;

fn quad(name: &str, a: Vec3, u: Vec3, v: Vec3, m: Material) -> Part {
    let n = u.cross(v).normalize();
    let vs = [a, a + u, a + u + v, a + v].iter().map(|p| Vertex { pos: (*p).into(), nrm: n.into(), uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] }).collect();
    Part::new(name, vs, vec![0, 1, 2, 0, 2, 3], m, vec![Mat4::IDENTITY])
}

/// Black floor far below, a black wall at y = 50 covering x < 0 (so points behind it at x < 0 are hidden), and a black backdrop at y = 3000 hiding the sky
fn scene() -> Scene {
    let black = Material { base: [0.0, 0.0, 0.0, 1.0], unlit: true, ..Default::default() };
    let mut sc = Scene::default();
    sc.parts.push(quad("floor", Vec3::new(-5000.0, -5000.0, -50.0), Vec3::X * 10000.0, Vec3::Y * 10000.0, black.clone()));
    sc.parts.push(quad("wall", Vec3::new(-200.0, 50.0, -50.0), Vec3::X * 200.0, Vec3::Z * 200.0, black.clone()));
    sc.parts.push(quad("backdrop", Vec3::new(-20000.0, 3000.0, -20000.0), Vec3::X * 40000.0, Vec3::Z * 40000.0, black));
    sc
}

/// Camera at the origin looking along +y
fn view() -> View {
    let eye = Vec3::ZERO;
    let at = Vec3::Y;
    let proj = Mat4::perspective_infinite_reverse_rh(FOV, W as f32 / H as f32, 0.1);
    View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: at, focus: at * 10.0, fov_y: FOV }
}
fn kpx() -> f32 { H as f32 / (2.0 * (FOV * 0.5).tan()) }

/// Sum of linear red over the frame and the number of pixels with any red
fn shot(r: &mut Renderer, name: &str) -> (f64, usize) {
    let out = std::env::temp_dir().join(format!("trilit_lightpoints_{name}.png"));
    r.frame(Some(&view()), None, Some(&out)).expect("frame");
    let img = image::open(&out).expect("read shot").to_rgba8();
    let mut s = 0.0; let mut n = 0;
    // Frames are stored sRGB-encoded: sum linear light
    let lin = |v: u8| { let c = v as f64 / 255.0; if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) } };
    for p in img.pixels() { assert!(p[0] < 250, "clipped at 8 bits"); s += lin(p[0]); if p[0] > 2 { n += 1; } }
    (s, n)
}

fn renderer() -> Renderer {
    let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    r.set_scene(&scene());
    r
}

fn red(pos: [f32; 3]) -> LightPoint { LightPoint { pos, color: [0.25, 0.0, 0.0], size_m: 0.5, min_px: 4.0, far_min: 0.35, ..Default::default() } }

fn with(r: &mut Renderer, pts: &[LightPoint], ch: u8, name: &str) -> (LightPointsId, (f64, usize)) {
    let id = r.add_light_points(pts, ch);
    let s = shot(r, name);
    (id, s)
}

#[test]
fn far_points_keep_min_size_and_far_floor() {
    let mut r = renderer();
    let (_, base) = (0, shot(&mut r, "base"));
    assert_eq!(base.1, 0, "background not black");
    // Near: true radius 0.5 m at 20 m = 0.5·kpx/20 px (well above min_px)
    let near_px = 0.5 * kpx() / 20.0;
    assert!(near_px > 6.0);
    let (id, near) = with(&mut r, &[red([10.0, 20.0, 0.0])], 0, "near");
    r.remove_light_points(id);
    // Far: true radius far below min_px, drawn at min_px and dimmed to far_min
    let (id, far) = with(&mut r, &[red([200.0, 2000.0, 0.0])], 0, "far");
    r.remove_light_points(id);
    let disc = |px: f32| std::f64::consts::PI * (px as f64) * (px as f64);
    // The glow falls to almost nothing near its edge, so the lit area is a share of the full disc
    assert!(far.1 > 4 && (far.1 as f64) < disc(4.0) * 1.2, "far point area {} px for a {} px disc", far.1, disc(4.0));
    assert!((near.1 as f64) > disc(near_px) * 0.2, "near point area {} px for a {} px disc", near.1, disc(near_px));
    // Per-pixel brightness at the centre: same shape, far one dimmed by far_min (0.35)
    let peak = |s: (f64, usize), px: f32| s.0 / disc(px);
    let ratio = peak(far, 4.0) / peak(near, near_px);
    assert!(ratio > 0.25 && ratio < 0.5, "far/near brightness {ratio} (far_min 0.35)");
}

#[test]
fn wall_hides_points_behind_it() {
    let mut r = renderer();
    let (id, open) = with(&mut r, &[red([10.0, 100.0, 0.0])], 0, "open");
    r.remove_light_points(id);
    let (_, hidden) = with(&mut r, &[red([-10.0, 100.0, 0.0])], 0, "hidden");
    assert!(open.1 > 0, "visible point not drawn");
    assert_eq!(hidden.1, 0, "point behind the wall drawn");
}

#[test]
fn directional_lobe_cone_and_axis_gain() {
    let mut r = renderer();
    let at = Vec3::new(0.0, 40.0, 0.0);
    let to_cam = (-at).normalize();
    let p = |dir: Vec3| LightPoint { dir: dir.into(), cone: [0.2, 0.02], axis_min: 0.45, ..red(at.into()) };
    let side = Vec3::X;
    let (id, axis) = with(&mut r, &[p(to_cam)], 0, "axis");
    r.remove_light_points(id);
    // 60° off the axis: f = 0.5, gain 0.45 + 0.55·0.25 = 0.5875
    let off = (to_cam * 0.5 + side * (0.75f32).sqrt()).normalize();
    let (id, half) = with(&mut r, &[p(off)], 0, "off");
    r.remove_light_points(id);
    let (_, back) = with(&mut r, &[p(-to_cam)], 0, "back");
    let k = half.0 / axis.0;
    assert!((k - 0.5875).abs() < 0.05, "off-axis gain {k}, want 0.5875");
    assert_eq!(back.1, 0, "light seen from behind its cone");
}

#[test]
fn intensity_and_channel_scale_the_batch() {
    let mut r = renderer();
    let pts = [red([5.0, 30.0, 0.0]), red([-5.0, 30.0, 2.0])];
    let (id, full) = with(&mut r, &pts, 6, "full");
    assert!(r.update_light_point_intensity(id, 1, &[0.0]));
    let one = shot(&mut r, "one");
    assert!((one.0 / full.0 - 0.5).abs() < 0.05, "one of two points off: {}", one.0 / full.0);
    assert!(!r.update_light_point_intensity(id, 1, &[0.0, 0.0]), "range past the end accepted");
    r.set_glow_gain(6, 0.0);
    assert_eq!(shot(&mut r, "ch_off").1, 0, "channel gain 0 still drawn");
    r.set_glow_gain(6, 2.0);
    let two = shot(&mut r, "ch_two");
    assert!(two.0 > one.0 * 1.5, "channel gain 2 not brighter: {} vs {}", two.0, one.0);
}

/// Red channel of the frame (0..255), seen from the origin along +y with the camera rolled by `roll` radians
fn red_img(r: &mut Renderer, roll: f32, name: &str) -> image::RgbaImage {
    let up = glam::Quat::from_rotation_y(roll) * Vec3::Z;
    let proj = Mat4::perspective_infinite_reverse_rh(FOV, W as f32 / H as f32, 0.1);
    let v = View { view_proj: proj * Mat4::look_at_rh(Vec3::ZERO, Vec3::Y, up), eye: Vec3::ZERO, fwd: Vec3::Y, focus: Vec3::Y * 10.0, fov_y: FOV };
    let out = std::env::temp_dir().join(format!("trilit_lightpoints_{name}.png"));
    r.frame(Some(&v), None, Some(&out)).expect("frame");
    image::open(&out).expect("read shot").to_rgba8()
}

#[test]
fn flash_star_grows_and_throws_screen_rays() {
    let mut r = renderer();
    // Point dead ahead, in front of the wall: drawn at min_px 4, so a full flash (star 11) is 48 px across its half width
    let star = LightPoint { pos: [0.0, 40.0, 0.0], color: [1.0, 0.0, 0.0], size_m: 0.05, min_px: 4.0, far_min: 1.0, star: 11.0, ..Default::default() };
    let id = r.add_light_points(&[star], 0);
    let (cx, cy) = (W / 2, H / 2);
    let at = |img: &image::RgbaImage, dx: f32, dy: f32| img.get_pixel((cx as f32 + dx).round() as u32, (cy as f32 - dy).round() as u32)[0];
    for (roll, tag) in [(0.0f32, "flash"), (0.5, "flash_roll")] {
        let img = red_img(&mut r, roll, tag);
        // Along the image axes at 30 px: a ray. Same radius at 22.5° between the rays: only the faint halo
        let on = [at(&img, 30.0, 0.0), at(&img, -30.0, 0.0), at(&img, 0.0, 30.0), at(&img, 0.0, -30.0)];
        let (s, c) = (30.0 * 0.3827, 30.0 * 0.9239);
        let off = [at(&img, c, s), at(&img, -c, -s), at(&img, s, c), at(&img, -s, -c)];
        eprintln!("{tag}: rays {on:?}, between {off:?}");
        let (lo, hi) = (*on.iter().min().unwrap(), *off.iter().max().unwrap());
        assert!(lo as f32 > hi as f32 * 2.0 && lo > 30, "{tag}: rays along the image axes ({on:?}) must stand out from between them ({off:?})");
    }
    // Half flash: the star is 26 px across, so 30 px out is dark while 15 px out is still a ray
    assert!(r.update_light_point_intensity(id, 0, &[0.5]));
    let img = red_img(&mut r, 0.0, "flash_half");
    let (near, far) = (at(&img, 15.0, 0.0), at(&img, 30.0, 0.0));
    eprintln!("half flash: 15 px {near}, 30 px {far}");
    assert!(near > 20 && far < 3, "half flash extent: 15 px {near}, 30 px {far}");
    // No flash: nothing drawn
    assert!(r.update_light_point_intensity(id, 0, &[0.0]));
    let img = red_img(&mut r, 0.0, "flash_off");
    assert!(img.pixels().all(|p| p[0] <= 2), "flash level 0 still drawn");
}
