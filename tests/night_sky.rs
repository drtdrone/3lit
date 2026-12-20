//! Night sky (`Env::night`): a black sky with no sun, so only the night terms show.
//! - `night: None` and a night sky with every term at 0 give the same day picture
//! - stars show above the horizon only, and fewer with a brighter limiting magnitude
//! - stars turn with `sky_rot`: turning the camera and the sky together gives the same picture
//! - city glow lights the low sky more than the high sky; the twilight glow sits toward the sun's bearing
//!   cargo test --release --test night_sky
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, NightSky, Part, Scene, Vertex};

const W: u32 = 320;
const H: u32 = 240;
const FOV: f32 = 1.0;

fn dark_env(night: Option<NightSky>) -> Env {
    Env { sun_dir: Vec3::new(0.0, 1.0, -0.3).normalize().into(), sun: [0.0; 3], hemi_sky: [0.0; 3], hemi_ground: [0.0; 3], shadow: false,
          zenith: [0.0; 3], horizon: [0.0; 3], sun_disc: [0.0; 3], sun_visible: 0.0, night, ..Env::default() }
}

/// Yaw from +x toward +y, pitch up
fn view(yaw: f32, pitch: f32) -> View {
    let eye = Vec3::ZERO;
    let fwd = Vec3::new(yaw.cos() * pitch.cos(), yaw.sin() * pitch.cos(), pitch.sin());
    let proj = Mat4::perspective_infinite_reverse_rh(FOV, W as f32 / H as f32, 0.1);
    View { view_proj: proj * Mat4::look_to_rh(eye, fwd, Vec3::Z), eye, fwd, focus: fwd * 10.0, fov_y: FOV }
}

fn shot(env: Env, v: &View, name: &str) -> image::RgbaImage {
    let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    // A black floor far below (a scene needs a part to draw)
    let vs = [[-1e4f32, -1e4, -500.0], [1e4, -1e4, -500.0], [1e4, 1e4, -500.0], [-1e4, 1e4, -500.0]].iter().map(|p| Vertex { pos: *p, nrm: [0.0, 0.0, 1.0], uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] }).collect();
    let floor = Part::new("floor", vs, vec![0, 1, 2, 0, 2, 3], Material { base: [0.0, 0.0, 0.0, 1.0], unlit: true, ..Default::default() }, vec![Mat4::IDENTITY]);
    let sc = Scene { env: Some(env), parts: vec![floor], ..Default::default() };
    r.set_scene(&sc);
    let out = std::env::temp_dir().join(format!("trilit_night_{name}.png"));
    r.frame(Some(v), None, Some(&out)).expect("frame");
    image::open(&out).expect("read shot").to_rgba8()
}

/// Lit pixels (any channel above 8) in rows y0..y1
fn lit(img: &image::RgbaImage, y0: u32, y1: u32) -> usize {
    (y0..y1).flat_map(|y| (0..W).map(move |x| (x, y))).filter(|&(x, y)| { let p = img.get_pixel(x, y); p[0].max(p[1]).max(p[2]) > 8 }).count()
}
fn mean_diff(a: &image::RgbaImage, b: &image::RgbaImage) -> f64 {
    a.pixels().zip(b.pixels()).map(|(p, q)| (0..3).map(|c| (p[c] as f64 - q[c] as f64).abs()).sum::<f64>() / 3.0).sum::<f64>() / (W * H) as f64
}
fn stars_only() -> NightSky { NightSky { milky_way: 0.0, ..NightSky::default() } }

#[test]
fn day_picture_unchanged() {
    let v = view(0.3, 0.2);
    let none = shot(Env::default(), &v, "day_none");
    let zero = shot(Env { night: Some(NightSky { stars: 0.0, milky_way: 0.0, ..NightSky::default() }), ..Env::default() }, &v, "day_zero");
    assert_eq!(none, zero, "a night sky with every term at 0 changed the day picture");
}

#[test]
fn stars_above_horizon_and_limiting_magnitude() {
    // Level camera: the horizon is the middle row
    let v = view(0.0, 0.0);
    assert_eq!(lit(&shot(dark_env(None), &v, "none"), 0, H), 0, "dark sky not black");
    let img = shot(dark_env(Some(stars_only())), &v, "mag6");
    let above = lit(&img, 0, H / 2 - 4);
    assert!(above > 20, "too few stars: {above}");
    assert_eq!(lit(&img, H / 2 + 12, H), 0, "stars below the horizon");
    let city = lit(&shot(dark_env(Some(NightSky { mag_limit: 3.0, ..stars_only() })), &v, "mag3"), 0, H / 2 - 4);
    assert!(city * 3 < above, "limit 3 should show far fewer stars than limit 6: {city} vs {above}");
}

#[test]
fn stars_turn_with_sky_rot() {
    let a = 0.7f32;
    let (c, s) = (a.cos(), a.sin());
    // e = sky_rot · d: a camera turned by Rz(a) sees the same stars when sky_rot = Rz(−a)
    let rz_neg = [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]];
    let base = shot(dark_env(Some(stars_only())), &view(0.0, 0.6), "rot_base");
    let turned_cam = shot(dark_env(Some(stars_only())), &view(a, 0.6), "rot_cam");
    let turned_both = shot(dark_env(Some(NightSky { sky_rot: rz_neg, ..stars_only() })), &view(a, 0.6), "rot_both");
    let moved = mean_diff(&base, &turned_cam);
    let same = mean_diff(&base, &turned_both);
    assert!(moved > 0.2, "turning the camera did not move the stars: {moved}");
    assert!(same < moved * 0.1, "stars did not turn with sky_rot: {same} vs {moved}");
}

#[test]
fn city_and_twilight_glow() {
    let v = view(1.5708, 0.0); // looking north (+y), the sun's bearing
    let img = shot(dark_env(Some(NightSky { stars: 0.0, milky_way: 0.0, city_glow: [0.2, 0.1, 0.0], ..NightSky::default() })), &v, "city");
    let (low, high) = (img.get_pixel(W / 2, H / 2 - 4)[0], img.get_pixel(W / 2, 2)[0]);
    assert!(low > high + 20, "city glow should light the low sky more: low {low}, high {high}");
    let tw = |yaw: f32, name: &str| shot(dark_env(Some(NightSky { stars: 0.0, milky_way: 0.0, night_w: 1.0, glow: [0.3, 0.12, 0.03], ..NightSky::default() })), &view(yaw, 0.0), name);
    let (toward, away) = (tw(1.5708, "tw_toward"), tw(-1.5708, "tw_away"));
    let (t, a) = (toward.get_pixel(W / 2, H / 2 - 4)[0], away.get_pixel(W / 2, H / 2 - 4)[0]);
    assert!(t > 40 && a < 4, "twilight glow should sit toward the sun's bearing: toward {t}, away {a}");
}
