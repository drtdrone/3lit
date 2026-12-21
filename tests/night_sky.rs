//! Night sky (`Env::night`): a black sky with no sun, so only the night terms show.
//! - `night: None` and a night sky with every term at 0 give the same day picture
//! - stars show above the horizon only, and fewer with a brighter limiting magnitude
//! - stars turn with `sky_rot`: turning the camera and the sky together gives the same picture
//! - city glow lights the low sky more than the high sky; the twilight glow sits toward the sun's bearing
//! - the moon: a full disc is lit across, a half moon on the side of `moon_sun_dir`, a new moon is dark; below the horizon it is not drawn;
//!   at real size and distance it has the real angular size, and a camera flown up to it sees a large sphere
//! - a sun below the horizon gives no disc and no sun light (the same picture as a sun of colour 0)
//!   cargo test --release --test night_sky
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, NightSky, Part, Scene, Vertex, MOON_DISTANCE, MOON_RADIUS};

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

/// A moon in direction dir at a tenth of the real distance (a disc about 11 px wide here) with its lit side toward −y
fn moon(illum: f32, dir: Vec3) -> NightSky {
    NightSky { stars: 0.0, milky_way: 0.0, moon_pos: (dir.normalize() * MOON_DISTANCE * 0.1).into(), moon_k: 1.0, moon_illum: illum, moon_color: [1.0; 3],
               moon_sun_dir: sun_for(illum, dir.normalize()).into(), ..NightSky::default() }
}
/// Sun direction giving lit fraction illum, turned from the moon toward −y
fn sun_for(illum: f32, m: Vec3) -> Vec3 {
    let b = (Vec3::NEG_Y - m * -m.y).normalize();
    let k = 1.0 - 2.0 * illum;
    m * k + b * (1.0 - k * k).sqrt()
}
fn red(img: &image::RgbaImage, x: u32, y: u32) -> u8 { img.get_pixel(x, y)[0] }
/// The dark side keeps earthshine (3.5 % of the lit side, about 50 of 255 after the sRGB curve); a lit side is above 120
const DARK: u8 = 70;

#[test]
fn moon_phases() {
    // Looking +x and up 0.3 rad at the moon: screen right is −y, the sun's side
    let v = view(0.0, 0.3);
    let (cx, cy) = (W / 2, H / 2);
    let full = shot(dark_env(Some(moon(1.0, v.fwd))), &v, "moon_full");
    let (l, c, r) = (red(&full, cx - 7, cy), red(&full, cx, cy), red(&full, cx + 7, cy));
    assert!(l > 120 && c > 120 && r > 120, "full moon not lit across: {l} {c} {r}");
    let half = shot(dark_env(Some(NightSky { moon_in_air: false, ..moon(0.5, v.fwd) })), &v, "moon_half");
    let (l, r) = (red(&half, cx - 7, cy), red(&half, cx + 7, cy));
    assert!(r > 120 && l < DARK, "half moon should be lit on the sun's side (right): left {l}, right {r}");
    let new = shot(dark_env(Some(moon(0.0, v.fwd))), &v, "moon_new");
    let (l, c, r) = (red(&new, cx - 7, cy), red(&new, cx, cy), red(&new, cx + 7, cy));
    assert!(l.max(c).max(r) < DARK, "new moon should be dark: {l} {c} {r}");
    // The glow around the disc follows the lit fraction
    let (gf, gn) = (red(&full, cx + 20, cy), red(&new, cx + 20, cy));
    assert!(gf > gn + 8, "glow should be brighter at full moon: full {gf}, new {gn}");
    // The phase from moon_illum alone (no sun direction): lit side down
    let derived = shot(dark_env(Some(NightSky { moon_sun_dir: [0.0; 3], moon_in_air: false, ..moon(0.5, v.fwd) })), &v, "moon_half_down");
    let (top, bottom) = (red(&derived, cx, cy - 7), red(&derived, cx, cy + 7));
    assert!(bottom > 120 && top < DARK, "half moon from moon_illum should be lit below: top {top}, bottom {bottom}");
}

#[test]
fn moon_below_horizon_hidden() {
    let v = view(0.0, 0.0);
    let a = shot(dark_env(Some(NightSky { moon_k: 0.0, ..moon(1.0, Vec3::X) })), &v, "moon_off");
    let up = shot(dark_env(Some(moon(1.0, Vec3::new(1.0, 0.0, 0.08)))), &v, "moon_up");
    let below = shot(dark_env(Some(moon(1.0, Vec3::new(1.0, 0.0, -0.08)))), &v, "moon_below");
    assert!(lit(&up, 0, H) > 50, "a moon above the horizon should show");
    assert_eq!(a, below, "a moon below the horizon was drawn");
}

#[test]
fn moon_is_a_sphere_in_place() {
    // Real size and distance: from the origin it is about 0.52° wide (the real angular size)
    let v = view(0.0, 0.3);
    let real = NightSky { moon_pos: (v.fwd * MOON_DISTANCE).into(), ..moon(1.0, v.fwd) };
    let img = shot(dark_env(Some(NightSky { moon_in_air: false, ..real })), &v, "moon_real");
    let px = lit(&img, 0, H);
    let focal = (H as f32 / 2.0) / (FOV / 2.0).tan();
    let r = MOON_RADIUS / MOON_DISTANCE * focal;
    let area = std::f32::consts::PI * r * r;
    assert!((px as f32) > area * 0.5 && (px as f32) < area * 3.0 + 9.0, "real moon covers {px} px, expected about {area:.1}");
    // Flown up to 4 radii (the camera stays at the origin and the moon is placed relative to it, as with a floating origin): a large sphere
    let close = shot(dark_env(Some(NightSky { moon_in_air: false, moon_pos: (v.fwd * MOON_RADIUS * 4.0).into(), moon_sun_dir: (-v.fwd).into(), ..real })), &v, "moon_close");
    let close_px = lit(&close, 0, H);
    let rc = focal * (MOON_RADIUS / (MOON_RADIUS * 4.0)).asin().tan();
    let ac = std::f32::consts::PI * rc * rc;
    assert!((close_px as f32 - ac).abs() < ac * 0.1, "at 4 radii the moon covers {close_px} px, expected {ac:.0} (radius {rc:.1} px)");
    // Seen at 4 radii from the side the sun lights, half lit when the sun is square to the view
    let side = shot(dark_env(Some(NightSky { moon_in_air: false, moon_pos: (v.fwd * MOON_RADIUS * 4.0).into(), moon_sun_dir: [0.0, -1.0, 0.0], ..real })), &v, "moon_close_side");
    let (l, r) = (red(&side, W / 2 - 30, H / 2), red(&side, W / 2 + 30, H / 2));
    assert!(r > 120 && l < DARK, "close moon lit from the side: left {l}, right {r}");
    // Parallax: a camera moved sideways sees a near sphere shift the other way on screen
    let small = |eye: Vec3, name: &str| {
        let proj = Mat4::perspective_infinite_reverse_rh(FOV, W as f32 / H as f32, 0.1);
        let vv = View { view_proj: proj * Mat4::look_to_rh(eye, Vec3::X, Vec3::Z), eye, fwd: Vec3::X, focus: eye + Vec3::X * 10.0, fov_y: FOV };
        shot(dark_env(Some(NightSky { moon_in_air: false, moon_pos: [1000.0, 0.0, 0.0], moon_radius: 50.0, moon_sun_dir: [-1.0, 0.0, 0.0], ..real })), &vv, name)
    };
    let cx = |img: &image::RgbaImage| { let (mut s, mut n) = (0.0f64, 0.0f64); for (x, _, p) in img.enumerate_pixels() { if p[0] > 60 { s += x as f64; n += 1.0; } } s / n.max(1.0) };
    let (c0, c1) = (cx(&small(Vec3::ZERO, "moon_par0")), cx(&small(Vec3::new(0.0, -100.0, 0.0), "moon_par1")));
    assert!(c1 < c0 - 10.0, "moving the camera toward −y (right on screen) should move the sphere left: {c0:.1} -> {c1:.1}");
}

/// A grey wall facing the sun's bearing (−x face at x = 20) and a floor, lit by the sun and a little hemisphere light
fn sun_shot(sun_z: f32, sun: [f32; 3], visible: f32, name: &str) -> image::RgbaImage {
    let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    let v = |p: [f32; 3], n: [f32; 3]| Vertex { pos: p, nrm: n, uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] };
    let wall = Part::new("wall", vec![v([20.0, -30.0, -5.0], [-1.0, 0.0, 0.0]), v([20.0, 30.0, -5.0], [-1.0, 0.0, 0.0]), v([20.0, 30.0, 10.0], [-1.0, 0.0, 0.0]), v([20.0, -30.0, 10.0], [-1.0, 0.0, 0.0])],
                         vec![0, 2, 1, 0, 3, 2], Material { base: [0.6, 0.6, 0.6, 1.0], ..Default::default() }, vec![Mat4::IDENTITY]);
    let floor = Part::new("floor", vec![v([-50.0, -50.0, -2.0], [0.0, 0.0, 1.0]), v([50.0, -50.0, -2.0], [0.0, 0.0, 1.0]), v([50.0, 50.0, -2.0], [0.0, 0.0, 1.0]), v([-50.0, 50.0, -2.0], [0.0, 0.0, 1.0])],
                          vec![0, 1, 2, 0, 2, 3], Material { base: [0.5, 0.5, 0.5, 1.0], ..Default::default() }, vec![Mat4::IDENTITY]);
    let env = Env { sun_dir: Vec3::new(-1.0, 0.0, sun_z).normalize().into(), sun, hemi_sky: [0.1; 3], hemi_ground: [0.05; 3], shadow: true,
                    zenith: [0.02; 3], horizon: [0.03; 3], sun_disc: [5.0; 3], sun_visible: visible, ..Env::default() };
    r.set_scene(&Scene { env: Some(env), parts: vec![wall, floor], ..Default::default() });
    let out = std::env::temp_dir().join(format!("trilit_night_{name}.png"));
    // Looking at the wall (+x); the sun is behind the camera
    r.frame(Some(&view(0.0, 0.05)), None, Some(&out)).expect("frame");
    image::open(&out).expect("read shot").to_rgba8()
}

#[test]
fn sun_below_horizon_gives_no_sun() {
    let set = sun_shot(-0.1, [3.0; 3], 1.0, "sun_set");
    let off = sun_shot(-0.1, [0.0; 3], 0.0, "sun_off");
    assert_eq!(set, off, "a sun below the horizon still lit the scene or drew its disc");
    let low = sun_shot(0.1, [3.0; 3], 1.0, "sun_low");
    let wall = |i: &image::RgbaImage| i.get_pixel(W / 2, H / 2)[0];
    assert!(wall(&low) > wall(&off) + 20, "a sun above the horizon should light the wall: {} vs {}", wall(&low), wall(&off));
    assert!(wall(&off) > 0, "hemisphere light should remain");
}
