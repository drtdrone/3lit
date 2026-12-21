//! Moon surface map (`Renderer::set_moon_map`):
//! - the map's 0° longitude faces the scene origin and east shows on the right as seen from the earth (north up)
//! - flat heights change nothing; ground sloping away from the sun gets darker
//! - `set_moon_map(None)` gives the plain moon back
//!   cargo test --release --test moon_map
use glam::{Mat4, Vec3};
use trilit::moonmap::MoonMap;
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, NightSky, Part, Scene, Vertex, MOON_DISTANCE};

const W: u32 = 320;
const H: u32 = 240;
const FOV: f32 = 1.0;

fn floor() -> Part {
    let vs = [[-1e4f32, -1e4, -500.0], [1e4, -1e4, -500.0], [1e4, 1e4, -500.0], [-1e4, 1e4, -500.0]].iter().map(|p| Vertex { pos: *p, nrm: [0.0, 0.0, 1.0], uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] }).collect();
    Part::new("floor", vs, vec![0, 1, 2, 0, 2, 3], Material { base: [0.0, 0.0, 0.0, 1.0], unlit: true, ..Default::default() }, vec![Mat4::IDENTITY])
}

/// Looking +x and up 0.3 rad at a moon a tenth of the real distance away (about 22 px across); sun from behind the camera
/// unless `sun` is given
fn shot(r: &mut Renderer, sun: Option<Vec3>, name: &str) -> image::RgbaImage {
    let fwd = Vec3::new(0.3f32.cos(), 0.0, 0.3f32.sin());
    let night = NightSky { stars: 0.0, milky_way: 0.0, moon_pos: (fwd * MOON_DISTANCE * 0.1).into(), moon_k: 1.0, moon_color: [0.4; 3],
                           moon_sun_dir: sun.unwrap_or(-fwd).into(), moon_in_air: false, ..NightSky::default() };
    let env = Env { sun_dir: [0.0, 0.0, -1.0], sun: [0.0; 3], hemi_sky: [0.0; 3], hemi_ground: [0.0; 3], shadow: false, zenith: [0.0; 3], horizon: [0.0; 3],
                    sun_disc: [0.0; 3], sun_visible: 0.0, night: Some(night), ..Env::default() };
    r.set_scene(&Scene { env: Some(env), parts: vec![floor()], ..Default::default() });
    let proj = Mat4::perspective_infinite_reverse_rh(FOV, W as f32 / H as f32, 0.1);
    let v = View { view_proj: proj * Mat4::look_to_rh(Vec3::ZERO, fwd, Vec3::Z), eye: Vec3::ZERO, fwd, focus: fwd * 10.0, fov_y: FOV };
    let out = std::env::temp_dir().join(format!("trilit_moonmap_{name}.png"));
    r.frame(Some(&v), None, Some(&out)).expect("frame");
    image::open(&out).expect("read").to_rgba8()
}

/// A map with value `f(u, v)` (grey) over 64 x 32
fn map(f: impl Fn(f32, f32) -> u8, height: Option<Vec<f32>>) -> MoonMap {
    let (w, h) = (64u32, 32u32);
    let mut c = Vec::new();
    for j in 0..h { for i in 0..w { let g = f((i as f32 + 0.5) / w as f32, (j as f32 + 0.5) / h as f32); c.extend([g, g, g, 255]); } }
    MoonMap { w, h, color: c, height: height.map(|v| (w, h, v)) }
}
fn red(i: &image::RgbaImage, x: u32, y: u32) -> u8 { i.get_pixel(x, y)[0] }

#[test]
fn map_orientation() {
    let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    let (cx, cy) = (W / 2, H / 2);
    // East half (longitude > 0) bright, west dark: east shows on the right
    r.set_moon_map(Some(&map(|u, _| if u > 0.5 { 230 } else { 40 }, None)));
    let ew = shot(&mut r, None, "east");
    let (l, rr) = (red(&ew, cx - 6, cy), red(&ew, cx + 6, cy));
    assert!(rr > l + 40, "east (longitude > 0) should be on the right: left {l}, right {rr}");
    // North half bright: shows at the top
    r.set_moon_map(Some(&map(|_, v| if v < 0.5 { 230 } else { 40 }, None)));
    let ns = shot(&mut r, None, "north");
    let (t, b) = (red(&ns, cx, cy - 6), red(&ns, cx, cy + 6));
    assert!(t > b + 40, "north should be at the top: top {t}, bottom {b}");
    // None gives the plain moon back
    let plain_ref = { let mut r2 = Renderer::new_headless((W, H), &Options::default()).expect("renderer"); shot(&mut r2, None, "plain_ref") };
    r.set_moon_map(None);
    assert_eq!(shot(&mut r, None, "plain"), plain_ref, "set_moon_map(None) did not restore the plain moon");
}

#[test]
fn heights_give_relief() {
    let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    let grey = |_: f32, _: f32| 150u8;
    // Sun from the right (−y) at quarter phase
    let sun = Some(Vec3::new(0.0, -1.0, 0.0));
    r.set_moon_map(Some(&map(grey, None)));
    let flat = shot(&mut r, sun, "flat");
    r.set_moon_map(Some(&map(grey, Some(vec![0.0; 64 * 32]))));
    assert_eq!(shot(&mut r, sun, "flat_h"), flat, "flat heights changed the picture");
    // Heights rising toward the east (right, toward the sun): the ground faces west, away from the sun, so it gets darker
    let ramp: Vec<f32> = (0..32).flat_map(|_| (0..64).map(|i| i as f32 * 20_000.0)).collect();
    r.set_moon_map(Some(&map(grey, Some(ramp))));
    let tilted = shot(&mut r, sun, "ramp");
    let (cx, cy) = (W / 2, H / 2);
    let (a, b) = (red(&flat, cx + 4, cy), red(&tilted, cx + 4, cy));
    assert!(b + 10 < a, "a slope facing away from the sun should be darker: flat {a}, sloped {b}");
}
