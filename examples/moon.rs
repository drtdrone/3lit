//! The moon as a real-size sphere with a surface map, seen from the ground and flown up to.
//!
//!   cargo run --release --example moon -- <colour.png> [<height.png> <metres per unit> <offset m>] [--out <dir>]
//!
//! The colour map is an equirectangular RGB(A) image (0° longitude in the middle). The height map is a 16-bit grey image on the
//! same projection; height \[m\] = value · metres per unit + offset. For example, the NASA SVS CGI Moon Kit's `ldem_*_uint`
//! maps store half-metres above 1 727 400 m, so they take `0.5 -10000`. Writes four shots: ground view of the full moon through a
//! narrow lens, a waxing crescent, and views at 3 and 1.3 radii from the centre with the terminator in sight.
use glam::{Mat4, Vec3};
use trilit::moonmap::MoonMap;
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, NightSky, Part, Scene, Vertex, MOON_DISTANCE, MOON_RADIUS};

const W: u32 = 1280;
const H: u32 = 720;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = args.iter().position(|a| a == "--out").and_then(|k| args.get(k + 1)).map(std::path::PathBuf::from).unwrap_or_else(std::env::temp_dir);
    let pos: Vec<&String> = args.iter().take_while(|a| *a != "--out").collect();
    let Some(cpath) = pos.first() else { eprintln!("usage: moon <colour.png> [<height.png> <metres per unit> <offset m>] [--out <dir>]"); std::process::exit(2) };
    let col = image::open(cpath).expect("colour map").to_rgba8();
    let height = pos.get(1).map(|p| {
        let k: f32 = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(1.0);
        let o: f32 = pos.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.0);
        let h = image::open(p).expect("height map").to_luma16();
        (h.width(), h.height(), h.pixels().map(|v| v[0] as f32 * k + o).collect::<Vec<f32>>())
    });
    let map = MoonMap { w: col.width(), h: col.height(), color: col.into_raw(), height };
    let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    let t = std::time::Instant::now();
    r.set_moon_map(Some(&map));
    println!("moon map {}x{} uploaded in {:.0} ms", map.w, map.h, t.elapsed().as_secs_f64() * 1e3);

    // A dark floor far below: the sky pass needs a part to draw
    let floor = || {
        let vs = [[-1e4f32, -1e4, -500.0], [1e4, -1e4, -500.0], [1e4, 1e4, -500.0], [-1e4, 1e4, -500.0]].iter().map(|p| Vertex { pos: *p, nrm: [0.0, 0.0, 1.0], uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] }).collect();
        Part::new("floor", vs, vec![0, 1, 2, 0, 2, 3], Material { base: [0.0, 0.0, 0.0, 1.0], unlit: true, ..Default::default() }, vec![Mat4::IDENTITY])
    };
    let up = Vec3::new(0.3, 0.2, 1.0).normalize();
    let shots: [(&str, f32, Vec3, f32, Vec3, bool); 4] = [
        // name, fov, camera, moon distance from the camera along `up`, sun direction, through the air
        ("ground_full", 0.012, Vec3::ZERO, MOON_DISTANCE, -up, true),
        ("ground_crescent", 0.012, Vec3::ZERO, MOON_DISTANCE, (up * 0.8 + Vec3::new(0.2, -1.0, 0.0)).normalize(), true),
        ("orbit_3r", 0.9, Vec3::ZERO, MOON_RADIUS * 3.0, Vec3::new(0.0, -1.0, 0.0), false),
        ("orbit_1_3r", 1.0, Vec3::ZERO, MOON_RADIUS * 1.3, Vec3::new(0.0, -1.0, 0.0), false),
    ];
    for (name, fov, eye, dist, sun, air) in shots {
        let night = NightSky { stars: 1.0, milky_way: 0.0, moon_pos: (eye + up * dist).into(), moon_radius: MOON_RADIUS, moon_k: 1.0, moon_color: [0.55, 0.54, 0.52],
                               moon_sun_dir: sun.into(), moon_in_air: air, ..NightSky::default() };
        let env = Env { sun_dir: [0.0, 0.0, -1.0], sun: [0.0; 3], hemi_sky: [0.0; 3], hemi_ground: [0.0; 3], shadow: false,
                        zenith: [0.0; 3], horizon: [0.0; 3], sun_disc: [0.0; 3], sun_visible: 0.0, night: Some(night), ..Env::default() };
        r.set_scene(&Scene { env: Some(env), parts: vec![floor()], ..Default::default() });
        // Close views look at the limb so the surface curves away
        let fwd = if dist > MOON_RADIUS * 10.0 { up } else { (up * dist - (up.cross(Vec3::Y).normalize()) * MOON_RADIUS * 0.6).normalize() };
        let proj = Mat4::perspective_infinite_reverse_rh(fov, W as f32 / H as f32, 0.1);
        let v = View { view_proj: proj * Mat4::look_to_rh(eye, fwd, Vec3::Z), eye, fwd, focus: eye + fwd * 10.0, fov_y: fov };
        let path = out.join(format!("moon_{name}.png"));
        r.frame(Some(&v), None, Some(&path)).expect("frame");
        println!("{}", path.display());
    }
}
