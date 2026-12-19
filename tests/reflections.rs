//! Ground reflections (`Renderer::set_reflections`): a mirror wall on flat ground with a red marking in front of it.
//! The marking's reflection must sit where a planar mirror puts it (marking mirrored in the wall, projected) from
//! low and high eye heights, and must be absent with sky-only reflections. Golden pair: the wall from 5 m and 60 m.
//!   cargo test --release --test reflections
//!   TRILIT_GOLDEN_UPDATE=1 cargo test --release --test reflections   # rewrite the references
use glam::{Mat4, Vec2, Vec3, Vec4};
use std::path::PathBuf;
use trilit::ext::ShaderExt;
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Material, Part, ReflGround, Reflections, Scene, Vertex};

const W: u32 = 640;
const H: u32 = 360;
const FOV: f32 = 1.0;
/// Red 3 m marking centred at (MX, 0) on the ground; mirror wall x = 0, y −15..15, z 0..100, facing −x
const MX: f32 = -12.0;

const WGSL: &str = r#"
fn ext_vs(v: VIn, o: ptr<function, VOut>) {}
fn ext_shade(i: VOut, ff: bool, out: ptr<function, vec4<f32>>) -> bool { return false; }
fn ext_ground(p: vec2<f32>, d: vec3<f32>) -> vec3<f32> {
  let g = abs(fract(p / 5.0 + 0.5) - 0.5) * 5.0;
  var c = mix(d, d * 1.6, f32(min(g.x, g.y) < 0.08));
  if (all(abs(p - vec2<f32>(-12.0, 0.0)) < vec2<f32>(1.5))) { c = vec3<f32>(0.8, 0.02, 0.02); }
  return c;
}
fn ext_surface(i: VOut, d: ptr<function, vec3<f32>>, a: ptr<function, f32>) -> bool { return true; }
fn ext_bare(p: vec2<f32>, fw: f32) -> f32 { return 0.0; }
"#;

static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn quad(a: Vec3, u: Vec3, v: Vec3, n: Vec3) -> (Vec<Vertex>, Vec<u32>) {
    let vs = [a, a + u, a + u + v, a + v].iter().map(|p| Vertex { pos: (*p).into(), nrm: n.into(), uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] }).collect();
    (vs, vec![0, 1, 2, 0, 2, 3])
}
fn wall() -> [Vec3; 4] { [Vec3::new(0.0, 15.0, 0.0), Vec3::new(0.0, -15.0, 0.0), Vec3::new(0.0, -15.0, 100.0), Vec3::new(0.0, 15.0, 100.0)] }

fn scene() -> Scene {
    let mut sc = Scene::default();
    let (gv, gi) = quad(Vec3::new(-400.0, -400.0, 0.0), Vec3::X * 800.0, Vec3::Y * 800.0, Vec3::Z);
    sc.parts.push(Part::new("ground", gv, gi, Material { base: [0.3, 0.3, 0.3, 1.0], ground: true, ..Default::default() }, vec![Mat4::IDENTITY]));
    let w = wall();
    let (fv, fi) = quad(w[0], w[1] - w[0], w[3] - w[0], -Vec3::X);
    sc.parts.push(Part::new("wall", fv, fi, Material { base: [0.92, 0.92, 0.92, 1.0], metal: 1.0, roughness: 0.04, ..Default::default() }, vec![Mat4::IDENTITY]));
    sc
}

fn view(z: f32) -> View {
    let (eye, at) = (Vec3::new(-30.0, 0.0, z), Vec3::new(0.0, 0.0, (z * 0.4).max(1.0)));
    let proj = Mat4::perspective_infinite_reverse_rh(FOV, W as f32 / H as f32, 0.1);
    View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y: FOV }
}
fn project(v: &View, p: Vec3) -> Vec2 { let q: Vec4 = v.view_proj * p.extend(1.0); Vec2::new((q.x / q.w * 0.5 + 0.5) * W as f32, (0.5 - q.y / q.w * 0.5) * H as f32) }
fn inside(p: Vec2, poly: &[Vec2]) -> bool {
    let n = poly.len();
    let s: f32 = (0..n).map(|i| poly[i].perp_dot(poly[(i + 1) % n])).sum::<f32>().signum();
    (0..n).all(|i| (poly[(i + 1) % n] - poly[i]).perp_dot(p - poly[i]) * s >= 0.0)
}
/// The wall outline on screen, clipped first to the part in front of the camera (clip-space w > 0.1)
fn wall_on_screen(v: &View) -> Vec<Vec2> {
    let q: Vec<Vec4> = wall().iter().map(|p| v.view_proj * p.extend(1.0)).collect();
    let mut c = vec![];
    for i in 0..4 {
        let (a, b) = (q[i], q[(i + 1) % 4]);
        if a.w > 0.1 { c.push(a); }
        if (a.w > 0.1) != (b.w > 0.1) { c.push(a + (b - a) * ((0.1 - a.w) / (b.w - a.w))); }
    }
    c.iter().map(|q| Vec2::new((q.x / q.w * 0.5 + 0.5) * W as f32, (0.5 - q.y / q.w * 0.5) * H as f32)).collect()
}

fn shot(name: &str, z: f32, refl: Reflections) -> (image::RgbaImage, View, PathBuf) {
    let ext = ShaderExt { name: "marks".into(), wgsl: WGSL.into(), bindings: vec![], blend_modes: vec![] };
    let mut r = Renderer::new_headless((W, H), &Options { ext: Some(ext), ..Options::default() }).expect("renderer");
    r.set_scene(&scene());
    r.set_reflections(refl);
    let v = view(z);
    let out = std::env::temp_dir().join(format!("trilit_refl_{name}.png"));
    for k in 0..4 { r.frame(Some(&v), None, (k == 3).then_some(out.as_path())).expect("frame"); }
    (image::open(&out).expect("read shot").to_rgba8(), v, out)
}

/// Centroid of red pixels on the wall, and the planar-mirror answer (the marking is fully inside the wall at these views)
fn red_on_wall(img: &image::RgbaImage, v: &View) -> (Option<Vec2>, Vec2) {
    let poly = wall_on_screen(v);
    let (mut s, mut n) = (Vec2::ZERO, 0u32);
    for (x, y, p) in img.enumerate_pixels() {
        let q = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
        if p[0] > 20 && p[0] as f32 > 2.2 * p[1] as f32 && p[0] as f32 > 2.2 * p[2] as f32 && inside(q, &poly) { s += q; n += 1; }
    }
    // planar mirror of the square: its projection is a quad; its area centroid is the pixel centroid
    let c: Vec<Vec2> = [(-1.5, -1.5), (1.5, -1.5), (1.5, 1.5), (-1.5, 1.5)].iter().map(|(dx, dy)| project(v, Vec3::new(-(MX + dx), *dy, 0.0))).collect();
    let a: f32 = (0..4).map(|i| c[i].perp_dot(c[(i + 1) % 4])).sum::<f32>() * 0.5;
    let mut m = Vec2::ZERO;
    for i in 0..4 { let (p, q) = (c[i], c[(i + 1) % 4]); m += (p + q) * p.perp_dot(q); }
    ((n >= 10).then(|| s / n as f32), m / (6.0 * a))
}

#[test]
fn ground_reflection_matches_planar_mirror() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let ground = Reflections { ground: Some(ReflGround { z: 0.0, albedo: [0.3, 0.3, 0.3] }), single_origin: None };
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden");
    for z in [5.0f32, 60.0] {
        let (img, v, out) = shot(&format!("ground_{z}"), z, ground);
        let (found, want) = red_on_wall(&img, &v);
        let found = found.unwrap_or_else(|| panic!("{z} m: no reflected marking on the wall"));
        let err = found.distance(want);
        eprintln!("eye {z} m: reflected marking at {found:.1?}, planar mirror {want:.1?}, error {err:.2} px");
        assert!(err < 1.5, "eye {z} m: reflection is {err:.2} px from the planar mirror");
        let (sky, _, _) = shot(&format!("sky_{z}"), z, Reflections::default());
        assert!(red_on_wall(&sky, &v).0.is_none(), "eye {z} m: sky-only reflection shows the marking");
        // golden pair (Metal only, as tests/golden.rs)
        let reference = dir.join(format!("reflections_{z}m.png"));
        if std::env::var_os("TRILIT_GOLDEN_UPDATE").is_some() { std::fs::copy(&out, &reference).expect("write reference"); continue; }
        if !Renderer::new_headless((8, 8), &Options::default()).expect("renderer").info.contains("Metal") { continue; }
        let want = image::open(&reference).expect("reference image").to_rgba8();
        let (mut sum, mut big) = (0u64, 0usize);
        for (a, b) in want.pixels().zip(img.pixels()) {
            let d = (0..3).map(|c| (a[c] as i32 - b[c] as i32).unsigned_abs()).max().unwrap();
            sum += d as u64; if d > 24 { big += 1; }
        }
        let (mean_d, big_pct) = (sum as f64 / (W * H) as f64, big as f64 / (W * H) as f64 * 100.0);
        assert!(mean_d < 1.5 && big_pct < 0.5, "{z} m: differs from {} (mean {mean_d:.3}, {big_pct:.3} % big)", reference.display());
    }
}
