//! Ground reflections (`Renderer::set_reflections`): a mirror wall on flat ground with a red marking in front of it.
//! The marking's reflection must sit where a planar mirror puts it (marking mirrored in the wall, projected) from
//! low and high eye heights, and must be absent with sky-only reflections. Golden pair: the wall from 5 m and 60 m.
//! Probes (`Renderer::set_probes`): a building across the street, its blue front on the probe box face, must reflect where a
//! planar mirror puts it once the probe is captured, and not before (golden pair as above).
//! Panes (`Material::panes`): zero tilt and bow change nothing; tilted panes change only the wall, stay still with a still
//! camera, keep the reflection within the bound their tilt allows, and fade out where panes are smaller than a pixel.
//!   cargo test --release --test reflections
//!   TRILIT_GOLDEN_UPDATE=1 cargo test --release --test reflections   # rewrite the references
use glam::{Mat4, Vec2, Vec3, Vec4};
use std::path::PathBuf;
use trilit::ext::ShaderExt;
use trilit::lightpoints::LightPoint;
use trilit::render::{Options, Renderer, View, MAX_LIGHTS};
use trilit::scene::{Env, Light, Material, Panes, Part, Probe, ReflGround, Reflections, Scene, Vertex};

const W: u32 = 640;
const H: u32 = 360;
const FOV: f32 = 1.0;
/// Red 3 m marking centred at (MX, 0) on the ground; mirror wall x = 0, y −15..15, z 0..100, facing −x
const MX: f32 = -12.0;
/// Building across the street: x −55..−45, y −6..6, z 0..20, blue front at x = −45 facing the wall
const BLOCK: ([f32; 3], [f32; 3]) = ([-55.0, -6.0, 0.0], [-45.0, 6.0, 20.0]);
/// Probe whose box is the street between the building front and the wall
const PROBE: Probe = Probe { pos: [-22.0, 4.0, 8.0], min: [-45.0, -40.0, 0.0], max: [0.0, 40.0, 100.0], margin: 2.0 };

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
// The test ground is cheap, so reflections show the same paint
fn ext_ground_refl(p: vec2<f32>, d: vec3<f32>) -> vec3<f32> { return ext_ground(p, d); }
"#;

static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn quad(a: Vec3, u: Vec3, v: Vec3, n: Vec3) -> (Vec<Vertex>, Vec<u32>) {
    let vs = [a, a + u, a + u + v, a + v].iter().map(|p| Vertex { pos: (*p).into(), nrm: n.into(), uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] }).collect();
    (vs, vec![0, 1, 2, 0, 2, 3])
}
fn wall() -> [Vec3; 4] { [Vec3::new(0.0, 15.0, 0.0), Vec3::new(0.0, -15.0, 0.0), Vec3::new(0.0, -15.0, 100.0), Vec3::new(0.0, 15.0, 100.0)] }

fn scene(block: bool) -> Scene { scene_with(block, Panes::default()) }
fn scene_with(block: bool, panes: Panes) -> Scene {
    let mut sc = Scene::default();
    if block {
        let (lo, hi) = (Vec3::from(BLOCK.0), Vec3::from(BLOCK.1));
        let h = Vec3::Z * (hi.z - lo.z);
        let grey = Material { base: [0.45, 0.45, 0.45, 1.0], ..Default::default() };
        let sides = [(Vec3::new(lo.x, hi.y, 0.0), Vec3::new(0.0, lo.y - hi.y, 0.0), grey.clone()), (Vec3::new(lo.x, lo.y, 0.0), Vec3::new(hi.x - lo.x, 0.0, 0.0), grey.clone()),
            (Vec3::new(hi.x, lo.y, 0.0), Vec3::new(0.0, hi.y - lo.y, 0.0), Material { base: [0.02, 0.02, 0.8, 1.0], ..Default::default() }), (Vec3::new(hi.x, hi.y, 0.0), Vec3::new(lo.x - hi.x, 0.0, 0.0), grey.clone())];
        for (k, (a, u, m)) in sides.into_iter().enumerate() { let (v, i) = quad(a, u, h, u.cross(h).normalize()); sc.parts.push(Part::new(&format!("block{k}"), v, i, m, vec![Mat4::IDENTITY])); }
        let (v, i) = quad(Vec3::new(lo.x, lo.y, hi.z), Vec3::X * (hi.x - lo.x), Vec3::Y * (hi.y - lo.y), Vec3::Z);
        sc.parts.push(Part::new("block-roof", v, i, grey, vec![Mat4::IDENTITY]));
    }
    let (gv, gi) = quad(Vec3::new(-400.0, -400.0, 0.0), Vec3::X * 800.0, Vec3::Y * 800.0, Vec3::Z);
    sc.parts.push(Part::new("ground", gv, gi, Material { base: [0.3, 0.3, 0.3, 1.0], ground: true, ..Default::default() }, vec![Mat4::IDENTITY]));
    let w = wall();
    let (fv, fi) = quad(w[0], w[1] - w[0], w[3] - w[0], -Vec3::X);
    sc.parts.push(Part::new("wall", fv, fi, Material { base: [0.92, 0.92, 0.92, 1.0], metal: 1.0, roughness: 0.04, panes, ..Default::default() }, vec![Mat4::IDENTITY]));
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

fn renderer() -> Renderer {
    let ext = ShaderExt { name: "marks".into(), wgsl: WGSL.into(), bindings: vec![], blend_modes: vec![] };
    Renderer::new_headless((W, H), &Options { ext: Some(ext), ..Options::default() }).expect("renderer")
}
fn shot(name: &str, z: f32, refl: Reflections) -> (image::RgbaImage, View, PathBuf) {
    let mut r = renderer();
    r.set_scene(&scene(false));
    r.set_reflections(refl);
    let v = view(z);
    let out = std::env::temp_dir().join(format!("trilit_refl_{name}.png"));
    for k in 0..4 { r.frame(Some(&v), None, (k == 3).then_some(out.as_path())).expect("frame"); }
    (image::open(&out).expect("read shot").to_rgba8(), v, out)
}
fn grab(r: &mut Renderer, v: &View, name: &str) -> (image::RgbaImage, PathBuf) {
    let out = std::env::temp_dir().join(format!("trilit_refl_{name}.png"));
    r.frame(Some(v), None, Some(&out)).expect("frame");
    (image::open(&out).expect("read shot").to_rgba8(), out)
}
/// Compares with a golden image (Metal only, as tests/golden.rs): mean difference < 1.5 and under 0.5 % of pixels off by more than 24
fn golden(img: &image::RgbaImage, out: &std::path::Path, name: &str) {
    let reference = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden").join(name);
    if std::env::var_os("TRILIT_GOLDEN_UPDATE").is_some() { std::fs::copy(out, &reference).expect("write reference"); return; }
    if !Renderer::new_headless((8, 8), &Options::default()).expect("renderer").info.contains("Metal") { return; }
    let want = image::open(&reference).expect("reference image").to_rgba8();
    let (mut sum, mut big) = (0u64, 0usize);
    for (a, b) in want.pixels().zip(img.pixels()) {
        let d = (0..3).map(|c| (a[c] as i32 - b[c] as i32).unsigned_abs()).max().unwrap();
        sum += d as u64; if d > 24 { big += 1; }
    }
    let (mean_d, big_pct) = (sum as f64 / (W * H) as f64, big as f64 / (W * H) as f64 * 100.0);
    assert!(mean_d < 1.5 && big_pct < 0.5, "differs from {} (mean {mean_d:.3}, {big_pct:.3} % big)", reference.display());
}
/// Centroid of strongly blue pixels on the wall, and the planar-mirror answer for the building front (clipped to the screen top)
fn blue_on_wall(img: &image::RgbaImage, v: &View) -> (Option<Vec2>, Vec2) {
    let poly = wall_on_screen(v);
    let (mut s, mut n) = (Vec2::ZERO, 0u32);
    for (x, y, p) in img.enumerate_pixels() {
        let q = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
        if p[2] > 20 && p[2] as f32 > 3.0 * p[0] as f32 && p[2] as f32 > 3.0 * p[1] as f32 && inside(q, &poly) { s += q; n += 1; }
    }
    let (lo, hi) = (Vec3::from(BLOCK.0), Vec3::from(BLOCK.1));
    let c: Vec<Vec2> = [(lo.y, lo.z), (hi.y, lo.z), (hi.y, hi.z), (lo.y, hi.z)].iter().map(|(y, z)| project(v, Vec3::new(-hi.x, *y, *z))).map(|p| p.max(Vec2::ZERO)).collect();
    let a: f32 = (0..4).map(|i| c[i].perp_dot(c[(i + 1) % 4])).sum::<f32>() * 0.5;
    let mut m = Vec2::ZERO;
    for i in 0..4 { let (p, q) = (c[i], c[(i + 1) % 4]); m += (p + q) * p.perp_dot(q); }
    ((n >= 10).then(|| s / n as f32), m / (6.0 * a))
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
    for z in [5.0f32, 60.0] {
        let (img, v, out) = shot(&format!("ground_{z}"), z, ground);
        let (found, want) = red_on_wall(&img, &v);
        let found = found.unwrap_or_else(|| panic!("{z} m: no reflected marking on the wall"));
        let err = found.distance(want);
        eprintln!("eye {z} m: reflected marking at {found:.1?}, planar mirror {want:.1?}, error {err:.2} px");
        assert!(err < 1.5, "eye {z} m: reflection is {err:.2} px from the planar mirror");
        let (sky, _, _) = shot(&format!("sky_{z}"), z, Reflections::default());
        assert!(red_on_wall(&sky, &v).0.is_none(), "eye {z} m: sky-only reflection shows the marking");
        golden(&img, &out, &format!("reflections_{z}m.png"));
    }
}

#[test]
fn probe_reflection_matches_planar_mirror() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let ground = Reflections { ground: Some(ReflGround { z: 0.0, albedo: [0.3, 0.3, 0.3] }), single_origin: None };
    for z in [5.0f32, 60.0] {
        let v = view(z);
        let mut r = renderer();
        r.set_scene(&scene(true));
        r.set_reflections(ground);
        r.set_probes(&[PROBE], 256);
        assert_eq!(r.probes_pending(), 6);
        // not used until its six faces are captured (one per frame)
        let (first, _) = grab(&mut r, &v, &format!("probe_first_{z}"));
        assert!(blue_on_wall(&first, &v).0.is_none(), "eye {z} m: probe used before its capture was done");
        for _ in 0..5 { r.frame(Some(&v), None, None).expect("frame"); }
        assert_eq!(r.probes_pending(), 0);
        let (img, out) = grab(&mut r, &v, &format!("probe_{z}"));
        let (found, want) = blue_on_wall(&img, &v);
        let found = found.unwrap_or_else(|| panic!("{z} m: no reflected building on the wall"));
        let err = found.distance(want);
        eprintln!("eye {z} m: reflected building front at {found:.1?}, planar mirror {want:.1?}, error {err:.2} px");
        assert!(err < 1.5, "eye {z} m: probe reflection is {err:.2} px from the planar mirror");
        // the red ground marking stays where the mirror puts it inside the probe as well
        let (red, want_red) = red_on_wall(&img, &v);
        let red_err = red.expect("reflected marking").distance(want_red);
        assert!(red_err < 1.5, "eye {z} m: marking is {red_err:.2} px from the planar mirror with the probe");
        golden(&img, &out, &format!("reflections_probe_{z}m.png"));
    }
}

#[test]
fn probe_budget_captures_several_faces_per_frame() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let ground = Reflections { ground: Some(ReflGround { z: 0.0, albedo: [0.3, 0.3, 0.3] }), single_origin: None };
    let v = view(5.0);
    // two probes so one frame's faces cross from the first probe's prefilter into the second probe's capture
    let pair = [PROBE, PROBE];
    let shot = |budget: usize, frames: usize, name: &str| {
        let mut r = renderer();
        r.set_scene(&scene(true));
        r.set_reflections(ground);
        r.set_probe_budget(budget);
        r.set_probes(&pair, 256);
        for k in 0..frames {
            r.frame(Some(&v), None, None).expect("frame");
            assert_eq!(r.probes_pending(), 12usize.saturating_sub(budget * (k + 1)), "budget {budget}, frame {k}");
        }
        grab(&mut r, &v, name).0
    };
    let one = shot(1, 12, "probe_budget_1");
    let many = shot(12, 1, "probe_budget_12");
    let d = one.pixels().zip(many.pixels()).map(|(p, q)| (0..3).map(|c| (p[c] as i32 - q[c] as i32).unsigned_abs()).max().unwrap()).max().unwrap();
    assert!(d <= 1, "capturing twelve faces in one frame gave a different picture (max channel difference {d})");
    assert!(blue_on_wall(&many, &v).0.is_some(), "probes captured in one frame are not used");
}

/// Probe scene with the given panes, drawn from `eye` looking at the wall centre at `at_z` once the probe is captured
fn pane_shot(name: &str, panes: Panes, eye: Vec3, at_z: f32) -> (image::RgbaImage, View, PathBuf) {
    let at = Vec3::new(0.0, 0.0, at_z);
    let proj = Mat4::perspective_infinite_reverse_rh(FOV, W as f32 / H as f32, 0.1);
    let v = View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y: FOV };
    let mut r = renderer();
    r.set_scene(&scene_with(true, panes));
    r.set_reflections(Reflections { ground: Some(ReflGround { z: 0.0, albedo: [0.3, 0.3, 0.3] }), single_origin: None });
    r.set_probes(&[PROBE], 256);
    for _ in 0..8 { r.frame(Some(&v), None, None).expect("frame"); }
    let (img, out) = grab(&mut r, &v, name);
    (img, v, out)
}
/// Mean |Δ| (0..255) inside and outside the wall outline
fn diff_on_off_wall(a: &image::RgbaImage, b: &image::RgbaImage, v: &View) -> (f64, f64) {
    let poly = wall_on_screen(v);
    let (mut s_in, mut n_in, mut s_out, mut n_out) = (0.0f64, 0u32, 0.0f64, 0u32);
    for ((x, y, p), q) in a.enumerate_pixels().zip(b.pixels()) {
        let d = (0..3).map(|c| (p[c] as f64 - q[c] as f64).abs()).sum::<f64>() / 3.0;
        if inside(Vec2::new(x as f32 + 0.5, y as f32 + 0.5), &poly) { s_in += d; n_in += 1; } else { s_out += d; n_out += 1; }
    }
    (s_in / n_in.max(1) as f64, s_out / n_out.max(1) as f64)
}

#[test]
fn panes_break_up_reflection_stably() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let panes = Panes { size: [1.5, 3.0], tilt: 0.006, bow: 0.004 };
    let near = Vec3::new(-30.0, 0.0, 5.0);
    let (flat, v, _) = pane_shot("panes_flat", Panes::default(), near, 2.0);
    // zero tilt and bow: same picture as flat glass
    let (zero, _, _) = pane_shot("panes_zero", Panes { size: [1.5, 3.0], tilt: 0.0, bow: 0.0 }, near, 2.0);
    let (d_in, d_out) = diff_on_off_wall(&flat, &zero, &v);
    assert!(d_in < 0.05 && d_out < 0.05, "panes with no tilt or bow changed the picture ({d_in:.3} on the wall, {d_out:.3} off it)");
    // tilted panes: the wall changes, nothing else does, and a still camera sees the same picture frame after frame
    let (img, _, out) = pane_shot("panes", panes, near, 2.0);
    let (d_in, d_out) = diff_on_off_wall(&flat, &img, &v);
    eprintln!("panes: mean change {d_in:.2} on the wall, {d_out:.3} off it");
    assert!(d_in > 0.5, "panes did not change the reflection ({d_in:.3})");
    assert!(d_out < 0.05, "panes changed pixels off the wall ({d_out:.3})");
    let (again, _, _) = pane_shot("panes_again", panes, near, 2.0);
    assert_eq!(img.as_raw(), again.as_raw(), "panes are not stable for a still camera");
    // the reflected building moves no further than twice the largest normal tilt allows (2 × (tilt + bow) rad on screen)
    let (found, want) = blue_on_wall(&img, &v);
    let err = found.expect("reflected building").distance(want);
    let bound = 2.0 * (panes.tilt + panes.bow) * H as f32 / (2.0 * (FOV * 0.5).tan());
    eprintln!("panes: building front {err:.2} px from the flat mirror (bound {bound:.2} px)");
    assert!(err < bound, "pane reflection moved {err:.2} px, more than the tilt allows ({bound:.2})");
    golden(&img, &out, "reflections_panes_5m.png");
    // far away the panes are smaller than a pixel: the variation fades out, so distant facades do not shimmer
    let far = Vec3::new(-600.0, 0.0, 30.0);
    let (flat_far, vf, _) = pane_shot("panes_far_flat", Panes::default(), far, 30.0);
    let (panes_far, _, _) = pane_shot("panes_far", panes, far, 30.0);
    let (d_far, _) = diff_on_off_wall(&flat_far, &panes_far, &vf);
    eprintln!("panes from 600 m: mean change {d_far:.3} on the wall");
    assert!(d_far < 0.3, "sub-pixel panes still change the wall from 600 m ({d_far:.3})");
}

/// Night: no sun, almost no sky light
fn night() -> Env {
    Env { sun: [0.0; 3], sun_visible: 0.0, hemi_sky: [0.004; 3], hemi_ground: [0.002; 3], zenith: [0.001; 3], horizon: [0.002; 3], sun_disc: [0.0; 3], shadow: false, ..Env::default() }
}
fn far_view() -> View {
    let (eye, at) = (Vec3::new(-1500.0, 900.0, 40.0), Vec3::new(0.0, 0.0, 10.0));
    let proj = Mat4::perspective_infinite_reverse_rh(FOV, W as f32 / H as f32, 0.1);
    View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y: FOV }
}
/// Strongest green on the wall
fn green_on_wall(img: &image::RgbaImage, v: &View) -> (u8, Vec2) {
    let poly = wall_on_screen(v);
    img.enumerate_pixels().map(|(x, y, p)| (p[1].saturating_sub(p[0].max(p[2])), Vec2::new(x as f32 + 0.5, y as f32 + 0.5))).filter(|(_, q)| inside(*q, &poly))
        .fold((0, Vec2::ZERO), |a, b| if b.0 > a.0 { b } else { a })
}

/// A capture shows the light around the probe, not around the camera of that moment: captured while the camera is 1.7 km away
/// (sun shadow maps and the lamp pick are all over there), the reflection must be the one captured from close by
#[test]
fn probe_capture_does_not_depend_on_the_camera() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let near = view(5.0);
    let shot = |at: &View, env: Env, lamp: bool, high: f32, name: &str| {
        let mut sc = scene(true);
        for (k, n) in [(0, Vec3::Z), (1, -Vec3::Z)] { // canopy over the lower part of the blue front, or moved toward the sun by `high` m
            let (a, u, w) = (Vec3::new(BLOCK.1[0], -6.0, 14.0) + Vec3::from(env.sun_dir) * high, Vec3::X * 6.0, Vec3::Y * 12.0);
            let (v, i) = if k == 0 { quad(a, u, w, n) } else { quad(a, w, u, n) };
            sc.parts.push(Part::new(&format!("canopy{k}"), v, i, Material { base: [0.4, 0.4, 0.4, 1.0], ..Default::default() }, vec![Mat4::IDENTITY]));
        }
        sc.env = Some(env);
        let mut r = renderer();
        r.set_scene(&sc);
        // more small bright lamps at the capture camera than one frame can hold, and one real lamp at the blue front
        let mut lights: Vec<Light> = (0..MAX_LIGHTS + 8).map(|k| Light { pos: (at.eye + Vec3::Z * (3.0 + k as f32 * 0.01)).into(), color: [1.0; 3], intensity: 50.0, range: 1.0, spot: None, shadow: false }).collect();
        if lamp { lights.push(Light { pos: [-38.0, 0.0, 8.0], color: [1.0; 3], intensity: 300.0, range: 40.0, spot: None, shadow: false }); }
        r.set_lights(&lights);
        r.set_probes(&[PROBE], 256);
        r.set_probe_budget(6);
        for _ in 0..2 { r.frame(Some(at), None, None).expect("frame"); }
        assert_eq!(r.probes_pending(), 0);
        r.set_lights(&[]);
        r.frame(Some(&near), None, None).expect("frame");
        grab(&mut r, &near, name).0
    };
    let bright = || Env { shadow: false, ..Env::default() };
    for (what, env, dark, lamp, high) in [("sun", Env::default(), bright(), false, 0.0), ("tower", Env::default(), bright(), false, 500.0), ("lamp", night(), night(), true, 0.0)] {
        let close = shot(&near, env.clone(), lamp, high, &format!("cap_{what}_near"));
        let away = shot(&far_view(), env, lamp, high, &format!("cap_{what}_far"));
        let without = shot(&near, dark, false, high, &format!("cap_{what}_without"));
        let (d, _) = diff_on_off_wall(&close, &away, &near);
        let (effect, _) = diff_on_off_wall(&close, &without, &near);
        eprintln!("{what}: capture from far off {d:.3} from the one close by; the {what} itself makes {effect:.3}");
        assert!(effect > 0.5, "the {what} does not show in the reflection ({effect:.3}): the test sees nothing");
        assert!(d < 0.05, "{what}: capture depends on where the camera was ({d:.3})");
    }
}

/// Street lamps (light points on a glow channel) show in the reflection where a mirror puts them, and the reflection follows the
/// lamps being switched on: by itself with `set_probe_auto`, otherwise only after `recapture_probes`
#[test]
fn lamps_switched_on_reach_the_reflection() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let v = view(5.0);
    let lamp = Vec3::new(-44.0, 0.0, 12.0);
    let build = |auto: bool| {
        let mut sc = scene(true);
        sc.env = Some(night());
        let mut r = renderer();
        r.set_scene(&sc);
        r.add_light_points(&[LightPoint { pos: lamp.into(), color: [0.0, 4.0, 0.0], size_m: 0.8, ..Default::default() }], 3);
        r.set_glow_gain(3, 0.0);
        r.set_probe_auto(auto);
        // the first probe is out of reach of the wall: the second one must get its turn too
        r.set_probes(&[Probe { pos: [200.0, 0.0, 5.0], min: [190.0, -10.0, 0.0], max: [210.0, 10.0, 20.0], margin: 1.0 }, PROBE], 256);
        for _ in 0..13 { r.frame(Some(&v), None, None).expect("frame"); }
        assert_eq!(r.probes_pending(), 0, "nothing changed, so nothing is captured again");
        r
    };
    for auto in [true, false] {
        let mut r = build(auto);
        assert!(green_on_wall(&grab(&mut r, &v, "lamp_off").0, &v).0 < 8, "a lamp that is off shows in the reflection");
        r.set_glow_gain(3, 1.0);
        for _ in 0..13 { r.frame(Some(&v), None, None).expect("frame"); }
        let g = green_on_wall(&grab(&mut r, &v, "lamp_on").0, &v);
        if !auto {
            assert!(g.0 < 8, "without set_probe_auto the capture changed by itself");
            // asked again every frame, as an app does while time runs fast
            for _ in 0..19 { r.recapture_probes(); r.frame(Some(&v), None, None).expect("frame"); }
        }
        let (g, at) = green_on_wall(&grab(&mut r, &v, "lamp_on").0, &v);
        let want = project(&v, Vec3::new(-lamp.x, lamp.y, lamp.z));
        eprintln!("auto {auto}: lamp in the wall {g}/255 at {at:.1?}, planar mirror {want:.1?}");
        assert!(g > 40, "auto {auto}: the lamp does not show in the reflection ({g})");
        assert!(at.distance(want) < 4.0, "auto {auto}: lamp at {at:.1?}, a mirror shows it at {want:.1?}");
    }
}

/// `set_probe_auto` captures again after a visible change of light and leaves small changes and still light alone
#[test]
fn probe_auto_follows_the_sun() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let v = view(5.0);
    let at = |deg: f32| { let (s, c) = (55.0 + deg).to_radians().sin_cos(); Env { sun_dir: [c, 0.0, s], ..Env::default() } };
    let mut sc = scene(true);
    sc.env = Some(at(0.0));
    let mut r = renderer();
    r.set_scene(&sc);
    r.set_probe_auto(true);
    r.set_probe_budget(3);
    r.set_probes(&[PROBE], 64);
    for _ in 0..3 { r.frame(Some(&v), None, None).expect("frame"); }
    for (deg, again) in [(0.0, false), (0.5, false), (1.0, false), (2.0, true), (2.5, false), (4.0, true)] {
        r.set_lighting(&at(deg));
        r.frame(Some(&v), None, None).expect("frame");
        assert_eq!(r.probes_pending() > 0, again, "sun moved to {deg} degrees");
        r.frame(Some(&v), None, None).expect("frame");
        assert_eq!(r.probes_pending(), 0);
    }
}
