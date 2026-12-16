//! Golden-image tests: small scenes built in code are rendered off screen and compared with
//! reference images in tests/golden/. References are made on Metal (Apple GPU); on other
//! backends the images are only checked for being drawn (GPU rasterisation differs slightly).
//!   cargo test --release --test golden
//!   TRILIT_GOLDEN_UPDATE=1 cargo test --release --test golden   # rewrite the references
use glam::{Mat4, Quat, Vec3};
use std::path::PathBuf;
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Light, Material, Part, Scene, Spot, Vertex};

const W: u32 = 640;
const H: u32 = 360;

fn cube() -> (Vec<Vertex>, Vec<u32>) {
    let (mut v, mut i) = (vec![], vec![]);
    for (n, a, b) in [(Vec3::X, Vec3::Y, Vec3::Z), (-Vec3::X, Vec3::Z, Vec3::Y), (Vec3::Y, Vec3::Z, Vec3::X), (-Vec3::Y, Vec3::X, Vec3::Z), (Vec3::Z, Vec3::X, Vec3::Y), (-Vec3::Z, Vec3::Y, Vec3::X)] {
        let k = v.len() as u32;
        for (s, t) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            v.push(Vertex { pos: ((n + a * s + b * t) * 0.5).into(), nrm: n.into(), uv: [(s + 1.0) * 0.5, (t + 1.0) * 0.5], col: [1.0; 4], ext: [0.0; 4] });
        }
        i.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
    }
    (v, i)
}

fn view(eye: Vec3, at: Vec3) -> View {
    let fov_y = 50f32.to_radians();
    let proj = Mat4::perspective_infinite_reverse_rh(fov_y, W as f32 / H as f32, 0.05);
    View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y }
}

/// Boxes with per-instance colour, sun shadows, default sky.
fn boxes() -> (Scene, View) {
    let mut sc = Scene::default();
    let (cv, ci) = cube();
    sc.parts.push(Part::new("ground", cv.clone(), ci.clone(), Material { base: [0.32, 0.36, 0.3, 1.0], ..Default::default() }, vec![Mat4::from_scale_rotation_translation(Vec3::new(120.0, 120.0, 0.2), Quat::IDENTITY, Vec3::new(0.0, 0.0, -0.1))]));
    let (mut m, mut c) = (vec![], vec![]);
    for y in 0..10 { for x in 0..10 {
        let h = 0.5 + ((x * 7 + y * 13) % 11) as f32 * 0.35;
        m.push(Mat4::from_scale_rotation_translation(Vec3::new(1.6, 1.6, h), Quat::from_rotation_z((x * y) as f32 * 0.1), Vec3::new(x as f32 * 3.0 - 14.0, y as f32 * 3.0 - 4.0, h * 0.5)));
        let k = (x + y) as f32 / 18.0;
        c.push([0.9 - 0.5 * k, 0.35 + 0.3 * k, 0.2 + 0.6 * k]);
    } }
    let mut p = Part::new("boxes", cv, ci, Material { base: [1.0; 4], ..Default::default() }, m);
    p.icol = Some(c);
    sc.parts.push(p);
    (sc, view(Vec3::new(-22.0, -20.0, 13.0), Vec3::new(0.0, 10.0, 0.0)))
}

/// Low warm sun, exponential fog, a blended (transparent) box and an unlit box.
fn fog_blend() -> (Scene, View) {
    let mut sc = Scene::default();
    let (cv, ci) = cube();
    sc.parts.push(Part::new("ground", cv.clone(), ci.clone(), Material { base: [0.45, 0.42, 0.36, 1.0], ..Default::default() }, vec![Mat4::from_scale_rotation_translation(Vec3::new(2000.0, 2000.0, 0.2), Quat::IDENTITY, Vec3::new(0.0, 0.0, -0.1))]));
    let towers: Vec<Mat4> = (0..40).map(|k| { let (x, y) = ((k % 8) as f32 * 30.0 - 105.0, (k / 8) as f32 * 60.0 + 40.0); Mat4::from_scale_rotation_translation(Vec3::new(10.0, 10.0, 20.0 + (k % 5) as f32 * 12.0), Quat::IDENTITY, Vec3::new(x, y, 15.0)) }).collect();
    sc.parts.push(Part::new("towers", cv.clone(), ci.clone(), Material { base: [0.8, 0.78, 0.74, 1.0], ..Default::default() }, towers));
    sc.parts.push(Part::new("glass", cv.clone(), ci.clone(), Material { base: [0.3, 0.6, 0.9, 0.4], blend: true, ..Default::default() }, vec![Mat4::from_scale_rotation_translation(Vec3::splat(4.0), Quat::IDENTITY, Vec3::new(-3.0, 14.0, 2.0))]));
    sc.parts.push(Part::new("lamp", cv, ci, Material { base: [1.0, 0.5, 0.1, 1.0], unlit: true, ..Default::default() }, vec![Mat4::from_scale_rotation_translation(Vec3::splat(2.0), Quat::IDENTITY, Vec3::new(4.0, 12.0, 1.0))]));
    let d = Vec3::new(-0.5, 0.8, 0.25).normalize();
    sc.env = Some(Env { sun_dir: d.into(), sun: [3.0, 2.2, 1.5], fog_mode: 2, fog: [0.75, 0.7, 0.65], fog_a: 0.006, ..Env::default() });
    (sc, view(Vec3::new(0.0, -6.0, 5.0), Vec3::new(0.0, 40.0, 4.0)))
}

/// Dusk yard lit by two point lights and a spot light (dynamic lights)
fn lights() -> (Scene, View, Vec<Light>) {
    let mut sc = Scene::default();
    let (cv, ci) = cube();
    sc.parts.push(Part::new("ground", cv.clone(), ci.clone(), Material { base: [0.55, 0.54, 0.5, 1.0], ..Default::default() }, vec![Mat4::from_scale_rotation_translation(Vec3::new(200.0, 200.0, 0.2), Quat::IDENTITY, Vec3::new(0.0, 0.0, -0.1))]));
    let cols: Vec<Mat4> = (0..9).map(|k| Mat4::from_scale_rotation_translation(Vec3::new(0.8, 0.8, 3.0), Quat::IDENTITY, Vec3::new((k % 3) as f32 * 4.0 - 4.0, (k / 3) as f32 * 4.0, 1.5))).collect();
    sc.parts.push(Part::new("columns", cv, ci, Material { base: [0.85, 0.82, 0.77, 1.0], ..Default::default() }, cols));
    let d = Vec3::new(-0.6, 0.7, 0.05).normalize();
    sc.env = Some(Env { sun_dir: d.into(), sun: [0.05, 0.04, 0.03], hemi_sky: [0.03, 0.04, 0.08], hemi_ground: [0.01; 3], shadow: false,
        zenith: [0.01, 0.015, 0.04], horizon: [0.08, 0.06, 0.08], sun_disc: [0.3; 3], ..Env::default() });
    let ls = vec![
        Light { pos: [-2.0, 2.0, 1.0], color: [1.0, 0.5, 0.2], intensity: 10.0, range: 10.0, spot: None, shadow: false },
        Light { pos: [2.0, 6.0, 1.0], color: [0.3, 0.6, 1.0], intensity: 10.0, range: 10.0, spot: None, shadow: false },
        Light { pos: [0.0, -6.0, 1.7], color: [1.0, 0.95, 0.85], intensity: 200.0, range: 30.0, spot: Some(Spot { dir: [0.0, 1.0, -0.2], inner: 0.12, outer: 0.3 }), shadow: true },
    ];
    (sc, view(Vec3::new(-6.0, -12.0, 7.0), Vec3::new(0.0, 3.0, 0.5)), ls)
}

/// One renderer at a time: test threads run in parallel, and opening two devices at once crashed the Windows software GPU (WARP)
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn check(name: &str, sv: (Scene, View), lights: &[Light]) { check_with(name, sv, lights, |_, _| {}); }

/// `each(renderer, k)` runs before frame k (0..8)
fn check_with(name: &str, (sc, v): (Scene, View), lights: &[Light], mut each: impl FnMut(&mut Renderer, u32)) {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden");
    let out = std::env::temp_dir().join(format!("trilit_golden_{name}.png"));
    let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    r.set_scene(&sc);
    r.set_lights(lights);
    for k in 0..8 { each(&mut r, k); r.frame(Some(&v), None, (k == 7).then_some(out.as_path())).expect("frame"); }
    let got = image::open(&out).expect("read shot").to_rgba8();
    let reference = dir.join(format!("{name}.png"));
    if std::env::var_os("TRILIT_GOLDEN_UPDATE").is_some() { std::fs::copy(&out, &reference).expect("write reference"); return; }
    // Always: the frame must be drawn (not one flat colour).
    let lum: Vec<f32> = got.pixels().map(|p| (p[0] as f32 + p[1] as f32 + p[2] as f32) / 3.0).collect();
    let mean = lum.iter().sum::<f32>() / lum.len() as f32;
    let var = lum.iter().map(|l| (l - mean) * (l - mean)).sum::<f32>() / lum.len() as f32;
    assert!(var > 50.0, "{name}: image looks empty (variance {var:.1})");
    if !r.info.contains("Metal") { eprintln!("{name}: drawn ({}); reference compare runs on Metal only", r.info); return; }
    let want = image::open(&reference).expect("reference image").to_rgba8();
    assert_eq!(want.dimensions(), got.dimensions());
    let (mut sum, mut big) = (0u64, 0usize);
    for (a, b) in want.pixels().zip(got.pixels()) {
        let d = (0..3).map(|c| (a[c] as i32 - b[c] as i32).unsigned_abs()).max().unwrap();
        sum += d as u64; if d > 24 { big += 1; }
    }
    let n = (W * H) as f64;
    let (mean_d, big_pct) = (sum as f64 / n, big as f64 / n * 100.0);
    eprintln!("{name}: mean diff {mean_d:.3}/255, {big_pct:.3} % pixels over 24");
    assert!(mean_d < 1.5 && big_pct < 0.5, "{name}: differs from {} (mean {mean_d:.3}, {big_pct:.3} % big); see {}", reference.display(), out.display());
}

#[test]
fn golden_boxes() { check("boxes", boxes(), &[]); }

#[test]
fn golden_fog_blend() { check("fog_blend", fog_blend(), &[]); }

/// GPU particles over the boxes scene: an alpha-blended stretched spray and an additive glow, spawned in a fixed pattern
fn golden_particles_each(r: &mut Renderer, k: u32, ids: &mut Option<(trilit::particles::ParticlesId, trilit::particles::ParticlesId)>) {
    use trilit::particles::{Forces, Look, Spawn};
    let (spray, glow) = *ids.get_or_insert_with(|| {
        (r.add_particles(4096, Look { size: [0.1, 0.16], color: [[0.85, 0.9, 0.95, 0.6], [0.85, 0.9, 0.95, 0.3]], stretch: 0.04, lit: 1.0, additive: false, soft: 0.0, refract: 0.0 },
            Forces { drag: 0.2, floor: Some((0.0, 0.0)), ..Forces::default() }),
         r.add_particles(1024, Look { size: [0.25, 0.05], color: [[3.0, 1.2, 0.3, 1.0], [1.0, 0.2, 0.05, 0.2]], stretch: 0.0, lit: 0.0, additive: true, soft: 0.0, refract: 0.0 },
            Forces { accel: [0.0, 0.0, 1.0], wind: [1.0, 0.0, 0.0], drag: 1.0, floor: None, drag_quad: 0.0, breakup: None }))
    });
    // A jet emitted over the 8 frames (so it draws an arc) and a glow fountain, in a fixed pattern
    let s: Vec<Spawn> = (0..256).map(|i| { let f = (i % 97) as f32 / 97.0; let g = (i % 31) as f32 / 31.0;
        Spawn { pos: [-20.0, -10.0, 0.5], vel: [4.0 + 0.4 * (f - 0.5), 3.0 + 0.4 * (g - 0.5), 7.0 + 0.4 * f], life: 3.0, size: 0.7 + 0.6 * g } }).collect();
    r.emit_particles(spray, &s);
    let g: Vec<Spawn> = (0..128).map(|i| { let f = (i % 53) as f32 / 53.0; let a = (i + 128 * k) as f32 * 2.399;
        Spawn { pos: [-13.0 + 0.3 * a.cos(), -10.0 + 0.3 * a.sin(), 0.3], vel: [0.4 * a.cos(), 0.4 * a.sin(), 1.0 + 2.0 * f], life: 0.5 + 1.5 * f, size: 0.6 + 0.8 * f } }).collect();
    r.emit_particles(glow, &g);
    r.advance_particles(1.0 / 10.0);
}

/// Clear water drops (refraction through the scene copy, sky reflection, sun glints) floating in front of the boxes
#[test]
fn golden_particles_refract() {
    use trilit::particles::{Forces, Look, Spawn};
    check_with("particles_refract", boxes(), &[], |r, k| {
        if k > 0 { return; }
        r.set_scene_copy(true);
        let id = r.add_particles(64, Look { size: [0.9, 0.9], color: [[0.92, 0.96, 1.0, 1.0]; 2], lit: 1.0, refract: 1.0, ..Look::default() },
            Forces { accel: [0.0; 3], ..Forces::default() });
        let s: Vec<Spawn> = (0..48).map(|i| Spawn { pos: [-14.0 + (i % 8) as f32 * 1.4, -9.0 + (i / 8) as f32 * 0.9, 0.8 + (i / 8) as f32 * 0.5], vel: [0.0; 3], life: 10.0, size: 0.6 + 0.08 * (i % 5) as f32 }).collect();
        r.emit_particles(id, &s);
    });
}

/// Instance alpha: three rows of six boxes fading 1 → 0 left to right — blended (alpha multiplies), alpha-cut (per-pixel dither),
/// opaque (ignored) — over a striped ground so the blended row shows what is behind it
fn fades() -> (Scene, View) {
    let mut sc = Scene::default();
    let (cv, ci) = cube();
    let stripes: Vec<Mat4> = (0..12).map(|k| Mat4::from_scale_rotation_translation(Vec3::new(1.0, 30.0, 0.2), Quat::IDENTITY, Vec3::new(k as f32 * 2.0 - 11.0, 4.0, -0.05))).collect();
    sc.parts.push(Part::new("ground", cv.clone(), ci.clone(), Material { base: [0.3, 0.32, 0.3, 1.0], ..Default::default() }, vec![Mat4::from_scale_rotation_translation(Vec3::new(80.0, 80.0, 0.2), Quat::IDENTITY, Vec3::new(0.0, 0.0, -0.1))]));
    sc.parts.push(Part::new("stripes", cv.clone(), ci.clone(), Material { base: [0.9, 0.9, 0.85, 1.0], ..Default::default() }, stripes));
    let row = |y: f32| (0..6).map(|k| Mat4::from_scale_rotation_translation(Vec3::new(1.6, 1.6, 1.6), Quat::IDENTITY, Vec3::new(k as f32 * 2.4 - 6.0, y, 0.9))).collect::<Vec<_>>();
    sc.parts.push(Part::new("blended", cv.clone(), ci.clone(), Material { base: [0.95, 0.45, 0.1, 1.0], blend: true, ..Default::default() }, row(0.0)));
    sc.parts.push(Part::new("cut", cv.clone(), ci.clone(), Material { base: [0.2, 0.55, 0.95, 1.0], cut: 0.5, ..Default::default() }, row(4.0)));
    sc.parts.push(Part::new("opaque", cv, ci, Material { base: [0.35, 0.8, 0.3, 1.0], ..Default::default() }, row(8.0)));
    (sc, view(Vec3::new(0.0, -10.0, 9.0), Vec3::new(0.0, 4.0, 0.0)))
}
const FADE: [f32; 6] = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0];
fn fades_each(r: &mut Renderer, k: u32) {
    if k > 0 { return; }
    for name in ["blended", "cut", "opaque"] { let id = r.part(name).expect("part"); r.update_instance_alpha(id, 0, &FADE); }
}

#[test]
fn golden_instance_alpha() { check_with("instance_alpha", fades(), &[], fades_each); }

/// Mean of (colour channel − the strongest other channel) in a 9x9 window around each box of a row (projected box centres)
fn row_strength(img: &image::RgbaImage, v: &View, y: f32, ch: usize) -> Vec<f32> {
    (0..6).map(|k| {
        let c = v.view_proj * glam::Vec4::new(k as f32 * 2.4 - 6.0, y, 1.7, 1.0);
        let (sx, sy) = (((c.x / c.w) * 0.5 + 0.5) * W as f32, (0.5 - (c.y / c.w) * 0.5) * H as f32);
        let mut sum = 0.0;
        for dy in -4..=4 { for dx in -4..=4 {
            let p = img.get_pixel((sx as i32 + dx) as u32, (sy as i32 + dy) as u32);
            let o = (0..3).filter(|&i| i != ch).map(|i| p[i] as f32).fold(0.0, f32::max);
            sum += p[ch] as f32 - o;
        } }
        sum / 81.0
    }).collect()
}

/// Instance alpha on blended, alpha-cut and alpha-to-coverage (MSAA) materials: what shows of each box falls with its alpha
/// and is gone at 0; opaque boxes ignore it
#[test]
fn instance_alpha_fades() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for a2c in [false, true] {
        let mut o = Options::default();
        o.tune.msaa = Some(a2c); o.diag.alpha_to_coverage = a2c;
        let (sc, v) = fades();
        let mut r = Renderer::new_headless((W, H), &o).expect("renderer");
        r.set_scene(&sc);
        let out = std::env::temp_dir().join(format!("trilit_instance_alpha_{a2c}.png"));
        for k in 0..8 { fades_each(&mut r, k); r.frame(Some(&v), None, (k == 7).then_some(out.as_path())).expect("frame"); }
        let img = image::open(&out).expect("shot").to_rgba8();
        let (blend, cut, opaque) = (row_strength(&img, &v, 0.0, 0), row_strength(&img, &v, 4.0, 2), row_strength(&img, &v, 8.0, 1));
        eprintln!("a2c {a2c}: blended {blend:.0?} cut {cut:.0?} opaque {opaque:.0?}");
        for (name, row) in [("blended", &blend), ("cut", &cut)] {
            assert!(row[0] > 40.0 && row[5] < 0.15 * row[0], "{name} (a2c {a2c}): full box shows, alpha 0 is gone: {row:.0?}");
            assert!(row.windows(2).all(|w| w[1] <= w[0] + 0.08 * row[0]), "{name} (a2c {a2c}): fades with alpha: {row:.0?}");
            assert!(row[2] > 0.25 * row[0] && row[2] < 0.9 * row[0], "{name} (a2c {a2c}): alpha 0.6 is partly there: {row:.0?}");
        }
        assert!(opaque.iter().all(|x| (x - opaque[0]).abs() < 0.2 * opaque[0]), "opaque ignores alpha: {opaque:.0?}");
    }
}

#[test]
fn golden_particles() { let mut ids = None; check_with("particles", boxes(), &[], |r, k| golden_particles_each(r, k, &mut ids)); }

#[test]
fn golden_lights() { let (sc, v, ls) = lights(); check("lights", (sc, v), &ls); }

/// The bundled demo glTF (instanced crates in a node hierarchy, texture, vertex colours, blended glass,
/// generated normals) with its spot and point lights, the spot casting shadows.
#[cfg(feature = "gltf")]
fn gltf_demo() -> (Scene, View, Vec<Light>) {
    let mut sc = Scene::default();
    let m = trilit::gltf::load(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/assets/demo.gltf")).expect("demo.gltf");
    let mut ls = m.lights.clone();
    ls[0].shadow = true;
    m.add_to(&mut sc, Mat4::IDENTITY);
    let d = Vec3::new(-0.5, 0.6, 0.35).normalize();
    sc.env = Some(Env { sun_dir: d.into(), sun: [0.35, 0.3, 0.26], hemi_sky: [0.12, 0.15, 0.22], hemi_ground: [0.04, 0.04, 0.045], ..Env::default() });
    (sc, view(Vec3::new(-5.0, -6.5, 4.5), Vec3::new(0.0, 0.0, 0.4)), ls)
}

#[cfg(feature = "gltf")]
#[test]
fn golden_gltf() { let (sc, v, ls) = gltf_demo(); check("gltf", (sc, v), &ls); }
