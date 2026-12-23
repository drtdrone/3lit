//! Two savings that must not show: standard materials that hand over no part coordinates from the vertex to the fragment shader, and the 3×3 shadow
//! filter done with four lookups instead of nine. Each is compared with the plain way.
//!   cargo test --release --test lean_and_pcf
use glam::{Mat4, Vec3};
use trilit::ext::{ShaderExt, DEFAULT_HOOKS};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Image, Light, Material, Part, Photo, Scene, Spot, Vertex};

const W: u32 = 480;
const H: u32 = 320;

fn cube() -> (Vec<Vertex>, Vec<u32>) {
    let (mut v, mut i) = (vec![], vec![]);
    for (n, a, b) in [(Vec3::X, Vec3::Y, Vec3::Z), (-Vec3::X, Vec3::Z, Vec3::Y), (Vec3::Y, Vec3::Z, Vec3::X), (-Vec3::Y, Vec3::X, Vec3::Z), (Vec3::Z, Vec3::X, Vec3::Y), (-Vec3::Z, Vec3::Y, Vec3::X)] {
        let k = v.len() as u32;
        for (s, t) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            v.push(Vertex { pos: ((n + a * s + b * t) * 0.5).into(), nrm: n.into(), uv: [s * 0.5 + 0.5, t * 0.5 + 0.5], col: [1.0; 4], ext: [0.0; 4] });
        }
        i.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
    }
    (v, i)
}
/// Boxes of every plain material kind on a floor, one with an image surface (which still needs the part coordinates)
fn scene(outdoor: bool) -> Scene {
    let (v, i) = cube();
    let img = Image { w: 4, h: 4, rgba: (0..16).flat_map(|k| if (k + k / 4) % 2 == 0 { [255, 200, 60, 255] } else { [40, 60, 200, 255] }).collect() };
    let at = |x: f32, y: f32| vec![Mat4::from_translation(Vec3::new(x, y, 0.75)) * Mat4::from_rotation_z(0.5) * Mat4::from_scale(Vec3::new(1.0, 1.0, 1.5))];
    let mats = [
        Material { base: [0.8, 0.2, 0.1, 1.0], roughness: 0.4, ..Default::default() },
        Material { base: [1.0; 4], image: Some(0), ..Default::default() },
        Material { base: [0.2, 0.7, 0.3, 1.0], double: true, metal: 1.0, roughness: 0.3, ..Default::default() },
        Material { base: [0.3, 0.4, 0.9, 0.5], blend: true, ..Default::default() },
        Material { base: [1.0; 4], photo: Some(Photo { image: 0, size: 0.7, gain: 1.0, turn: false, vary: true }), ..Default::default() },
    ];
    let mut parts = vec![Part::new("floor", v.clone(), i.clone(), Material { base: [0.6, 0.6, 0.6, 1.0], ground: outdoor, ..Default::default() }, vec![Mat4::from_scale_rotation_translation(Vec3::new(40.0, 40.0, 0.2), Default::default(), Vec3::Z * -0.1)])];
    for (k, m) in mats.into_iter().enumerate() { parts.push(Part::new(&format!("box{k}"), v.clone(), i.clone(), m, at(k as f32 * 1.8 - 3.6, (k % 2) as f32))); }
    let env = outdoor.then(|| Env { sun_dir: [0.5, 0.6, 0.45], shadow_half: 12.0, shadow_far: 60.0, ..Default::default() });
    Scene { parts, images: vec![img], env, ..Default::default() }
}
fn shot(tag: &str, outdoor: bool, lights: bool, hooks: Option<&str>, patches: &[(&str, &str)]) -> image::RgbaImage {
    let mut opt = Options { ext: hooks.map(|h| ShaderExt { name: "hooks".into(), wgsl: h.into(), bindings: vec![], blend_modes: vec![] }), ..Default::default() };
    opt.diag.wgsl_patches = patches.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
    let mut r = Renderer::new_headless((W, H), &opt).expect("renderer");
    r.set_scene(&scene(outdoor));
    if lights {
        let l = |x: f32| Light { pos: [x, 5.0, 4.5], color: [1.0; 3], intensity: 60.0, range: 30.0, spot: Some(Spot { dir: Vec3::new(-0.1 * x, -0.75, -0.6).normalize().into(), inner: 0.6, outer: 0.75 }), shadow: true };
        r.set_lights(&[l(-2.0), l(2.0)]);
    }
    let (eye, at) = (Vec3::new(1.0, -7.5, 4.0), Vec3::new(0.0, 0.3, 0.4));
    let v = View { view_proj: Mat4::perspective_infinite_reverse_rh(0.8, W as f32 / H as f32, 0.05) * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y: 0.8 };
    let out = std::env::temp_dir().join(format!("trilit_lean_{tag}.png"));
    for k in 0..6 { r.frame(Some(&v), None, (k == 5).then_some(out.as_path())).expect("frame"); }
    image::open(&out).expect("read shot").to_rgba8()
}
/// (largest difference, pixels that differ by more than 2 steps)
fn diff(a: &image::RgbaImage, b: &image::RgbaImage) -> (u8, usize) {
    let d = |(p, q): (&image::Rgba<u8>, &image::Rgba<u8>)| (0..3).map(|k| p[k].abs_diff(q[k])).max().unwrap();
    (a.pixels().zip(b.pixels()).map(d).max().unwrap(), a.pixels().zip(b.pixels()).filter(|&x| d(x) > 2).count())
}

/// An extension that mentions a part coordinate gets the full vertex output; the picture must be the same without it
#[test]
fn materials_without_part_coordinates_look_the_same() {
    let full = DEFAULT_HOOKS.replace("fn ext_vs(v: VIn, o: ptr<function, VOut>) {}", "fn ext_vs(v: VIn, o: ptr<function, VOut>) { if (mmode() > 90.0) { (*o).lp = v.pos; } }");
    assert!(full.contains(".lp"));
    for outdoor in [true, false] {
        let t = if outdoor { "out" } else { "in" };
        let (a, b) = (shot(&format!("{t}_lean"), outdoor, !outdoor, None, &[]), shot(&format!("{t}_full"), outdoor, !outdoor, Some(&full), &[]));
        let d = diff(&a, &b);
        assert!(d.0 <= 1, "{t}: {d:?}");
    }
}

/// Four lookups against the nine they stand for, in the sun's map and in spot maps
#[test]
fn four_shadow_lookups_equal_nine() {
    const SUN: &str = "  let k = pcf_taps(uv, fr.shadow_px.x);\n";
    const SPOT: &str = "  let t = pcf_taps(uv, fr.maps.x);\n";
    let nine = |tex: &str, texel: &str, layer: &str, own: &str| format!("  if (true) {{ var s = 0.0; for (var y = -1; y <= 1; y++) {{ for (var x = -1; x <= 1; x++) {{ s += textureSampleCompareLevel({tex}, s_cmp, uv + vec2<f32>(f32(x), f32(y)) * {texel}, {layer}, d); }} }} return s / 9.0; }}\n{own}");
    let (sun, spot) = (nine("t_shadow", "fr.shadow_px.x", "c", SUN), nine("t_spots", "fr.maps.x", "k", SPOT));
    for (t, outdoor, patch) in [("sun", true, (SUN, sun.as_str())), ("spot", false, (SPOT, spot.as_str()))] {
        let (a, b) = (shot(&format!("{t}_4"), outdoor, !outdoor, None, &[]), shot(&format!("{t}_9"), outdoor, !outdoor, None, &[patch]));
        let one = shot(&format!("{t}_1"), outdoor, !outdoor, None, &[(patch.0, &format!("  if (true) {{ return 1.0; }}\n{}", patch.0))]);
        assert!(diff(&a, &one).1 > 2000, "{t}: no shadow in the picture, the test would see nothing");
        let d = diff(&a, &b);
        println!("{t}: {d:?}");
        // The sampler blends in steps of 1/256, so the two ways round differently
        assert!(d.0 <= 2, "{t}: {d:?}");
    }
}
