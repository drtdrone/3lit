//! Sun shadows by rays (`Tune::ray_shadows`) against the shadow maps they stand in for. Passes without a word where the device traces no rays.
//!   cargo test --release --test ray_shadows
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, Tune, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};

const W: u32 = 480;
const H: u32 = 320;

fn cube() -> (Vec<Vertex>, Vec<u32>) {
    let (mut v, mut i) = (vec![], vec![]);
    for (n, a, b) in [(Vec3::X, Vec3::Y, Vec3::Z), (-Vec3::X, Vec3::Z, Vec3::Y), (Vec3::Y, Vec3::Z, Vec3::X), (-Vec3::Y, Vec3::X, Vec3::Z), (Vec3::Z, Vec3::X, Vec3::Y), (-Vec3::Z, Vec3::Y, Vec3::X)] {
        let k = v.len() as u32;
        for (s, t) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            v.push(Vertex { pos: ((n + a * s + b * t) * 0.5).into(), nrm: n.into(), uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] });
        }
        i.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
    }
    (v, i)
}
fn at(x: f32, y: f32) -> Mat4 { Mat4::from_translation(Vec3::new(x, y, 0.75)) * Mat4::from_rotation_z(0.5) * Mat4::from_scale(Vec3::new(1.0, 1.0, 1.5)) }
/// Boxes on a floor: "still" has two, "mover" one
fn scene() -> Scene {
    let (v, i) = cube();
    let part = |name: &str, m: Material, at: Vec<Mat4>| Part::new(name, v.clone(), i.clone(), m, at);
    let parts = vec![
        part("floor", Material { base: [0.6, 0.6, 0.6, 1.0], ground: true, ..Default::default() }, vec![Mat4::from_scale_rotation_translation(Vec3::new(40.0, 40.0, 0.2), Default::default(), Vec3::Z * -0.1)]),
        part("still", Material { base: [0.8, 0.2, 0.1, 1.0], ..Default::default() }, vec![at(-2.5, 0.0), at(0.0, 0.8)]),
        part("mover", Material { base: [0.2, 0.3, 0.9, 1.0], ..Default::default() }, vec![at(2.5, 0.0)]),
    ];
    Scene { parts, images: vec![], env: Some(Env { sun_dir: [0.5, 0.6, 0.45], shadow_half: 12.0, shadow_far: 60.0, ..Default::default() }), ..Default::default() }
}
fn open(rays: bool) -> Renderer { Renderer::new_headless((W, H), &Options { tune: Tune { ray_shadows: rays, ..Default::default() }, ..Default::default() }).expect("renderer") }
fn shot(r: &mut Renderer, tag: &str) -> image::RgbaImage {
    let (eye, at) = (Vec3::new(1.0, -7.5, 4.0), Vec3::new(0.0, 0.3, 0.4));
    let v = View { view_proj: Mat4::perspective_infinite_reverse_rh(0.8, W as f32 / H as f32, 0.05) * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y: 0.8 };
    let out = std::env::temp_dir().join(format!("trilit_rays_{tag}.png"));
    // Meshes are prepared by the GPU while frames go on
    for _ in 0..200 { r.frame(Some(&v), None, None).expect("frame"); if !r.ray_shadows_pending() { break; } std::thread::sleep(std::time::Duration::from_millis(5)); }
    for k in 0..6 { r.frame(Some(&v), None, (k == 5).then_some(out.as_path())).expect("frame"); }
    image::open(&out).expect("read shot").to_rgba8()
}
/// Pixels that differ clearly
fn far_off(a: &image::RgbaImage, b: &image::RgbaImage) -> usize { a.pixels().zip(b.pixels()).filter(|(p, q)| (0..3).any(|k| p[k].abs_diff(q[k]) > 24)).count() }

#[test]
fn rays_cast_the_shadows_of_the_maps() {
    let mut r = open(true);
    if r.ray_shadows().is_none() { println!("no ray queries on this device"); return; }
    let mut m = open(false);
    assert_eq!(m.ray_shadows(), None);
    r.set_scene(&scene());
    m.set_scene(&scene());
    let mut bare = scene();
    bare.env.as_mut().expect("env").shadow = false;

    // The soft edge of the map is about a pixel wide here: only thin lines along the edges may differ
    let (a, b) = (shot(&mut r, "still"), shot(&mut m, "still_map"));
    assert_eq!(r.ray_stats().0, 3);
    let dark = { let mut n = open(false); n.set_scene(&bare); far_off(&shot(&mut n, "none"), &b) };
    println!("still: {} of {dark}", far_off(&a, &b));
    assert!(dark > 3000 && far_off(&a, &b) * 12 < dark);

    // A part that moves goes over to the maps, at its new place and nowhere else
    for x in [&mut r, &mut m] { let id = x.part("mover").expect("part"); x.update_instances(id, 0, &[at(2.0, 1.5)]); }
    let (a, b) = (shot(&mut r, "moved"), shot(&mut m, "moved_map"));
    assert_eq!(r.ray_stats().0, 2);
    println!("moved: {}", far_off(&a, &b));
    assert!(far_off(&a, &b) * 12 < dark);

    // Parts taken away and added
    for x in [&mut r, &mut m] { let id = x.part("still").expect("part"); x.remove_part(id); }
    let (a, b) = (shot(&mut r, "gone"), shot(&mut m, "gone_map"));
    assert_eq!(r.ray_stats().0, 0);
    assert_eq!(far_off(&a, &b), 0);

    // Switched off, everything is as in the renderer without
    r.set_scene(&scene()); m.set_scene(&scene());
    r.set_ray_shadows(false);
    assert!(a.dimensions() == b.dimensions() && shot(&mut r, "off") == shot(&mut m, "off_map"));
    r.set_ray_shadows(true);
    shot(&mut r, "on");
    assert_eq!(r.ray_stats().0, 3);
}
