//! Instances added by `Renderer::set_instance_count` draw like instances the part was uploaded with.
//!   cargo test --release --test instance_count
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};

const W: u32 = 400;
const H: u32 = 300;

fn cube() -> (Vec<Vertex>, Vec<u32>) {
    let (mut v, mut i) = (vec![], vec![]);
    for (n, a, b) in [
        (Vec3::X, Vec3::Y, Vec3::Z), (-Vec3::X, Vec3::Z, Vec3::Y),
        (Vec3::Y, Vec3::Z, Vec3::X), (-Vec3::Y, Vec3::X, Vec3::Z),
        (Vec3::Z, Vec3::X, Vec3::Y), (-Vec3::Z, Vec3::Y, Vec3::X),
    ] {
        let k = v.len() as u32;
        for (s, t) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            v.push(Vertex { pos: ((n + a * s + b * t) * 0.5).into(), nrm: n.into(), uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] });
        }
        i.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
    }
    (v, i)
}


/// A pad and boxes standing on it. `icol` colours the boxes
fn scene(boxes: Vec<Mat4>, icol: Option<Vec<[f32; 3]>>) -> Scene {
    let (v, i) = cube();
    let grey = Material { base: [0.5, 0.5, 0.5, 1.0], ..Default::default() };
    let mut sc = Scene::default();
    sc.parts.push(Part::new("ground", v.clone(), i.clone(), grey.clone(), vec![Mat4::from_translation(Vec3::Z * -0.5) * Mat4::from_scale(Vec3::new(60.0, 60.0, 1.0))]));
    let mut b = Part::new("boxes", v, i, grey, boxes);
    b.icol = icol;
    sc.parts.push(b);
    sc.env = Some(Env { sun_dir: [-0.7, 0.0, 0.7], sun: [3.0; 3], hemi_sky: [0.2; 3], hemi_ground: [0.2; 3], shadow: true, shadow_half: 20.0, shadow_far: 200.0, shadow_size: 2048, ..Env::default() });
    sc
}
fn spots() -> Vec<Mat4> { (0..4).map(|k| Mat4::from_translation(Vec3::new(-4.5 + 3.0 * k as f32, 0.0, 0.5))).collect() }
fn shot(r: &mut Renderer, tag: &str) -> image::RgbaImage {
    let (eye, at) = (Vec3::new(0.0, -10.0, 9.0), Vec3::ZERO);
    let v = View { view_proj: Mat4::perspective_infinite_reverse_rh(0.8, W as f32 / H as f32, 0.05) * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y: 0.8 };
    let out = std::env::temp_dir().join(format!("trilit_instance_count_{tag}.png"));
    for k in 0..3 { r.frame(Some(&v), None, (k == 2).then_some(out.as_path())).expect("frame"); }
    image::open(&out).expect("read shot").to_rgba8()
}

#[test]
fn added_instances_draw_like_uploaded_ones() {
    let new = || Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    let red = [0.9, 0.2, 0.2];
    let mut r = new();
    // The first box is red; the others say no colour, so they are white and cast shadows
    r.set_scene(&scene(spots(), Some(vec![red, [1.0; 3], [1.0; 3], [1.0; 3]])));
    let want = shot(&mut r, "want");
    r.set_scene(&scene(spots()[..1].to_vec(), Some(vec![red])));
    let one = shot(&mut r, "one");
    let id = r.part("boxes").expect("part");
    r.set_instance_count(id, 4);
    assert!(shot(&mut r, "hidden") == one, "added instances show before they are placed");
    r.update_instances(id, 1, &spots()[1..]);
    let got = shot(&mut r, "got");
    assert!(want != one);
    assert!(got == want, "added instances draw differently from uploaded ones");
    // A slot given up and taken again starts afresh
    r.update_instance_colors(id, 1, &[[0.0; 3]; 3]);
    r.update_instance_alpha(id, 1, &[0.0; 3]);
    r.set_instance_count(id, 1);
    r.set_instance_count(id, 4);
    r.update_instances(id, 1, &spots()[1..]);
    assert!(shot(&mut r, "again") == want, "a slot keeps the colour of the instance it held before");
}
