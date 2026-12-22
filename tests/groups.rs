//! Cell groups with large parts are uploaded in bands: no job handles much more than 1 MB, and the group then draws exactly like the same
//! parts given with the scene, LOD levels included.
//!   cargo test --release --test groups
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, Tune, View};
use trilit::scene::{Env, Material, Part, Prim, Scene, Vertex};
use trilit::world::{GroupDesc, GroupState};

const W: u32 = 320;
const H: u32 = 240;

/// Wavy ground of n × n quads over 200 m, beginning `y` metres ahead
fn sheet(n: u32, y: f32) -> (Vec<Vertex>, Vec<u32>) {
    let at = |i: u32, j: u32| { let (x, d) = (i as f32 / n as f32 * 200.0 - 100.0, j as f32 / n as f32 * 200.0 + y); Vec3::new(x, d, 2.0 * (x * 0.15).sin() * (d * 0.11).cos()) };
    let mut v = Vec::new();
    for j in 0..=n { for i in 0..=n {
        let p = at(i, j);
        let nr = Vec3::new(-0.3 * (p.x * 0.15).cos() * (p.y * 0.11).cos(), 0.22 * (p.x * 0.15).sin() * (p.y * 0.11).sin(), 1.0).normalize();
        v.push(Vertex { pos: p.into(), nrm: nr.into(), uv: [0.0; 2], col: [i as f32 / n as f32, 0.6, j as f32 / n as f32, 1.0], ext: [0.0; 4] });
    } }
    let mut ix = Vec::new();
    for j in 0..n { for i in 0..n { let a = j * (n + 1) + i; ix.extend([a, a + 1, a + n + 2, a, a + n + 2, a + n + 1]); } }
    (v, ix)
}
/// Two pieces of several MB, an empty one and LOD levels; and a small part
fn parts() -> Vec<Part> {
    let m = |c: f32| Material { base: [c, 0.8, 0.8, 1.0], ..Default::default() };
    let ((v, i), (v2, i2)) = (sheet(400, 5.0), sheet(300, 210.0));
    let mut big = Part::new("big", v, i, m(0.9), vec![Mat4::IDENTITY, Mat4::from_translation(Vec3::new(210.0, 0.0, 0.0))]);
    big.prims.push(Prim { verts: vec![], idx: vec![], mat: m(0.1) });
    big.prims.push(Prim { verts: v2, idx: i2, mat: m(0.3) });
    trilit::lod::build(&mut big, &Tune::default());
    assert!(!big.lods.is_empty(), "the test part needs LOD levels");
    let (v, i) = sheet(4, 20.0);
    vec![big, Part::new("small", v, i, m(0.5), vec![Mat4::from_translation(Vec3::Z * 3.0) * Mat4::from_scale(Vec3::splat(0.1))])]
}
fn base() -> Scene { let mut s = Scene::default(); s.env = Some(Env::default()); s }
fn grab(r: &mut Renderer, tag: &str) -> image::RgbaImage {
    let (eye, at) = (Vec3::new(0.0, 0.0, 12.0), Vec3::new(10.0, 80.0, 0.0));
    let v = View { view_proj: Mat4::perspective_infinite_reverse_rh(0.9, W as f32 / H as f32, 0.05) * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y: 0.9 };
    let out = std::env::temp_dir().join(format!("trilit_groups_{tag}.png"));
    for _ in 0..4 { r.frame(Some(&v), None, None).expect("frame"); }
    r.frame(Some(&v), None, Some(&out)).expect("frame");
    image::open(&out).expect("read shot").to_rgba8()
}

#[test]
fn large_parts_go_up_in_bands_and_draw_the_same() {
    let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    let mut whole = base();
    whole.parts = parts();
    r.set_scene(&whole);
    let want = grab(&mut r, "scene");
    r.set_scene(&base());
    let empty = grab(&mut r, "empty");
    assert!(want != empty, "the parts do not show");

    let parts = parts();
    let bytes: usize = parts.iter().flat_map(|p| &p.prims).map(|q| 2 * std::mem::size_of_val(&q.verts[..]) + q.idx.len() * 4).sum();
    // no time left after the first job of a call: every call does exactly one
    r.set_upload_budget(0.0);
    let id = r.add_group(GroupDesc { name: "cell".into(), images: vec![], parts }).expect("group");
    let (mut calls, mut worst) = (0, 0.0f32);
    while r.group_state(id) != GroupState::Ready {
        r.pump_uploads();
        worst = worst.max(r.upload_ms());
        calls += 1;
        assert!(calls < 10_000, "the group never appears");
    }
    eprintln!("{:.1} MB (vertices read twice) in {calls} jobs, longest {worst:.2} ms", bytes as f32 / 1e6);
    assert!(calls > bytes >> 20, "{calls} jobs for {bytes} bytes: some handled more than 1 MB");
    r.set_upload_budget(2.0);
    let got = grab(&mut r, "group");
    let n = got.pixels().zip(want.pixels()).filter(|(a, b)| a != b).count();
    assert_eq!(n, 0, "pixels differ from the same parts in the scene");

    // removed halfway: nothing is left behind
    r.remove_group(id);
    let id = r.add_group(GroupDesc { name: "gone".into(), images: vec![], parts: self::parts() }).expect("group");
    r.set_upload_budget(0.0);
    for _ in 0..5 { r.pump_uploads(); }
    r.remove_group(id);
    assert!(grab(&mut r, "removed") == empty, "a group removed while uploading shows");
}

/// Parts with equal materials share one material group: fading or skinning one of them must leave the others alone
#[test]
fn equal_materials_do_not_leak_fade_or_skin() {
    let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    let part = |name: &str, x: f32| { let (v, i) = sheet(8, 20.0); Part::new(name, v, i, Material { base: [0.9, 0.3, 0.2, 1.0], ..Default::default() }, vec![Mat4::from_translation(Vec3::new(x, 0.0, 0.0)) * Mat4::from_scale(Vec3::splat(0.2))]) };
    let (left, right) = (|| part("left", -10.0), || part("right", 30.0));
    let shot = |r: &mut Renderer, tag: &str, parts: Vec<Part>| { let mut s = base(); s.parts = parts; r.set_scene(&s); grab(r, tag) };
    let both = shot(&mut r, "both", vec![left(), right()]);
    let only = shot(&mut r, "only", vec![right()]);
    assert!(both != only, "the left part does not show");

    r.set_scene(&base());
    let mut add = |p: Part| { let g = r.add_group(GroupDesc { name: p.name.clone(), images: vec![], parts: vec![p] }).expect("group"); while r.group_state(g) != GroupState::Ready { r.pump_uploads(); } g };
    let (a, _b) = (add(left()), add(right()));
    assert!(grab(&mut r, "groups") == both, "groups differ from the scene");
    r.set_group_dither(a, 0.0, 0.0);
    assert!(grab(&mut r, "faded") == only, "fading one part changed the other");
    r.set_group_dither(a, 0.0, 1.0);
    assert!(grab(&mut r, "back") == both, "the faded part did not come back");

    let id = r.group_parts(a)[0];
    assert!(r.set_part_skin(id, 1));
    r.update_joints(id, &[Mat4::from_translation(Vec3::Z * -1.0e4)]);
    assert!(grab(&mut r, "skinned") == only, "skinning one part changed the other");
}
