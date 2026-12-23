//! Instances of one skinned part each take their own joint palette, and two values per instance reach the `ext_pose` hook of a shader
//! extension: in the view and in the shadow maps, through culling and when instances move. Checked against separate parts.
//!   cargo test --release --test instance_poses
use glam::{Mat4, Quat, Vec3};
use trilit::ext::{ShaderExt, DEFAULT_HOOKS};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Image, Light, Material, Part, Scene, Spot, Vertex};
use trilit::skin::pack_skin_ext;
use trilit::world::{PartDesc, PartId};

const W: u32 = 320;
const H: u32 = 240;
/// Beside the view, so culling takes it out and the others move up in the packed list
const AWAY: Vec3 = Vec3::new(0.0, -60.0, 0.0);

fn quad(half: [f32; 2], z: f32) -> Vec<[f32; 3]> { vec![[-half[0], -half[1], z], [half[0], -half[1], z], [half[0], half[1], z], [-half[0], half[1], z]] }
/// Upright bar, 2 m high in 8 pieces: the lower half follows bone 0, the upper half bone 1. Alpha-cut, so the depth pre-pass takes part too
fn bar(at: Vec<Mat4>) -> PartDesc {
    let (mut verts, mut idx) = (vec![], vec![]);
    for k in 0..=8u32 { for x in [-0.3f32, 0.3] {
        let z = k as f32 * 0.25;
        verts.push(Vertex { pos: [x, 0.0, z], nrm: [0.0, -1.0, 0.0], uv: [0.5; 2], col: [1.0; 4], ext: pack_skin_ext([(z > 1.0) as u16 as _, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]) });
    } if k > 0 { let a = k * 2 - 2; idx.extend([a, a + 1, a + 3, a, a + 3, a + 2]); } }
    PartDesc { part: Part::new("bar", verts, idx, Material { base: [0.9, 0.2, 0.1, 1.0], double: true, cut: 0.5, image: Some(0), ..Default::default() }, at), images: vec![Image { w: 2, h: 2, rgba: vec![255; 16] }] }
}
fn ground() -> Part {
    let v = quad([30.0, 30.0], 0.0).into_iter().map(|pos| Vertex { pos, nrm: [0.0, 0.0, 1.0], uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] }).collect();
    Part::new("ground", v, vec![0, 1, 2, 0, 2, 3], Material { base: [0.6, 0.6, 0.6, 1.0], ..Default::default() }, vec![Mat4::IDENTITY])
}
fn renderer(sun: bool, ext: Option<&str>) -> Renderer {
    let ext = ext.map(|w| ShaderExt { name: "pose".into(), wgsl: format!("{DEFAULT_HOOKS}\n{w}"), bindings: vec![], blend_modes: vec![] });
    let mut r = Renderer::new_headless((W, H), &Options { ext, ..Default::default() }).expect("renderer");
    let mut e = Env { shadow: sun, sun_dir: [0.35, -0.45, 0.8], ..Env::default() };
    if !sun { e.sun = [0.0; 3]; e.hemi_sky = [0.05; 3]; e.hemi_ground = [0.05; 3]; }
    r.set_scene(&Scene { parts: vec![ground()], env: Some(e), ..Default::default() });
    if !sun { r.set_lights(&[Light { pos: [1.5, -4.0, 7.0], color: [1.0; 3], intensity: 900.0, range: 40.0, spot: Some(Spot { dir: Vec3::new(-0.2, 0.55, -0.8).normalize().into(), inner: 0.6, outer: 0.7 }), shadow: true }]); }
    r
}
fn shot(r: &mut Renderer, tag: &str) -> image::RgbaImage {
    let (eye, at) = (Vec3::new(0.0, -9.0, 5.0), Vec3::new(0.0, 0.5, 0.7));
    let v = View { view_proj: Mat4::perspective_infinite_reverse_rh(0.8, W as f32 / H as f32, 0.05) * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y: 0.8 };
    let out = std::env::temp_dir().join(format!("trilit_poses_{tag}.png"));
    for k in 0..6 { r.frame(Some(&v), None, (k == 5).then_some(out.as_path())).expect("frame"); }
    image::open(&out).expect("read shot").to_rgba8()
}
/// Pixels that differ by more than 2 steps
fn off(a: &image::RgbaImage, b: &image::RgbaImage) -> usize { a.pixels().zip(b.pixels()).filter(|(p, q)| (0..3).any(|k| p[k].abs_diff(q[k]) > 2)).count() }
fn bend(deg: f32) -> [Mat4; 2] {
    let j = Vec3::Z;
    [Mat4::IDENTITY, Mat4::from_translation(j) * Mat4::from_quat(Quat::from_rotation_y(deg.to_radians())) * Mat4::from_translation(-j)]
}
fn at(x: f32) -> Mat4 { Mat4::from_translation(Vec3::new(x, 0.0, 0.0)) * Mat4::from_rotation_z(0.4) }

/// The same bars as parts of their own, one instance and one pose each
fn apart(sun: bool, tag: &str, bars: &[(f32, f32)]) -> image::RgbaImage {
    let mut r = renderer(sun, None);
    for &(x, deg) in bars { let p = r.add_part(bar(vec![at(x)])).expect("part"); assert!(r.set_part_skin(p, 2)); r.update_joints(p, &bend(deg)); }
    shot(&mut r, tag)
}
fn together(r: &mut Renderer) -> PartId {
    let p = r.add_part(bar(vec![Mat4::from_translation(AWAY), at(-2.0), at(0.0), at(2.0)])).expect("part");
    assert!(r.set_part_palettes(p, 2, 3));
    // Poses 0 and 1 in one call, 2 on its own; what would run past the last pose is dropped
    r.update_joints_of(p, 0, &[bend(80.0), bend(0.0)].concat());
    r.update_joints_of(p, 2, &[bend(-60.0), bend(33.0)].concat());
    r.update_joints_of(p, 3, &bend(33.0));
    r.update_instance_palettes(p, 1, &[1, 0, 2]);
    p
}

fn each_its_own(sun: bool) {
    let t = if sun { "sun" } else { "spot" };
    let mut r = renderer(sun, None);
    let p = together(&mut r);
    let a = shot(&mut r, &format!("{t}_a"));
    let want = apart(sun, &format!("{t}_a_ref"), &[(-2.0, 0.0), (0.0, 80.0), (2.0, -60.0)]);
    assert_eq!(off(&a, &want), 0, "{t}: instances with palettes against parts of their own");
    let same = apart(sun, &format!("{t}_same"), &[(-2.0, 80.0), (0.0, 80.0), (2.0, 80.0)]);
    assert!(off(&a, &same) > 800, "{t}: the test would not notice if all took pose 0");
    // The pose stays with its instance when that moves, and can be changed
    r.update_instances(p, 1, &[at(2.0), at(-2.0), at(0.0)]);
    r.update_instance_palettes(p, 3, &[1]);
    let b = shot(&mut r, &format!("{t}_b"));
    assert_eq!(off(&b, &apart(sun, &format!("{t}_b_ref"), &[(2.0, 0.0), (-2.0, 80.0), (0.0, 0.0)])), 0, "{t}: after moving");
    // A number past the last pose gives the last one; a new set of palettes starts over at pose 0
    r.update_instance_palettes(p, 1, &[9, 9, 9, 9]);
    assert_eq!(off(&shot(&mut r, &format!("{t}_c")), &apart(sun, &format!("{t}_c_ref"), &[(2.0, -60.0), (-2.0, -60.0), (0.0, -60.0)])), 0, "{t}: past the end");
    assert!(r.set_part_skin(p, 2) && r.joint_stats().0 == 2);
    assert_eq!(off(&shot(&mut r, &format!("{t}_d")), &apart(sun, &format!("{t}_d_ref"), &[(2.0, 0.0), (-2.0, 0.0), (0.0, 0.0)])), 0, "{t}: back to one palette");
}
#[test]
fn every_instance_takes_its_own_pose_in_view_and_sun_shadow() { each_its_own(true); }
#[test]
fn every_instance_takes_its_own_pose_in_spot_shadows() { each_its_own(false); }

/// `ext_pose` moving vertices by the instance's values must look like instances standing there: view, sun shadow, spot shadow
#[test]
fn instance_values_steer_the_pose_hook_in_every_pass() {
    let hook = "fn ext_pose(v: VIn) -> VIn { var o = v; o.pos.x += v.m1.w; o.pos.z *= 1.0 + v.m2.w; return o; }";
    let place = |x: f32, dx: f32, up: f32| Mat4::from_translation(Vec3::new(x, 0.0, 0.0)) * Mat4::from_translation(Vec3::X * dx) * Mat4::from_scale(Vec3::new(1.0, 1.0, 1.0 + up));
    let base = [Mat4::from_translation(AWAY), place(-2.0, 0.0, 0.0), place(0.2, 0.0, 0.0), place(1.6, 0.0, 0.0)];
    for sun in [true, false] {
        let t = if sun { "hook_sun" } else { "hook_spot" };
        let mut r = renderer(sun, Some(hook));
        let p = r.add_part(bar(base.to_vec())).expect("part");
        let plain = shot(&mut r, &format!("{t}_0"));
        let mut q = renderer(sun, None);
        let s = q.add_part(bar(base.to_vec())).expect("part");
        assert_eq!(off(&plain, &shot(&mut q, &format!("{t}_0_ref"))), 0, "{t}: without values nothing moves");
        r.update_instance_values(p, 2, &[[-0.5, 0.0], [0.6, -0.4]]);
        r.update_instances(p, 1, &[base[1], base[2]]); // moving keeps the values
        q.update_instances(s, 2, &[place(0.2, -0.5, 0.0), place(1.6, 0.6, -0.4)]);
        let (a, b) = (shot(&mut r, &format!("{t}_1")), shot(&mut q, &format!("{t}_1_ref")));
        assert!(off(&a, &plain) > 800, "{t}: the hook does nothing");
        // Another order of the same sums rounds differently: a few edge pixels
        assert!(off(&a, &b) < 25, "{t}: {} pixels off", off(&a, &b));
    }
}
