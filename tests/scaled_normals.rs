//! Shading of instances whose axes are scaled differently, mirrored or sheared: the same as that of a mesh with the matrix already
//! worked into its vertices and true normals.
//!   cargo test --release --test scaled_normals
use glam::{Mat3, Mat4, Quat, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};

const W: u32 = 480;

/// Unit sphere
fn ball() -> (Vec<Vertex>, Vec<u32>) {
    let (nu, nv) = (96u32, 48u32);
    let mut v = vec![];
    for j in 0..=nv { for i in 0..=nu {
        let (a, b) = (i as f32 / nu as f32 * std::f32::consts::TAU, j as f32 / nv as f32 * std::f32::consts::PI);
        let p = [a.cos() * b.sin(), a.sin() * b.sin(), b.cos()];
        v.push(Vertex { pos: p, nrm: p, uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] });
    } }
    let mut ix = vec![];
    for j in 0..nv { for i in 0..nu { let a = j * (nu + 1) + i; ix.extend([a, a + nu + 1, a + 1, a + 1, a + nu + 1, a + nu + 2]); } }
    (v, ix)
}
fn shoot(verts: Vec<Vertex>, idx: Vec<u32>, m: Mat4, tag: &str) -> image::RgbaImage {
    let part = Part::new("ball", verts, idx, Material { base: [0.7, 0.7, 0.7, 1.0], double: true, ..Default::default() }, vec![m]);
    let sc = Scene { env: Some(Env { shadow: false, ..Default::default() }), parts: vec![part], ..Default::default() };
    let mut opt = Options::default();
    opt.tune.msaa = Some(false);
    let mut r = Renderer::new_headless((W, W), &opt).expect("renderer");
    r.set_scene(&sc);
    let eye = Vec3::new(1.5, -7.0, 2.5);
    let fwd = -eye.normalize();
    let v = View { view_proj: Mat4::perspective_infinite_reverse_rh(0.7, 1.0, 0.05) * Mat4::look_to_rh(eye, fwd, Vec3::Z), eye, fwd, focus: Vec3::ZERO, fov_y: 0.7 };
    let out = std::env::temp_dir().join(format!("trilit_scaled_{tag}.png"));
    r.frame(Some(&v), None, None).expect("frame");
    r.frame(Some(&v), None, Some(out.as_path())).expect("frame");
    image::open(&out).expect("read shot").to_rgba8()
}

#[test]
fn shading_follows_the_scaled_shape() {
    let turn = Mat4::from_quat(Quat::from_euler(glam::EulerRot::XYZ, 0.4, -0.3, 0.8));
    let cases = [
        ("uniform", turn * Mat4::from_scale(Vec3::splat(1.6))),
        ("flat", turn * Mat4::from_scale(Vec3::new(2.0, 1.5, 0.35))),
        ("mirrored", turn * Mat4::from_scale(Vec3::new(-0.6, 1.8, 1.2))),
        ("sheared", Mat4::from_scale(Vec3::new(1.8, 0.7, 1.0)) * turn),
    ];
    for (tag, m) in cases {
        let (v, ix) = ball();
        let n = Mat3::from_mat4(m).inverse().transpose();
        let baked = v.iter().map(|q| Vertex { pos: m.transform_point3(q.pos.into()).into(), nrm: (n * Vec3::from(q.nrm)).normalize().into(), ..*q }).collect();
        // Mirroring turns the winding round
        let turned = if m.determinant() < 0.0 { ix.chunks(3).flat_map(|t| [t[0], t[2], t[1]]).collect() } else { ix.clone() };
        let (a, b) = (shoot(v, ix, m, tag), shoot(baked, turned, Mat4::IDENTITY, &format!("{tag}_baked")));
        let bad = a.pixels().zip(b.pixels()).filter(|(a, b)| (0..3).any(|k| a[k].abs_diff(b[k]) > 3)).count();
        assert!(bad < 40, "{tag}: {bad} pixels differ from the baked mesh");
    }
}
