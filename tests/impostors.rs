//! Baked tree impostors: sun behind the tree comes through the leaves, the leaf noise leaves thin trunks whole, and baked leaf
//! normals light the crown and turn with the tree.
//!   cargo test --release --test impostors
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Image, ImpBake, ImpVar, Material, Part, Prim, Scene, Vertex};

const W: u32 = 320;
const H: u32 = 320;
const HALF: f32 = 6.0;
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

type Mesh = (Vec<Vertex>, Vec<u32>);
fn quad(m: &mut Mesh, c: Vec3, a: Vec3, b: Vec3) {
    let k = m.0.len() as u32;
    for (s, t) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        m.0.push(Vertex { pos: (c + a * s + b * t).into(), nrm: a.cross(b).normalize().into(), uv: [s * 0.5 + 0.5, t * 0.5 + 0.5], col: [1.0; 4], ext: [0.0; 4] });
    }
    m.1.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
}

/// Tree 12 m high: a trunk 0.14 m wide (about one image pixel) up to 6 m, a crown of 700 leaf quads 6 to 12 m up
fn tree() -> ImpVar {
    let (mut wood, mut leaf) = ((vec![], vec![]), (vec![], vec![]));
    quad(&mut wood, Vec3::Z * 3.0, Vec3::X * 0.07, Vec3::Z * 3.0);
    quad(&mut wood, Vec3::Z * 3.0, Vec3::Y * 0.07, Vec3::Z * 3.0);
    for k in 0..700 {
        let f = k as f32;
        let (z, a, r) = (1.0 - 2.0 * (f + 0.5) / 700.0, f * 2.399_963, 3.0 * (0.5 + 0.5 * (f * 0.618).fract()));
        let d = Vec3::new((1.0 - z * z).sqrt() * a.cos(), (1.0 - z * z).sqrt() * a.sin(), z);
        let u = d.cross(Vec3::new(0.3, 0.5, 0.81)).normalize();
        quad(&mut leaf, Vec3::Z * 9.0 + d * r, u * 0.3, d.cross(u) * 0.3);
    }
    ImpVar { wood, leaf, half: HALF, cy: 6.0 }
}

/// The impostor seen from 40 m, sun straight behind it (30° up) or none, against a black sky
fn shot(quality: &str, sun: f32) -> image::RgbaImage { shot_of(quality, tree(), Vec3::new(0.0, 0.87, 0.5), sun, 0.0) }
/// Any tree turned by `yaw`, sun of strength `sun` toward `to_sun`
fn shot_of(quality: &str, tree: ImpVar, to_sun: Vec3, sun: f32, yaw: f32) -> image::RgbaImage { shot_leaf(quality, tree, to_sun, sun, yaw, [60, 140, 40, 255], 0.0) }
/// The same with this leaf colour and `Material::imp[2]` (0 leaves .. 1 petals)
fn shot_leaf(quality: &str, tree: ImpVar, to_sun: Vec3, sun: f32, yaw: f32, leaf: [u8; 4], petal: f32) -> image::RgbaImage {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let one = |c: [u8; 4]| Image { w: 4, h: 4, rgba: c.repeat(16) };
    let mut sc = Scene { images: vec![one([120, 70, 40, 255]), one(leaf), Image { w: 0, h: 0, rgba: vec![] }], ..Default::default() };
    sc.imp_bakes.push(ImpBake { name: "tree".into(), vars: vec![tree], bark: 0, leaf: 1, out: 2 });
    let q = |x: f32, y: f32, k: f32| Vertex { pos: [k * HALF, k * HALF, 6.0 + k * HALF], nrm: [0.0, 0.0, 1.0], uv: [x, y], col: [1.0; 4], ext: [0.0; 4] };
    let mat = Material { image: Some(2), cut: 0.5, double: true, mode: 4, swap: [1e-6, 0.15], imp: [HALF, 6.0, petal, 0.0], no_cast: true, ..Default::default() };
    sc.parts.push(Part { name: "impostor".into(), prims: vec![Prim { verts: vec![q(-0.5, -0.5, -1.0), q(0.5, -0.5, 1.0), q(0.5, 0.5, 1.0), q(-0.5, 0.5, -1.0)], idx: vec![0, 1, 2, 0, 2, 3], mat }],
        instances: vec![Mat4::from_rotation_z(yaw)], icol: Some(vec![[0.0; 3]]), lods: vec![], lod_auto: false, lod_shape: 0 });
    let dir = to_sun.normalize();
    sc.env = Some(Env { sun_dir: dir.into(), sun: [sun; 3], sun_disc: [0.0; 3], hemi_sky: [0.5; 3], hemi_ground: [0.5; 3], zenith: [0.0; 3], horizon: [0.0; 3], shadow: false, ..Env::default() });
    let mut r = Renderer::new_headless((W, H), &Options { quality: quality.into(), ..Default::default() }).expect("renderer");
    r.set_scene(&sc);
    let (eye, at) = (Vec3::new(0.0, -40.0, 6.0), Vec3::new(0.0, 0.0, 6.0));
    let v = View { view_proj: Mat4::perspective_infinite_reverse_rh(0.35, W as f32 / H as f32, 0.1) * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: Vec3::Y, focus: at, fov_y: 0.35 };
    let out = std::env::temp_dir().join(format!("trilit_impostor_{quality}_{sun}.png"));
    r.frame(Some(&v), None, None).expect("frame");
    r.frame(Some(&v), None, Some(&out)).expect("frame");
    image::open(&out).expect("read shot").to_rgba8()
}

#[test]
fn sun_behind_the_tree_comes_through_the_leaves() {
    for quality in ["low", "high"] {
        let (off, on) = (shot(quality, 0.0), shot(quality, 3.0));
        // middle of the crown: its normal faces the camera, away from the sun
        let green = |img: &image::RgbaImage| { let (mut s, mut n) = (0.0f64, 0.0f64); for y in 70..110 { for x in 140..180 { let p = img.get_pixel(x, y); if p[1] > 20 { s += p[1] as f64; n += 1.0; } } } s / n.max(1.0) };
        let (a, b) = (green(&off), green(&on));
        eprintln!("{quality}: crown green without sun {a:.1}, with the sun behind it {b:.1}");
        assert!(a > 20.0, "the crown is drawn");
        assert!(b > a * 1.2, "no light comes through the leaves");
    }
}

/// Light through the crown is yellow-green for leaves; blossom must keep its own hue instead of turning olive
#[test]
fn light_through_petals_keeps_their_colour() {
    let blue_to_green = |sun: f32, petal: f32| {
        let img = shot_leaf("high", tree(), Vec3::new(0.0, 0.87, 0.5), sun, 0.0, [200, 150, 170, 255], petal);
        let (mut g, mut b) = (0.0f64, 0.0f64);
        for y in 70..110 { for x in 140..180 { let p = img.get_pixel(x, y); if p[1] > 20 { g += p[1] as f64; b += p[2] as f64; } } }
        assert!(g > 0.0, "the crown is drawn");
        b / g
    };
    let (own, leaf, petal) = (blue_to_green(0.0, 0.0), blue_to_green(3.0, 0.0), blue_to_green(3.0, 1.0));
    eprintln!("blue to green of the blossom: without sun {own:.3}, light through it as leaves {leaf:.3}, as petals {petal:.3}");
    assert!((petal - own).abs() < 0.04, "the blossom changes its hue");
    assert!(leaf < own - 0.08, "green leaves tint the light");
}

#[test]
fn leaf_noise_keeps_the_trunk_whole() {
    let img = shot("high", 0.0);
    // brightest bark pixel of each row: none missing, all alike (the noise changes alpha and brightness clump by clump)
    let rows: Vec<u8> = (185..285).map(|y| (150..170).map(|x| img.get_pixel(x, y)).filter(|p| p[0] > 30 && p[0] > p[1]).map(|p| p[0]).max().unwrap_or(0)).collect();
    let (lo, hi) = (*rows.iter().min().unwrap(), *rows.iter().max().unwrap());
    eprintln!("bark brightness along the trunk {lo} to {hi}");
    assert!(lo > 0, "the trunk is broken up");
    assert!(hi - lo < 6, "the leaf noise marks the trunk");
}

/// Every leaf faces the tree's +x: bright with the sun there, dark once the tree is turned around
#[test]
fn baked_leaf_normals_turn_with_the_tree() {
    for quality in ["low", "high"] {
        let green = |yaw: f32| {
            let mut t = tree();
            for v in &mut t.leaf.0 { v.nrm = [1.0, 0.0, 0.0]; }
            // expected about 1.8 : 1 (sun on the leaves against sun through them, plus sky light)
            // the leaves are lit on the side the camera sees: keep every quad facing the camera (-y), whatever its normal says
            let img = shot_of(quality, facing(t, yaw), Vec3::new(1.0, 0.0, 0.3), 3.0, yaw);
            let (mut s, mut n) = (0.0f64, 0.0f64);
            for y in 70..110 { for x in 140..180 { let p = img.get_pixel(x, y); if p[1] > 20 { s += (p[1] as f64 / 255.0).powf(2.2); n += 1.0; } } }
            s / n.max(1.0)
        };
        let (toward, away) = (green(0.0), green(std::f32::consts::PI));
        eprintln!("{quality}: leaves toward the sun {toward:.3}, turned away {away:.3} (linear)");
        assert!(toward > away * 1.4, "baked normals do not light the crown");
    }
}
/// Leaf triangles wound so their front shows to a camera at -y once the tree is turned by `yaw`
fn facing(mut t: ImpVar, yaw: f32) -> ImpVar {
    let cam = Mat4::from_rotation_z(-yaw).transform_vector3(-Vec3::Y);
    for k in t.leaf.1.chunks_mut(3) {
        let p = |i: u32| Vec3::from(t.leaf.0[i as usize].pos);
        if (p(k[1]) - p(k[0])).cross(p(k[2]) - p(k[0])).dot(cam) < 0.0 { k.swap(1, 2); }
    }
    t
}
