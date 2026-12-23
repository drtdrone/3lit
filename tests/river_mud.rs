//! Mud in rivers (`Renderer::set_river_mud`): none leaves the picture as it was, thin mud turns the river green, thick mud brown, the same
//! colour as the plume (`Sea::plume`) it runs into; lakes keep their colour.
//!   cargo test --release --test river_mud
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Prim, Scene, Vertex};
use trilit::sea::{Sea, SeaPlume};

const W: u32 = 200;
/// River left of x = 0, lake right of it, over a bed 6 m down
fn scene() -> Scene {
    let quad = |name: &str, x: [f32; 2], z: f32, mat: Material| {
        let v = |x: f32, y: f32| Vertex { pos: [x, y, z], nrm: [0.0, 0.0, 1.0], col: [6.0, 0.0, 0.5, 0.0], ..bytemuck::Zeroable::zeroed() };
        Part { name: name.into(), prims: vec![Prim { verts: vec![v(x[0], -40.0), v(x[1], -40.0), v(x[1], 40.0), v(x[0], 40.0)], idx: vec![0, 1, 2, 0, 2, 3], mat }], instances: vec![Mat4::IDENTITY], icol: None, lods: vec![], lod_auto: false, lod_shape: 0 }
    };
    let water = |kind: f32| Material { base: [0.03, 0.12, 0.17, 1.0], blend: true, mode: 5, swap: [kind, 0.0], imp: [0.10, 0.30, 0.30, 0.45], ..Default::default() };
    Scene {
        env: Some(Env { shadow: false, sun: [0.0; 3], hemi_sky: [3.0; 3], hemi_ground: [3.0; 3], ..Default::default() }),
        parts: vec![quad("bed", [-40.0, 40.0], -6.0, Material { base: [0.2, 0.2, 0.2, 1.0], ..Default::default() }), quad("river", [-40.0, 0.0], 0.0, water(2.0)), quad("lake", [0.0, 40.0], 0.0, water(1.0))],
        ..Default::default()
    }
}
/// Mean linear light of the left (river) and right (lake) half
fn shoot(r: &mut Renderer, name: &str, up: f32) -> [[f64; 3]; 2] {
    let eye = Vec3::new(0.0, 0.0, up);
    let v = View { view_proj: Mat4::perspective_infinite_reverse_rh(1.0, 1.0, 0.1) * Mat4::look_to_rh(eye, -Vec3::Z, Vec3::Y), eye, fwd: -Vec3::Z, focus: eye, fov_y: 1.0 };
    let out = std::env::temp_dir().join(format!("trilit_river_mud_{name}.png"));
    r.frame(Some(&v), None, None).expect("frame");
    r.frame(Some(&v), None, Some(out.as_path())).expect("frame");
    let img = image::open(&out).expect("read shot").to_rgb8();
    let mut s = [[0.0; 3]; 2];
    for (x, _, c) in img.enumerate_pixels() {
        if x.abs_diff(W / 2) < 4 { continue; }
        for k in 0..3 { s[(x > W / 2) as usize][k] += (c[k] as f64 / 255.0).powf(2.2) / ((W / 2 - 4) * W) as f64; }
    }
    s
}

#[test]
fn rivers_take_the_colour_of_their_plume() {
    let mut opt = Options::default();
    opt.tune.msaa = Some(false);
    let mut r = Renderer::new_headless((W, W), &opt).expect("renderer");
    r.set_scene(&scene());
    r.water = [3.0, 1.0, 0.0];
    let p = SeaPlume::default();
    let plain = shoot(&mut r, "plain", 30.0);
    r.set_river_mud(p.mud, 0.0);
    assert_eq!(shoot(&mut r, "none", 30.0), plain);
    r.set_river_mud(p.mud, 0.05);
    let thin = shoot(&mut r, "thin", 30.0);
    r.set_river_mud(p.mud, 1.0);
    let thick = shoot(&mut r, "thick", 30.0);
    // Kept across scenes
    r.set_scene(&scene());
    assert_eq!(shoot(&mut r, "again", 30.0)[0], thick[0]);
    // The middle of the plume just off the mouth, in open sea
    // The streaks of the plume make the mud here 0.4 to 1.6 times its density: one of those must give the river the same colour
    let p = SeaPlume { mouth: [-60.0, 0.0], half_width: 400.0, reach: 4000.0, ..p };
    let same: Vec<_> = (0..13).map(|i| { r.set_river_mud(p.mud, p.density(-8.0, 0.0) * (0.4 + 0.1 * i as f32)); shoot(&mut r, "same", 30.0)[0] }).collect();
    r.set_scene(&Scene { parts: vec![], ..scene() });
    r.set_sea(Some(&Sea { plume: Some(p), ..Default::default() }));
    let sea = shoot(&mut r, "plume", 30.0);
    let off = |a: &[f64; 3]| (0..3).map(|k| (sea[0][k] / a[k] - 1.0).abs()).fold(0.0, f64::max);
    let best = same.iter().map(off).fold(f64::MAX, f64::min);
    println!("plain {:?}\nthin {:?}\nthick {:?}\nplume {:?}, river off by {best:.3}", plain[0], thin[0], thick[0], sea[0]);
    for s in [&thin, &thick] { for k in 0..3 { assert!((s[1][k] - plain[1][k]).abs() < 1e-3, "the lake changed"); } }
    let add = |s: &[[f64; 3]; 2], k: usize| s[0][k] - plain[0][k];
    assert!(add(&thin, 1) > 0.0 && add(&thin, 1) > 1.5 * add(&thin, 0), "thin mud is not green");
    assert!(thick[0][0] > thick[0][1] && thick[0][1] > thick[0][2] && thick[0][0] > 2.0 * plain[0][0], "thick mud is not brown");
    assert!(best < 0.08, "no river has the colour of the plume: {:?} {same:?}", sea[0]);
}
