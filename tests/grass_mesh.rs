//! Mesh grass clumps (`GrassField::mesh`): a synthetic clump (one red blade, 1 m tall) seen from 0.5 m above flat ground.
//! - mesh clumps keep their size in metres: blades reach above the eye line (the horizon row), lawn clumps (7–13 cm) never do
//! - mesh clumps keep their vertex colour (red), so the lawn colour is not mixed in
//! - after a quality change (new clump spacing, new order table) the field is still drawn
//!   cargo test --release --test grass_mesh
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, GrassField, GrassMesh, Material, Part, Scene, Vertex};

const W: u32 = 320;
const H: u32 = 240;
const FOV: f32 = 1.0;
const EYE: f32 = 0.5;

fn quad(name: &str, a: Vec3, u: Vec3, v: Vec3, m: Material) -> Part {
    let n = u.cross(v).normalize();
    let vs = [a, a + u, a + u + v, a + v].iter().map(|p| Vertex { pos: (*p).into(), nrm: n.into(), uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] }).collect();
    Part::new(name, vs, vec![0, 1, 2, 0, 2, 3], m, vec![Mat4::IDENTITY])
}

/// Black floor at z = 0 and a black wall 60 m ahead hiding the sky, with a sun so the grass is lit
fn scene() -> Scene {
    let black = Material { base: [0.0, 0.0, 0.0, 1.0], unlit: true, ..Default::default() };
    let mut sc = Scene::default();
    sc.parts.push(quad("floor", Vec3::new(-500.0, -500.0, 0.0), Vec3::X * 1000.0, Vec3::Y * 1000.0, black.clone()));
    sc.parts.push(quad("wall", Vec3::new(-500.0, 60.0, -10.0), Vec3::X * 1000.0, Vec3::Z * 500.0, black));
    sc.env = Some(Env { sun_dir: Vec3::new(0.2, -0.5, 0.8).normalize().into(), sun: [3.0, 3.0, 3.0], ..Env::default() });
    sc
}

/// One blade: a quad 0.2 m wide and 1 m tall in clump units (Y up), stride 14 (pos, nrm, t, blade share, phase, flutter, rgba)
fn blade() -> (Vec<f32>, Vec<u32>) {
    let mut v = vec![];
    for (x, y) in [(-0.1f32, 0.0f32), (0.1, 0.0), (0.1, 1.0), (-0.1, 1.0)] {
        v.extend_from_slice(&[x, y, 0.0, 0.0, 0.0, 1.0, y, 0.1, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0]);
    }
    (v, vec![0, 1, 2, 0, 2, 3])
}

fn field(mesh: Option<GrassMesh>) -> GrassField {
    let (clump_verts, clump_idx) = blade();
    GrassField { clump_verts, clump_idx, ground: 0.0, mask: None, strip: None, height: None, mesh }
}

/// Camera 0.5 m above the ground looking level along +y: the eye line is the middle row
fn view() -> View {
    let eye = Vec3::new(0.0, 0.0, EYE);
    let fwd = Vec3::Y;
    let proj = Mat4::perspective_infinite_reverse_rh(FOV, W as f32 / H as f32, 0.05);
    View { view_proj: proj * Mat4::look_to_rh(eye, fwd, Vec3::Z), eye, fwd, focus: eye + fwd * 10.0, fov_y: FOV }
}

/// (red pixels above the eye line, red pixels in all, non-black pixels whose colour is not red)
fn shot(r: &mut Renderer, name: &str) -> (usize, usize, usize) {
    let out = std::env::temp_dir().join(format!("trilit_grass_mesh_{name}.png"));
    let v = view();
    for _ in 0..3 { r.frame(Some(&v), None, None).expect("frame"); }
    r.frame(Some(&v), None, Some(&out)).expect("frame");
    let img = image::open(&out).expect("read shot").to_rgba8();
    let (mut above, mut red, mut other) = (0, 0, 0);
    for (_, y, p) in img.enumerate_pixels() {
        let (r8, g8, b8) = (p[0] as u32, p[1] as u32, p[2] as u32);
        if r8 > 30 && r8 > 3 * g8 && r8 > 3 * b8 {
            red += 1;
            if y < H / 2 - 2 { above += 1; }
        } else if r8 + g8 + b8 > 30 { other += 1; }
    }
    (above, red, other)
}

fn renderer() -> Renderer {
    let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    r.set_scene(&scene());
    r.set_quality("high");
    r
}

#[test]
fn mesh_clumps_keep_size_and_colour() {
    let mut r = renderer();
    r.set_grass(Some(&field(None)));
    let (lawn_above, lawn_px, _) = shot(&mut r, "lawn");
    assert!(lawn_px > 0, "lawn clumps not drawn");
    assert_eq!(lawn_above, 0, "lawn clumps reach above the eye line");
    r.set_grass(Some(&field(Some(GrassMesh { spacing: 1.0, scale: [1.0, 1.0] }))));
    let (above, red, other) = shot(&mut r, "mesh");
    eprintln!("lawn {lawn_px} px; mesh: above {above}, red {red}, other {other}");
    assert!(above > 50, "mesh blades (1 m) should rise above the 0.5 m eye line: {above}");
    assert!(red > 4 * other, "mesh clumps lost their vertex colour: red {red}, other {other}");
}

#[test]
fn mesh_clumps_follow_quality_spacing() {
    let mut r = renderer();
    r.set_grass(Some(&field(Some(GrassMesh { spacing: 1.0, scale: [1.0, 1.0] }))));
    let (_, high, _) = shot(&mut r, "high");
    r.set_quality("medium");
    let (_, medium, _) = shot(&mut r, "medium");
    eprintln!("high {high} px, medium {medium} px");
    assert!(medium > 0, "mesh clumps vanished after the spacing change");
    // Medium spacing is 1.5x the high spacing: fewer blades cover less of the frame
    assert!(medium < high, "medium {medium} should cover less than high {high}");
}
