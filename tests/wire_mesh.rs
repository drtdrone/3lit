//! Welded wire mesh (`Material::wire`): a blended grey mesh panel in front of a red wall.
//! Near: the wall shows through the gaps and the wires are visible. Off (`pitch` 0): the panel is solid.
//! Far (wires much thinner than a pixel): the panel becomes an even film that dims the wall by about its average
//! coverage, with no moiré. Panel tops (near-horizontal faces) are not drawn.
//!   cargo test --release --test wire_mesh
use glam::{Mat4, Vec2, Vec3, Vec4};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex, WireMesh};

const W: u32 = 640;
const H: u32 = 360;
const FOV: f32 = 0.8;
const MESH: WireMesh = WireMesh { pitch: [0.05, 0.2], width: 0.006 };

static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn quad(a: Vec3, u: Vec3, v: Vec3, n: Vec3) -> (Vec<Vertex>, Vec<u32>) {
    let vs = [a, a + u, a + u + v, a + v].iter().map(|p| Vertex { pos: (*p).into(), nrm: n.into(), uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] }).collect();
    (vs, vec![0, 1, 2, 0, 2, 3])
}

/// Red wall at x = 2 (facing −x) and a grey panel at x = 0 spanning y −w/2..w/2, z 0..h, with a horizontal top face
fn scene(wire: WireMesh, w: f32, h: f32) -> Scene { scene_top(wire, w, h, true) }
fn scene_top(wire: WireMesh, w: f32, h: f32, top: bool) -> Scene {
    let env = Env { sun_dir: Vec3::new(-0.5, 0.2, 0.8).normalize().into(), sun: [1.0; 3], hemi_sky: [0.5; 3], hemi_ground: [0.5; 3], shadow: false, fog_a: 0.0, fog_b: 0.0, ..Env::default() };
    let mut sc = Scene { env: Some(env), ..Default::default() };
    let red = Material { base: [0.8, 0.05, 0.05, 1.0], unlit: true, ..Default::default() };
    let (v, i) = quad(Vec3::new(2.0, w, -h), Vec3::Y * (-2.0 * w), Vec3::Z * (3.0 * h), -Vec3::X);
    sc.parts.push(Part::new("wall", v, i, red, vec![Mat4::IDENTITY]));
    let grey = Material { base: [0.6, 0.6, 0.6, 1.0], unlit: true, blend: true, double: true, wire, ..Default::default() };
    let (v, i) = quad(Vec3::new(0.0, w * 0.5, 0.0), Vec3::Y * -w, Vec3::Z * h, -Vec3::X);
    sc.parts.push(Part::new("panel", v, i, grey.clone(), vec![Mat4::IDENTITY]));
    if top {
        let (v, i) = quad(Vec3::new(-0.05, -w * 0.5, h), Vec3::Y * w, Vec3::X * 0.1, Vec3::Z);
        sc.parts.push(Part::new("panel-top", v, i, grey, vec![Mat4::IDENTITY]));
    }
    sc
}

fn view(eye: Vec3, at: Vec3) -> View {
    let proj = Mat4::perspective_infinite_reverse_rh(FOV, W as f32 / H as f32, 0.05);
    View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y: FOV }
}
fn project(v: &View, p: Vec3) -> Vec2 { let q: Vec4 = v.view_proj * p.extend(1.0); Vec2::new((q.x / q.w * 0.5 + 0.5) * W as f32, (0.5 - q.y / q.w * 0.5) * H as f32) }

fn shot(name: &str, sc: &Scene, v: &View) -> image::RgbaImage {
    let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    r.set_scene(sc);
    let out = std::env::temp_dir().join(format!("trilit_wire_{name}.png"));
    for k in 0..3 { r.frame(Some(v), None, (k == 2).then_some(out.as_path())).expect("frame"); }
    eprintln!("wire mesh: {}", out.display());
    image::open(&out).expect("read shot").to_rgba8()
}

/// Pixels inside the screen rectangle of world points a (top-left) and b (bottom-right), shrunk by `pad` pixels
fn pixels(img: &image::RgbaImage, v: &View, a: Vec3, b: Vec3, pad: f32) -> Vec<[u8; 4]> {
    let (p, q) = (project(v, a), project(v, b));
    let (x0, x1) = ((p.x.min(q.x) + pad) as u32, (p.x.max(q.x) - pad) as u32);
    let (y0, y1) = ((p.y.min(q.y) + pad) as u32, (p.y.max(q.y) - pad) as u32);
    assert!(x1 > x0 + 4 && y1 > y0 + 4 && x1 < W && y1 < H, "window {x0}..{x1} x {y0}..{y1}");
    (y0..y1).flat_map(|y| (x0..x1).map(move |x| (x, y))).map(|(x, y)| img.get_pixel(x, y).0).collect()
}
/// Share of pixels that read as the red wall (red well above green)
fn red_share(px: &[[u8; 4]]) -> f32 { px.iter().filter(|c| c[0] as i32 - c[1] as i32 > 120).count() as f32 / px.len() as f32 }

#[test]
fn wire_mesh_shows_the_wall_through_the_gaps() {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let v = view(Vec3::new(-2.5, 0.0, 1.0), Vec3::new(0.0, 0.0, 1.0));
    let (a, b) = (Vec3::new(0.0, 0.8, 1.8), Vec3::new(0.0, -0.8, 0.2));
    let near = pixels(&shot("near", &scene(MESH, 2.0, 2.0), &v), &v, a, b, 2.0);
    let wires = near.iter().filter(|c| (c[0] as i32 - c[1] as i32) < 60).count() as f32 / near.len() as f32;
    let (rs, solid) = (red_share(&near), red_share(&pixels(&shot("off", &scene(WireMesh::default(), 2.0, 2.0), &v), &v, a, b, 2.0)));
    eprintln!("near: wall {rs:.3}, wires {wires:.3}; mesh off: wall {solid:.3}");
    assert!(rs > 0.6, "the wall must show through the gaps (red share {rs:.3})");
    assert!(wires > 0.04, "wires must be visible (grey share {wires:.3})");
    assert!(solid < 0.01, "without the mesh the blended panel is solid (red share {solid:.3})");
}

#[test]
fn wire_mesh_turns_into_an_even_film_far_away() {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // 60 m wide, 20 m tall panel from 300 m: one pixel is about 0.65 m, 13 vertical wires per pixel
    let v = view(Vec3::new(-300.0, 0.0, 10.0), Vec3::new(0.0, 0.0, 10.0));
    let img = shot("far", &scene(MESH, 60.0, 20.0), &v);
    let film = pixels(&img, &v, Vec3::new(0.0, 25.0, 18.0), Vec3::new(0.0, -25.0, 2.0), 1.0);
    let wall = pixels(&img, &v, Vec3::new(0.0, 50.0, 30.0), Vec3::new(0.0, 35.0, -5.0), 1.0);
    let mean = |px: &[[u8; 4]], k: usize| px.iter().map(|c| c[k] as f32).sum::<f32>() / px.len() as f32;
    let (fr, wr) = (mean(&film, 0), mean(&wall, 0));
    let sd = (film.iter().map(|c| (c[0] as f32 - fr).powi(2)).sum::<f32>() / film.len() as f32).sqrt();
    let dim = 1.0 - (fr - mean(&film, 1)) / (wr - mean(&wall, 1));
    eprintln!("far: wall red {wr:.1}, film red {fr:.1} (sd {sd:.2}), film covers {dim:.3}");
    assert!((0.08..0.4).contains(&dim), "the film should cover about the mesh's average ({dim:.3})");
    assert!(sd < 2.0, "the film must be even, no moiré (red sd {sd:.2})");
}

#[test]
fn wire_mesh_skips_the_panel_top() {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // From above and in front: the 10 cm deep top face must leave the picture exactly as without it
    let v = view(Vec3::new(-1.0, 0.0, 4.0), Vec3::new(0.0, 0.0, 2.0));
    let (with, without) = (shot("top", &scene_top(MESH, 2.0, 2.0, true), &v), shot("no_top", &scene_top(MESH, 2.0, 2.0, false), &v));
    let (a, b) = (pixels(&with, &v, Vec3::new(-0.05, 0.6, 2.0), Vec3::new(0.05, -0.6, 2.0), 0.0), pixels(&without, &v, Vec3::new(-0.05, 0.6, 2.0), Vec3::new(0.05, -0.6, 2.0), 0.0));
    let diff = a.iter().zip(&b).map(|(p, q)| (0..3).map(|k| (p[k] as i32 - q[k] as i32).abs()).max().unwrap()).max().unwrap();
    eprintln!("top face: {} pixels, max channel difference {diff}", a.len());
    assert!(diff <= 1, "the near-horizontal top face must not be drawn (max difference {diff})");
}
