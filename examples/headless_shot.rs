//! Rendering without a window, using the renderer API directly (no example helper):
//! a field of boxes is drawn off screen and saved as a PNG. Useful on servers and in tests.
//!   cargo run --release --example headless_shot -- [out.png]
use glam::{Mat4, Quat, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Material, Part, Scene, Vertex};

fn cube() -> (Vec<Vertex>, Vec<u32>) {
    let (mut v, mut i) = (vec![], vec![]);
    for (n, a, b) in [(Vec3::X, Vec3::Y, Vec3::Z), (-Vec3::X, Vec3::Z, Vec3::Y), (Vec3::Y, Vec3::Z, Vec3::X), (-Vec3::Y, Vec3::X, Vec3::Z), (Vec3::Z, Vec3::X, Vec3::Y), (-Vec3::Z, Vec3::Y, Vec3::X)] {
        let k = v.len() as u32;
        for (s, t) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            v.push(Vertex { pos: ((n + a * s + b * t) * 0.5).into(), nrm: n.into(), uv: [(s + 1.0) * 0.5, (t + 1.0) * 0.5], col: [1.0; 4], ext: [0.0; 4] });
        }
        i.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
    }
    (v, i)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out = std::env::args().nth(1).unwrap_or_else(|| "headless_shot.png".into());
    let (w, h) = (1280, 720);
    let mut r = Renderer::new_headless((w, h), &Options::default())?;

    // Coordinates are ENU (x east, y north, z up), metres.
    let mut sc = Scene::default();
    let (cv, ci) = cube();
    let ground = Material { base: [0.32, 0.36, 0.3, 1.0], ..Default::default() };
    sc.parts.push(Part::new("ground", cv.clone(), ci.clone(), ground, vec![Mat4::from_scale_rotation_translation(Vec3::new(120.0, 120.0, 0.2), Quat::IDENTITY, Vec3::new(0.0, 0.0, -0.1))]));
    // One part, many placements: 15 × 15 boxes of different heights, coloured per instance.
    let mut boxes = vec![];
    let mut cols = vec![];
    for y in 0..15 { for x in 0..15 {
        let hgt = 0.5 + ((x * 7 + y * 13) % 11) as f32 * 0.35;
        boxes.push(Mat4::from_scale_rotation_translation(Vec3::new(1.6, 1.6, hgt), Quat::IDENTITY, Vec3::new(x as f32 * 3.0 - 21.0, y as f32 * 3.0 - 6.0, hgt * 0.5)));
        let k = (x + y) as f32 / 28.0;
        cols.push([0.9 - 0.5 * k, 0.35 + 0.3 * k, 0.2 + 0.6 * k]);
    } }
    let mut p = Part::new("boxes", cv, ci, Material { base: [1.0; 4], ..Default::default() }, boxes);
    p.icol = Some(cols);
    sc.parts.push(p);
    r.set_scene(&sc);

    // The renderer uses a reverse-Z infinite perspective.
    let eye = Vec3::new(-26.0, -24.0, 16.0);
    let at = Vec3::new(0.0, 12.0, 0.0);
    let fov_y = 50f32.to_radians();
    let proj = Mat4::perspective_infinite_reverse_rh(fov_y, w as f32 / h as f32, 0.05);
    let view = View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y };
    // A few frames let the shadow map and buffers settle; the last one is saved.
    for k in 0..10 { r.frame(Some(&view), None, (k == 9).then_some(std::path::Path::new(&out)))?; }
    println!("saved {out}");
    Ok(())
}
