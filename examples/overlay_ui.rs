//! Drawing 2D on top of the scene. The renderer does not build UI; it draws triangles and textures
//! you hand it each frame (`overlay::Frame`): positions in logical pixels, sRGB colours with
//! premultiplied alpha. Any UI library can feed it (the DRT app uses egui). Here a panel shows a
//! live bar graph of frame times (scaled to the slowest frame shown), drawn with a 1 × 1 white texture and vertex colours.
//!   cargo run --release --example overlay_ui
//!   cargo run --release --example overlay_ui -- --shot overlay_ui.png
mod common;
use common::*;
use glam::{Mat4, Quat, Vec3};
use std::time::Instant;
use trilit::overlay::{Draw, Frame, TexId, TexWrite, Vertex};
use trilit::render::{Renderer, View};
use trilit::scene::{Material, Part, Scene};

const N: usize = 120;

struct Hud { times: [f32; N], k: usize, last: Option<Instant>, verts: Vec<Vertex>, idx: Vec<u32>, made_tex: bool }

impl Hud {
    fn rect(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, c: [u8; 4]) {
        let b = self.verts.len() as u32;
        for (x, y) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)] { self.verts.push(Vertex { pos: [x, y], uv: [0.5, 0.5], color: c }); }
        self.idx.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
    }
}

impl Demo for Hud {
    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default();
        let (pv, pi) = plane(1);
        sc.parts.push(Part::new("ground", pv, pi, Material { base: rgb(0x7d8b6a), ..Default::default() }, vec![Mat4::from_scale(Vec3::new(400.0, 400.0, 1.0))]));
        let (cv, ci) = cube();
        let mut rng = Rng::new(4);
        let boxes = (0..300).map(|_| { let h = rng.range(1.0, 6.0); Mat4::from_scale_rotation_translation(Vec3::new(2.0, 2.0, h), Quat::from_rotation_z(rng.f()), Vec3::new(rng.range(-60.0, 60.0), rng.range(-60.0, 60.0), h * 0.5)) }).collect();
        sc.parts.push(Part::new("boxes", cv, ci, Material { base: rgb(0xc9c1b0), ..Default::default() }, boxes));
        sc
    }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        let now = Instant::now();
        if let Some(l) = self.last { self.times[self.k % N] = (now - l).as_secs_f32() * 1e3; self.k += 1; }
        self.last = Some(now);
        orbit(r, Vec3::new(0.0, 0.0, 2.0), 50.0, 18.0, 45.0, t)
    }
    fn draw(&mut self, r: &mut Renderer, view: &View, shot: Option<&std::path::Path>) -> Result<(), trilit::Error> {
        // Rebuild the triangles each frame into reused buffers (no allocation once they have grown).
        self.verts.clear(); self.idx.clear();
        let (x0, y0, w, h) = (16.0, 16.0, 2.0 * N as f32 + 16.0, 96.0);
        self.rect(x0, y0, x0 + w, y0 + h, [0, 0, 0, 150]); // premultiplied: black at 60 % alpha
        // Bars scale to the slowest frame in view; colour marks 120 Hz (8.3 ms) and 60 Hz (16.7 ms) budgets.
        let top = self.times.iter().fold(0.0f32, |a, &b| a.max(b)).max(1e-3);
        for j in 0..N {
            let ms = self.times[(self.k + j) % N];
            let x = x0 + 8.0 + j as f32 * 2.0;
            let c = if ms > 16.7 { [230, 80, 60, 255] } else if ms > 8.4 { [240, 190, 60, 255] } else { [90, 200, 120, 255] };
            self.rect(x, y0 + h - 8.0 - ms / top * (h - 16.0), x + 1.5, y0 + h - 8.0, c);
        }
        let white = [255u8; 4];
        let writes = if self.made_tex { vec![] } else { vec![TexWrite { id: TexId(1), full: Some([1, 1]), pos: [0, 0], size: [1, 1], rgba: &white, linear: false }] };
        self.made_tex = true;
        let draws = [Draw { tex: TexId(1), clip: [0.0, 0.0, 1e5, 1e5], indices: 0..self.idx.len() as u32, base_vertex: 0 }];
        let ui = Frame { verts: &self.verts, indices: &self.idx, draws: &draws, writes: &writes, free: &[], scale: 1.0 };
        r.frame(Some(view), Some(ui), shot)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> { run("trilit: overlay_ui", Hud { times: [0.0; N], k: 0, last: None, verts: vec![], idx: vec![], made_tex: false }) }
