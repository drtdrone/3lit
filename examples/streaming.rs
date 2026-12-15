//! Streaming a large world in tiles: the camera flies north over an endless city, tiles of
//! 120 m are queued with `add_group` as they come into range and dropped with `remove_group`
//! when they leave. Uploads run inside `frame` within a time budget (`set_upload_budget`),
//! so a tile appears a few frames after it is queued instead of stalling a frame.
//! A real application would build tile meshes on a worker thread; here they are tiny.
//!   cargo run --release --example streaming
//!   cargo run --release --example streaming -- --shot streaming.png --frames 400
mod common;
use common::*;
use glam::{Mat4, Quat, Vec3};
use std::collections::HashMap;
use trilit::render::{Renderer, View};
use trilit::scene::{Env, Material, Part, Scene};
use trilit::world::{GroupDesc, GroupId};

const TILE: f32 = 120.0;
const RANGE: i32 = 7; // tiles kept in each direction

struct Stream { tiles: HashMap<(i32, i32), GroupId>, speed: f32 }

/// One tile: a ground square and a block of buildings, all in tile-local coordinates.
fn tile(i: i32, j: i32) -> GroupDesc {
    let mut rng = Rng::new(((i as i64 * 73856093) ^ (j as i64 * 19349663)) as u64);
    let at = Mat4::from_translation(Vec3::new(i as f32 * TILE, j as f32 * TILE, 0.0));
    let (pv, pi) = plane(1);
    let shade = 0.85 + 0.15 * rng.f();
    let ground = Part::new(&format!("ground {i},{j}"), pv, pi, Material { base: [0.42 * shade, 0.44 * shade, 0.4 * shade, 1.0], ..Default::default() }, vec![at * Mat4::from_scale(Vec3::new(TILE, TILE, 1.0))]);
    let (cv, ci) = cube();
    let mut boxes = vec![];
    let mut cols = vec![];
    for y in 0..4 { for x in 0..4 {
        if rng.f() < 0.2 { continue; }
        let h = rng.range(6.0, 25.0) * if rng.f() < 0.1 { 4.0 } else { 1.0 };
        let p = Vec3::new(x as f32 * 28.0 - 42.0, y as f32 * 28.0 - 42.0, h * 0.5);
        boxes.push(at * Mat4::from_scale_rotation_translation(Vec3::new(rng.range(12.0, 20.0), rng.range(12.0, 20.0), h), Quat::IDENTITY, p));
        let g = rng.range(0.55, 0.9);
        cols.push([g, g * 0.97, g * 0.92]);
    } }
    let mut b = Part::new(&format!("blocks {i},{j}"), cv, ci, Material { base: [1.0; 4], ..Default::default() }, boxes);
    b.icol = Some(cols);
    GroupDesc { name: format!("tile {i},{j}"), parts: vec![ground, b], images: vec![] }
}

impl Demo for Stream {
    fn scene(&mut self) -> Scene {
        // The scene starts empty; everything arrives as groups.
        let mut sc = Scene::default();
        sc.env = Some(Env { fog_mode: 2, fog_a: 0.0012, shadow_half2: 400.0, ..Env::default() });
        sc
    }
    fn setup(&mut self, r: &mut Renderer) { r.set_upload_budget(1.0); }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        let eye = Vec3::new(0.0, t * self.speed, 90.0);
        let (ci, cj) = ((eye.x / TILE).round() as i32, (eye.y / TILE).round() as i32);
        // Queue tiles in range (nearest first), drop tiles out of range.
        let mut want: Vec<(i32, i32)> = (-RANGE..=RANGE).flat_map(|a| (-RANGE..=RANGE).map(move |b| (ci + a, cj + b))).filter(|k| !self.tiles.contains_key(k)).collect();
        want.sort_by_key(|&(i, j)| (i - ci).pow(2) + (j - cj).pow(2));
        for k in want { if let Some(g) = r.add_group(tile(k.0, k.1)) { self.tiles.insert(k, g); } }
        self.tiles.retain(|&(i, j), g| { let keep = (i - ci).abs() <= RANGE && (j - cj).abs() <= RANGE; if !keep { r.remove_group(*g); } keep });
        camera(r, eye, eye + Vec3::new(0.0, 300.0, -120.0), 60.0)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> { run("trilit: streaming", Stream { tiles: HashMap::new(), speed: 60.0 }) }
