//! Three contrasting coasts shown up close for 10 seconds each (30 s loop):
//!   0–10 s : Tidal mudflat (갯벌 해안)   — `mud_diff`/`mud_nor_gl`, meandering channels, brackish estuarine water
//!  10–20 s : Coral-sand beach (산호사 해안) — `Material::sand`, `coralline`/`coral_rock` reef rocks, crystal-clear turquoise sea
//!  20–30 s : Pebble beach (몽돌 해안)     — `gravel_diff`/`gravel_nor_gl`, 1,400 smooth rounded basalt pebbles, deep coastal surf
//!
//!   cargo run --release --example three_coasts
//!   cargo run --release --example three_coasts -- --coast mud|coral|pebble
//!   cargo run --release --example three_coasts -- --coast coral --shot coral.png
mod common;
use common::*;
use glam::{Mat4, Quat, Vec3};
use std::sync::Arc;
use trilit::render::{Options, Post, Renderer, ToneMap, View};
use trilit::scene::{CloudNoise, Env, Image, Material, Part, Scene, Vertex};
use trilit::sea::{Sea, SeaField, SeaRocks, SeaWave};
use trilit::world::PartId;

const Y_MUD: f32 = -240.0;
const Y_CORAL: f32 = 0.0;
const Y_PEBBLE: f32 = 240.0;
const TURN_S: f32 = 10.0;
const PLANE_YAW: f32 = 2.38;
const PLANE_DRAFT: f32 = -0.18;

fn load_ground(file: &str) -> Image {
    let path = format!("{}/assets/ground/{file}", env!("CARGO_MANIFEST_DIR"));
    let im = image::open(&path).unwrap_or_else(|e| panic!("{path}: {e}")).to_rgba8();
    Image { w: im.width(), h: im.height(), rgba: im.into_raw() }
}

/// Waterline x for each local coast coordinate `ly` (sea lies toward +x).
fn shore_line(coast: u8, ly: f32) -> f32 {
    match coast {
        0 => 4.0 * (noise(2.1, ly / 28.0) - 0.5) + 1.8 * (noise(7.3, ly / 11.0) - 0.5),
        1 => 0.003 * ly * ly.min(60.0).abs() * ly.signum().abs() - 2.0 + 3.5 * (noise(4.7, ly / 26.0) - 0.5),
        _ => 3.0 * (noise(3.9, ly / 24.0) - 0.5) + 1.2 * (noise(8.5, ly / 10.0) - 0.5),
    }
}

/// Height function for each coast (`x` = cross-shore, `ly` = along-shore relative to coast center).
fn coast_height(coast: u8, x: f32, ly: f32) -> f32 {
    let d = x - shore_line(coast, ly);
    match coast {
        // 0: Tidal mudflat — ultra-gentle slope with curving tidal drainage runnels
        0 => {
            let base = if d > 0.0 {
                -0.028 * d - 0.00018 * d * d
            } else {
                (-0.026 * d).min(1.6 + 0.015 * -d)
            };
            let r1 = (ly * 0.14 + (x * 0.18).sin() * 1.4).sin().abs();
            let r2 = (ly * 0.31 - (x * 0.25 + 1.3).cos() * 0.9).sin().abs();
            let ch = (1.0 - smooth(0.0, 0.24, r1)) * 0.18 + (1.0 - smooth(0.0, 0.18, r2)) * 0.09;
            let flat_fade = smooth(-38.0, -4.0, d) * (1.0 - smooth(24.0, 58.0, d));
            (base - ch * flat_fade + 0.08 * (fbm(x / 14.0, ly / 14.0) - 0.5)).max(-10.0)
        }
        // 1: Coral-sand beach — gentle bright beach, shallow lagoon shelf & drop-off
        1 => {
            let bar = 0.22 * (-((d - 24.0 - 4.0 * (noise(ly / 26.0, 3.1) - 0.5)) / 7.5).powi(2)).exp();
            let z = if d > 0.0 {
                -0.052 * d - 0.00035 * d * d + bar
            } else {
                (-0.082 * d).min(2.4 + 0.018 * -d) + 3.2 * smooth(18.0, 75.0, -d) * (0.4 + 0.9 * fbm(x / 32.0, ly / 32.0))
            };
            (z + 0.10 * (fbm(x / 12.0, ly / 12.0) - 0.5) * smooth(2.0, 18.0, d.abs())).max(-16.0)
        }
        // 2: Pebble / shingle beach — steeper berm with brisk wave surge
        _ => {
            let berm = 0.42 * (-((d + 4.8) / 3.6).powi(2)).exp();
            let z = if d > 0.0 {
                -0.135 * d - 0.0006 * d * d
            } else {
                (-0.145 * d).min(2.9 + 0.025 * -d) + berm + 5.5 * smooth(18.0, 72.0, -d) * (0.4 + fbm(x / 28.0, ly / 28.0))
            };
            (z + 0.14 * (fbm(x / 10.0, ly / 10.0) - 0.5)).max(-18.0)
        }
    }
}

/// Build a textured terrain sheet for one coast (`tile_m` sets real-world UV repeat).
fn coast_sheet(
    name: &str,
    coast: u8,
    y_center: f32,
    tile_m: f32,
    nx: usize,
    ny: usize,
    x_min: f32,
    x_max: f32,
    ly_half: f32,
    mat: Material,
    sand_weight: bool,
) -> Part {
    let mut v = Vec::with_capacity((nx + 1) * (ny + 1));
    let mut idx = Vec::with_capacity(nx * ny * 6);
    for j in 0..=ny {
        let ly = -ly_half + (j as f32 / ny as f32) * (ly_half * 2.0);
        for i in 0..=nx {
            let x = x_min + (i as f32 / nx as f32) * (x_max - x_min);
            let z = coast_height(coast, x, ly);
            let hx = coast_height(coast, x + 0.35, ly) - coast_height(coast, x - 0.35, ly);
            let hy = coast_height(coast, x, ly + 0.35) - coast_height(coast, x, ly - 0.35);
            let nrm = Vec3::new(-hx, -hy, 0.7).normalize();
            let d = x - shore_line(coast, ly);
            let col = match coast {
                // Dark glistening estuarine mudflats
                0 => {
                    let wet = 1.0 - smooth(-0.4, 2.2, z + 0.25 * (noise(x * 0.5, ly * 0.5) - 0.5));
                    let c = Vec3::new(0.46, 0.43, 0.38).lerp(Vec3::new(0.24, 0.23, 0.20), wet);
                    [c.x, c.y, c.z, 1.0]
                }
                // Bright white coral sand with soft coastal tint further inland
                1 => {
                    let green = smooth(16.0, 32.0, -d + 6.0 * (fbm(x / 10.0, ly / 10.0) - 0.5));
                    let c = Vec3::new(0.84, 0.80, 0.71).lerp(Vec3::new(0.12, 0.19, 0.08), green);
                    [c.x, c.y, c.z, 1.0]
                }
                // Cool grey-slate shingle base (wet darkened near waterline)
                _ => {
                    let wet = 1.0 - smooth(0.1, 1.1, z);
                    let c = Vec3::new(0.56, 0.55, 0.53).lerp(Vec3::new(0.24, 0.25, 0.26), wet);
                    [c.x, c.y, c.z, 1.0]
                }
            };
            let ext0 = if sand_weight {
                1.0 - smooth(14.0, 28.0, -d + 6.0 * (fbm(x / 10.0, ly / 10.0) - 0.5))
            } else {
                0.0
            };
            v.push(Vertex {
                pos: [x, y_center + ly, z],
                nrm: nrm.into(),
                uv: [x / tile_m, -ly / tile_m],
                col,
                ext: [ext0, 0.0, 0.0, 0.0],
            });
        }
    }
    let row = (nx + 1) as u32;
    for j in 0..ny as u32 {
        for i in 0..nx as u32 {
            let a = j * row + i;
            idx.extend([a, a + 1, a + row + 1, a, a + row + 1, a + row]);
        }
    }
    Part::new(name, v, idx, mat, vec![Mat4::IDENTITY])
}

/// Smooth rounded basalt pebble mesh for the 몽돌 (pebble) coast.
fn pebble_mesh(rings: usize, segs: usize) -> (Vec<Vertex>, Vec<u32>) {
    let mut v = Vec::with_capacity((rings + 1) * (segs + 1));
    let mut idx = Vec::with_capacity(rings * segs * 6);
    for r in 0..=rings {
        let phi = (r as f32 / rings as f32 - 0.5) * std::f32::consts::PI;
        let (sp, cp) = phi.sin_cos();
        for s in 0..=segs {
            let th = (s as f32 / segs as f32) * std::f32::consts::TAU;
            let (st, ct) = th.sin_cos();
            let p = Vec3::new(cp * ct * 1.15, cp * st * 0.92, sp * 0.52);
            let n = Vec3::new(cp * ct / 1.15, cp * st / 0.92, sp / 0.52).normalize();
            v.push(Vertex {
                pos: p.into(),
                nrm: n.into(),
                uv: [s as f32 / segs as f32, r as f32 / rings as f32],
                col: [1.0; 4],
                ext: [0.0; 4],
            });
        }
    }
    let row = (segs + 1) as u32;
    for r in 0..rings as u32 {
        for s in 0..segs as u32 {
            let a = r * row + s;
            idx.extend([a, a + 1, a + row + 1, a, a + row + 1, a + row]);
        }
    }
    (v, idx)
}

/// Organic boulder mesh (used for coral reef rocks, tidal rocks, and coastal shingle boulders).
fn boulder_mesh(seed: f32, x: f32, y: f32, z: f32, radius: f32, squash_z: f32, uv_scale: f32, mat: Material) -> Part {
    let (w, h) = (36usize, 20usize);
    let at = |i: usize, j: usize| {
        let a = (i as f32 / (w - 1) as f32) * std::f32::consts::TAU;
        let up = (j as f32 / (h - 1) as f32 - 0.5) * std::f32::consts::PI;
        let d = Vec3::new(a.cos() * up.cos(), a.sin() * up.cos(), squash_z * up.sin());
        let q = d * 1.45 + Vec3::new(seed * 3.1, seed * 1.7, seed * 0.9);
        let r = radius * (0.72 + 0.42 * noise(q.x + 0.5 * q.z, q.y - 0.4 * q.z));
        Vec3::new(x, y, z) + d * r
    };
    let mut v = Vec::with_capacity(w * h);
    for j in 0..h {
        for i in 0..w {
            let p = at(i, j);
            let n = (at((i + 1) % (w - 1), j) - at((i + w - 2) % (w - 1), j))
                .cross(at(i, (j + 1).min(h - 1)) - at(i, j.saturating_sub(1)))
                .normalize_or(Vec3::Z);
            v.push(Vertex {
                pos: p.into(),
                nrm: n.into(),
                uv: [p.x * uv_scale + p.z * (uv_scale * 0.35), p.y * uv_scale - p.z * (uv_scale * 0.35)],
                col: [1.0; 4],
                ext: [0.0; 4],
            });
        }
    }
    let mut idx = Vec::with_capacity((w - 1) * (h - 1) * 6);
    for j in 0..h - 1 {
        for i in 0..w - 1 {
            let a = (j * w + i) as u32;
            let b = a + w as u32;
            idx.extend([a, a + 1, b + 1, a, b + 1, b]);
        }
    }
    Part::new("boulder", v, idx, mat, vec![Mat4::IDENTITY])
}

/// Soft coastal cumulus clouds for natural sky depth & shimmering reflections on wet sand, mud, and sea.
fn coastal_clouds() -> CloudNoise {
    let hash3 = |x: i32, y: i32, z: i32| -> f32 {
        let mut h = x.wrapping_mul(374761393)
            .wrapping_add(y.wrapping_mul(668265263))
            .wrapping_add(z.wrapping_mul(1274126177));
        h = (h ^ (h >> 13)).wrapping_mul(1103515245);
        ((h ^ (h >> 16)) as u32 & 0xFFFF) as f32 / 65535.0
    };
    let vnoise = |fx: f32, fy: f32, fz: f32, per: i32| -> f32 {
        let (ix, iy, iz) = (fx.floor() as i32, fy.floor() as i32, fz.floor() as i32);
        let (tx, ty, tz) = (fx - ix as f32, fy - iy as f32, fz - iz as f32);
        let (sx, sy, sz) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty), tz * tz * (3.0 - 2.0 * tz));
        let w = |v: i32| v.rem_euclid(per);
        let mut acc = 0.0;
        for dz in 0..=1 {
            for dy in 0..=1 {
                for dx in 0..=1 {
                    let wt = (if dx == 1 { sx } else { 1.0 - sx })
                        * (if dy == 1 { sy } else { 1.0 - sy })
                        * (if dz == 1 { sz } else { 1.0 - sz });
                    acc += wt * hash3(w(ix + dx), w(iy + dy), w(iz + dz));
                }
            }
        }
        acc
    };
    let mut weather = Vec::with_capacity(512 * 512);
    for y in 0..512 {
        for x in 0..512 {
            let (u, v) = (x as f32 / 512.0, y as f32 / 512.0);
            let n = vnoise(u * 5.0, v * 5.0, 0.7, 5) * 0.60
                + vnoise(u * 12.0, v * 12.0, 2.1, 12) * 0.28
                + vnoise(u * 24.0, v * 24.0, 4.9, 24) * 0.12;
            weather.push((n.clamp(0.0, 1.0) * 255.0) as u8);
        }
    }
    let mut shape = Vec::with_capacity(64 * 64 * 64);
    for z in 0..64 {
        for y in 0..64 {
            for x in 0..64 {
                let (u, v, w) = (x as f32 / 64.0, y as f32 / 64.0, z as f32 / 64.0);
                let n = vnoise(u * 4.0, v * 4.0, w * 4.0, 4) * 0.55
                    + vnoise(u * 8.0, v * 8.0, w * 8.0, 8) * 0.30
                    + vnoise(u * 16.0, v * 16.0, w * 16.0, 16) * 0.15;
                shape.push((n.clamp(0.0, 1.0) * 255.0) as u8);
            }
        }
    }
    CloudNoise { weather, shape, threshold: 0.52 }
}

/// Waves tuned for each coast (all travel roughly toward -x onto the shore).
fn coast_waves(coast: u8, t: f64, out: &mut Vec<SeaWave>) {
    let mut g = Rng::new(17 + coast as u64 * 13);
    out.clear();
    let (n, tmax, tmin, max_amp, steep): (usize, f64, f64, f64, f64) = match coast {
        // Gentle muddy ripples
        0 => (12, 4.2, 1.1, 0.055, 0.014),
        // Clear long coral-reef swell
        1 => (16, 7.2, 1.35, 0.16, 0.022),
        // Lively rolling shingle surf
        _ => (18, 6.2, 1.25, 0.21, 0.029),
    };
    for i in 0..n {
        let f = i as f64 / (n - 1).max(1) as f64;
        let omega = std::f64::consts::TAU / (tmax * (tmin / tmax).powf(f));
        let k = omega * omega / 9.81;
        let a = std::f64::consts::PI + 0.08 + g.range(-1.0, 1.0) as f64 * (0.14 + 0.55 * f);
        out.push(SeaWave::at([a.cos(), a.sin()], k, omega, (steep / k).min(max_amp), g.range(0.0, 6.28) as f64, t, [0.0; 2]));
    }
}

fn coast_sea(coast: u8, rocks: Option<Arc<SeaRocks>>, field: Option<Arc<SeaField>>) -> Sea {
    match coast {
        // 갯벌 해안: 탁한 기수역 + 오래 남는 거품
        0 => Sea {
            level: 0.0,
            deep: [0.038, 0.052, 0.042],
            shallow: [0.165, 0.145, 0.105],
            turbidity: 0.72,
            absorb: None,
            whitecaps: 0.0005,
            salinity: 20.0,
            organic: 0.78,
            trails: true,
            radius: 3000.0,
            rocks,
            field,
            ..Default::default()
        },
        // 산호사 해안: 투명한 에메랄드-터콰이즈 수색
        1 => Sea {
            level: 0.0,
            deep: [0.008, 0.048, 0.095],
            shallow: [0.06, 0.34, 0.34],
            turbidity: 0.03,
            absorb: Some([0.38, 0.045, 0.028]),
            whitecaps: 0.0008,
            salinity: 35.0,
            organic: 0.25,
            trails: true,
            radius: 3000.0,
            rocks,
            field,
            ..Default::default()
        },
        // 몽돌 해안: 깊고 맑은 코발트-그린 파도
        _ => Sea {
            level: 0.0,
            deep: [0.010, 0.040, 0.072],
            shallow: [0.04, 0.20, 0.22],
            turbidity: 0.10,
            absorb: Some([0.28, 0.075, 0.042]),
            whitecaps: 0.003,
            salinity: 35.0,
            organic: 0.45,
            trails: true,
            radius: 3000.0,
            rocks,
            field,
            ..Default::default()
        },
    }
}

fn coast_env(coast: u8) -> Env {
    match coast {
        // Bright warm morning sun across wet tidal mudflat runnels & estuarine ripples
        0 => Env {
            sun_dir: Vec3::new(0.84, 0.46, 0.28).normalize().into(),
            sun: [4.8, 4.1, 3.2],
            sun_disc: [20.0, 16.0, 11.0],
            sun_visible: 1.0,
            zenith: [0.10, 0.26, 0.58],
            horizon: [0.68, 0.70, 0.72],
            cover: 0.42,
            fog_mode: 2,
            fog: [0.66, 0.68, 0.70],
            fog_a: 0.0014,
            ..Env::default()
        },
        // Rich tropical sun over clear turquoise coral lagoon (balanced so water stays vivid, not washed out)
        1 => Env {
            sun_dir: Vec3::new(0.75, 0.45, 0.48).normalize().into(),
            sun: [5.4, 5.0, 4.4],
            sun_disc: [24.0, 22.0, 17.0],
            sun_visible: 1.0,
            zenith: [0.06, 0.28, 0.74],
            horizon: [0.50, 0.74, 0.92],
            cover: 0.36,
            fog_mode: 2,
            fog: [0.56, 0.76, 0.90],
            fog_a: 0.00055,
            ..Env::default()
        },
        // Crisp late-afternoon sun raking over dark gleaming basalt pebbles & surging surf
        _ => Env {
            sun_dir: Vec3::new(0.82, 0.48, 0.31).normalize().into(),
            sun: [5.2, 4.5, 3.6],
            sun_disc: [22.0, 18.0, 13.0],
            sun_visible: 1.0,
            zenith: [0.09, 0.24, 0.56],
            horizon: [0.64, 0.66, 0.69],
            cover: 0.40,
            fog_mode: 2,
            fog: [0.62, 0.65, 0.68],
            fog_a: 0.00085,
            ..Env::default()
        },
    }
}

struct ThreeCoasts {
    fixed: Option<u8>,
    active: u8,
    seas: [Sea; 3],
    rocks: [Option<Arc<SeaRocks>>; 3],
    fields: [Option<Arc<SeaField>>; 3],
    rock_stones: [Vec<[f32; 3]>; 3],
    plane_parts: Vec<(PartId, Mat4)>,
    plane_names: Vec<(String, Mat4)>,
    plane_xy: [f32; 2],
    buoy_id: Option<PartId>,
    buoy_xy: [f32; 2],
}

impl Demo for ThreeCoasts {
    fn options(&self) -> Options {
        let mut o = Options { vsync: true, ..Options::default() };
        o.tune.scene_copy = true;
        o.tune.half_res_scene_copy = true;
        o.tune.post = Post { tone_map: ToneMap::Aces, exposure: 0.86, bloom: 0.11, bloom_threshold: 1.15, fxaa: true };
        o
    }

    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default();
        sc.env = Some(coast_env(self.fixed.unwrap_or(0)));

        // Ground textures from `assets/ground/` (diffuse + OpenGL normal pairs)
        let tex_pairs = [
            ("mud", 0),        // img 0, 1
            ("sandflat", 1),   // img 2, 3
            ("coralline", 2),  // img 4, 5
            ("coral_rock", 3), // img 6, 7
            ("gravel", 4),     // img 8, 9
            ("stone", 5),      // img 10, 11
        ];
        for (name, _) in tex_pairs {
            sc.images.push(load_ground(&format!("{name}_diff.jpg")));
            sc.images.push(load_ground(&format!("{name}_nor_gl.jpg")));
        }

        // 1. Tidal Mudflat (갯벌 해안, y = -240)
        sc.parts.push(coast_sheet(
            "mudflat",
            0,
            Y_MUD,
            3.0,
            220,
            220,
            -45.0,
            95.0,
            85.0,
            Material { base: [1.0; 4], roughness: 0.34, image: Some(0), normal_map: Some(1), normal_scale: 1.1, ground: true, ..Default::default() },
            false,
        ));

        // Scattered half-buried weathered tidal rocks on the mudflat flanks for depth & foreground scale
        let mut g0 = Rng::new(11);
        for k in 0..16 {
            let ly = if k < 8 { g0.range(-26.0, -7.0) } else { g0.range(9.0, 32.0) };
            let x = shore_line(0, ly) + g0.range(-3.5, 6.5);
            let r = g0.range(0.55, 1.45);
            let z = coast_height(0, x, ly) + r * g0.range(-0.18, 0.12);
            self.rock_stones[0].push([x, Y_MUD + ly, r]);
            let mat = Material { base: [0.46, 0.45, 0.43, 1.0], roughness: 0.42, image: Some(10), normal_map: Some(11), normal_scale: 1.15, ..Default::default() };
            sc.parts.push(boulder_mesh(k as f32 + 120.0, x, Y_MUD + ly, z, r, 0.56, 1.1, mat));
        }

        // 2. Coral-Sand Coast (산호사 해안, y = 0)
        sc.parts.push(coast_sheet(
            "coral_sand",
            1,
            Y_CORAL,
            3.0,
            240,
            240,
            -50.0,
            100.0,
            90.0,
            Material { base: [1.0; 4], roughness: 0.72, image: Some(2), normal_map: Some(3), normal_scale: 0.65, ground: true, sand: true, ..Default::default() },
            true,
        ));

        // Coral reef boulders at both flanks and a few peeking near the turquoise waterline
        let mut g1 = Rng::new(31);
        for k in 0..26 {
            let ly = if k < 11 { g1.range(-38.0, -14.0) } else if k < 22 { g1.range(14.0, 38.0) } else { g1.range(-8.0, 10.0) };
            let x = shore_line(1, ly) + if k < 22 { g1.range(-3.0, 11.0) } else { g1.range(1.5, 9.0) };
            let r = if k < 22 { g1.range(1.0, 2.5) } else { g1.range(0.6, 1.35) };
            let z = coast_height(1, x, ly) + r * g1.range(0.05, 0.32);
            self.rock_stones[1].push([x, Y_CORAL + ly, r]);
            let mat = if k % 2 == 0 {
                Material { base: [0.95, 0.90, 0.86, 1.0], roughness: 0.80, image: Some(4), normal_map: Some(5), normal_scale: 1.1, ..Default::default() }
            } else {
                Material { base: [0.95, 0.92, 0.88, 1.0], roughness: 0.85, image: Some(6), normal_map: Some(7), normal_scale: 1.2, ..Default::default() }
            };
            sc.parts.push(boulder_mesh(k as f32 + 1.0, x, Y_CORAL + ly, z, r, 0.68, 0.72, mat));
        }

        // 3. Pebble / Shingle Coast (몽돌 해안, y = +240)
        sc.parts.push(coast_sheet(
            "pebble_base",
            2,
            Y_PEBBLE,
            0.85,
            240,
            240,
            -48.0,
            95.0,
            90.0,
            Material { base: [1.0; 4], roughness: 0.62, image: Some(8), normal_map: Some(9), normal_scale: 1.05, ground: true, ..Default::default() },
            false,
        ));

        // 5,200 fine smooth rounded dark basalt pebbles bedded densely along the close-up swash zone (with `stone` normal grain)
        let (pv, pi) = pebble_mesh(8, 14);
        let mut gp = Rng::new(707);
        let mut pmats = Vec::with_capacity(5200);
        let mut pcols = Vec::with_capacity(5200);
        for _ in 0..5200 {
            let ly = gp.range(-24.0, 24.0);
            let x = shore_line(2, ly) + gp.range(-8.5, 4.5);
            let z = coast_height(2, x, ly);
            let s = gp.range(0.032, 0.095);
            let yaw = gp.range(0.0, std::f32::consts::TAU);
            let pitch = gp.range(-0.18, 0.18);
            let roll = gp.range(-0.18, 0.18);
            pmats.push(Mat4::from_scale_rotation_translation(
                Vec3::new(s * gp.range(0.9, 1.35), s * gp.range(0.85, 1.2), s * gp.range(0.55, 0.82)),
                Quat::from_rotation_z(yaw) * Quat::from_rotation_x(pitch) * Quat::from_rotation_y(roll),
                Vec3::new(x, Y_PEBBLE + ly, z + s * 0.03),
            ));
            let shade = gp.range(0.08, 0.25);
            let warm = gp.range(-0.028, 0.024);
            pcols.push([shade + warm, shade + warm * 0.35, shade - warm * 0.45]);
        }
        let mut pebbles = Part::new(
            "pebbles",
            pv,
            pi,
            Material { base: [1.0; 4], roughness: 0.30, image: Some(10), normal_map: Some(11), normal_scale: 0.72, ..Default::default() },
            pmats,
        );
        pebbles.icol = Some(pcols);
        sc.parts.push(pebbles);

        // Dark weathered basalt headland boulders at the edges of the pebble cove (matching the 몽돌 stones)
        let mut g2 = Rng::new(99);
        for k in 0..22 {
            let ly = if k < 11 { g2.range(-36.0, -14.0) } else { g2.range(14.0, 36.0) };
            let x = shore_line(2, ly) + g2.range(-3.0, 8.0);
            let r = g2.range(1.1, 2.7);
            let z = coast_height(2, x, ly) + r * g2.range(0.0, 0.35);
            self.rock_stones[2].push([x, Y_PEBBLE + ly, r]);
            let mat = Material { base: [0.46, 0.47, 0.50, 1.0], roughness: 0.55, image: Some(10), normal_map: Some(11), normal_scale: 1.4, ..Default::default() };
            sc.parts.push(boulder_mesh(k as f32 + 50.0, x, Y_PEBBLE + ly, z, r, 0.72, 1.35, mat));
        }

        // Moored DHC-2 bush floatplane floating in the crystal-clear turquoise coral lagoon (rides real `Sea` waves!)
        let px = shore_line(1, 5.5) + 14.5;
        let py = Y_CORAL + 5.5;
        self.plane_xy = [px, py];
        self.buoy_xy = [px + PLANE_YAW.cos() * 4.8, py + PLANE_YAW.sin() * 4.8];
        let plane_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/dusk_hangar/seaplane/bush_seaplane.gltf");
        if let Ok(model) = trilit::gltf::load(&plane_path) {
            let range = model.add_to(&mut sc, Mat4::IDENTITY);
            for pi in range {
                let base = sc.parts[pi].instances.first().copied().unwrap_or(Mat4::IDENTITY);
                self.plane_names.push((sc.parts[pi].name.clone(), base));
                sc.parts[pi].instances = vec![Mat4::from_scale_rotation_translation(
                    Vec3::ONE,
                    Quat::from_rotation_z(PLANE_YAW),
                    Vec3::new(px, py, PLANE_DRAFT),
                ) * base];
            }
        }
        // Small orange mooring buoy bobbing ahead of the floatplane bow
        let (bv, bi) = sphere(10);
        sc.parts.push(Part::new(
            "mooring_buoy",
            bv,
            bi,
            Material { base: [0.95, 0.28, 0.08, 1.0], roughness: 0.35, ..Default::default() },
            vec![Mat4::from_scale_rotation_translation(Vec3::splat(0.28), Quat::IDENTITY, Vec3::new(self.buoy_xy[0], self.buoy_xy[1], 0.0))],
        ));

        // Prebuild per-coast `SeaRocks` & shallow-water `SeaField` depth limits
        let centers = [Y_MUD, Y_CORAL, Y_PEBBLE];
        for c in 0..3usize {
            let yc = centers[c];
            let stones = self.rock_stones[c].clone();
            let rocks = SeaRocks::from_ground([-30.0, yc - 55.0], 1.0, 90, 110, 0.0, 0.45, |x, y| {
                let mut h = coast_height(c as u8, x, y - yc);
                for s in &stones {
                    let d = (x - s[0]).hypot(y - s[1]);
                    if d < s[2] * 1.3 {
                        h = h.max((s[2] - d).max(0.0) * 1.8);
                    }
                }
                h
            });
            let (cols, rows, ox, oy, cell) = (75u32, 95u32, -45.0f32, yc - 90.0, 2.0f32);
            let limit = (0..cols * rows)
                .map(|q| (-0.6 * coast_height(c as u8, ox + (q % cols) as f32 * cell, oy + (q / cols) as f32 * cell - yc)).max(0.18))
                .collect();
            let field = SeaField { origin: [ox, oy], cell, cols, rows, height: vec![1.0; (cols * rows) as usize], limit };
            self.rocks[c] = Some(Arc::new(rocks));
            self.fields[c] = Some(Arc::new(field));
            self.seas[c] = coast_sea(c as u8, self.rocks[c].clone(), self.fields[c].clone());
        }

        sc
    }

    fn setup(&mut self, r: &mut Renderer) {
        for (name, base) in &self.plane_names {
            if let Some(id) = r.part(name) {
                self.plane_parts.push((id, *base));
            }
        }
        self.buoy_id = r.part("mooring_buoy");
        r.set_clouds(Some(&coastal_clouds()));
        r.set_scene_copy(true);
        r.set_wetness_level(Some(0.0));
        r.set_water_ssr(12);
    }

    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        let coast = self.fixed.unwrap_or(((t / TURN_S).floor() as u32 % 3) as u8);
        let lt = if self.fixed.is_some() { t } else { t % TURN_S };

        if coast != self.active {
            self.active = coast;
            r.set_lighting(&coast_env(coast));
            let label = match coast {
                0 => "갯벌 해안 (Tidal Mudflat)",
                1 => "산호사 해안 (Coral-Sand Beach)",
                _ => "몽돌 해안 (Pebble Beach)",
            };
            println!("[{t:5.1}s] coast -> {label}");
        }

        r.water = [t, -4.2, 1.4];
        coast_waves(coast, t as f64, &mut self.seas[coast as usize].waves);
        r.set_sea(Some(&self.seas[coast as usize]));

        // Bob & pitch the moored bush floatplane and mooring buoy directly on the rendered lagoon waves
        if coast == 1 {
            let sea = &self.seas[1];
            let [px, py] = self.plane_xy;
            let fwd = Vec3::new(PLANE_YAW.cos(), PLANE_YAW.sin(), 0.0);
            let right = Vec3::new(PLANE_YAW.sin(), -PLANE_YAW.cos(), 0.0);
            let h_c = sea.height(px, py);
            let h_f = sea.height(px + fwd.x * 2.2, py + fwd.y * 2.2);
            let h_r = sea.height(px + right.x * 1.6, py + right.y * 1.6);
            let pitch = -((h_f - h_c) / 2.2).atan() * 0.72 + 0.014; // slight bow-up resting attitude
            let roll = ((h_r - h_c) / 1.6).atan() * 0.72;
            let rot = Quat::from_rotation_z(PLANE_YAW) * Quat::from_rotation_y(pitch) * Quat::from_rotation_x(roll);
            let xform = Mat4::from_scale_rotation_translation(Vec3::ONE, rot, Vec3::new(px, py, h_c + PLANE_DRAFT));
            for &(id, base) in &self.plane_parts {
                r.update_instances(id, 0, &[xform * base]);
            }
            if let Some(bid) = self.buoy_id {
                let [bx, by] = self.buoy_xy;
                let bh = sea.height(bx, by);
                r.update_instances(bid, 0, &[Mat4::from_scale_rotation_translation(Vec3::splat(0.28), Quat::IDENTITY, Vec3::new(bx, by, bh + 0.02))]);
            }
        }

        // Close-up camera calmly drifting 10 s along each swash zone (1.2 m/s)
        let p = (lt / TURN_S).clamp(0.0, 1.0);
        let ly = -6.0 + p * 12.0;
        let yc = [Y_MUD, Y_CORAL, Y_PEBBLE][coast as usize];
        match coast {
            // Tidal mudflat: low gliding skim showing glossy mud runnels & estuarine ripples
            0 => {
                let sx = shore_line(0, ly + 4.0);
                camera(r, Vec3::new(sx - 4.2, yc + ly - 5.2, 1.95), Vec3::new(sx + 4.5, yc + ly + 5.8, -0.08), 54.0)
            }
            // Coral-sand beach: tight swash-zone glide over white sand & clear turquoise reef water
            1 => {
                let sx = shore_line(1, ly + 4.0);
                camera(r, Vec3::new(sx - 4.2, yc + ly - 5.4, 2.25), Vec3::new(sx + 7.0, yc + ly + 6.4, -0.10), 56.0)
            }
            // Pebble beach: dramatic close pass over wet dark basalt pebbles & whitewater backwash
            _ => {
                let sx = shore_line(2, ly + 3.5);
                camera(r, Vec3::new(sx - 3.2, yc + ly - 4.2, 1.55), Vec3::new(sx + 3.6, yc + ly + 4.6, 0.02), 52.0)
            }
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let fixed = match std::env::args().skip_while(|a| a != "--coast").nth(1).as_deref() {
        Some("mud") => Some(0),
        Some("coral") => Some(1),
        Some("pebble") => Some(2),
        _ => None,
    };
    let app = ThreeCoasts {
        fixed,
        active: u8::MAX,
        seas: [Sea::default(), Sea::default(), Sea::default()],
        rocks: [None, None, None],
        fields: [None, None, None],
        rock_stones: [vec![], vec![], vec![]],
        plane_parts: vec![],
        plane_names: vec![],
        plane_xy: [0.0; 2],
        buoy_id: None,
        buoy_xy: [0.0; 2],
    };
    run("trilit: three coasts (mudflat / coral / pebble)", app)
}
