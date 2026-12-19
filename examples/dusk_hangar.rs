//! Showcase & 3-segment reproducible benchmark:
//! "Dusk Lakeside Hangar & Pier" (황혼의 호숫가 격납고 & 부두)
//!
//! Combines every major 3lit feature in a magic-hour scene with fixed-seed PRNG
//! and fixed timestep (`dt = 1.0 / 60.0`):
//! - Segment A (0–6 s, frames 0..360): high-altitude overview (shadows, 2,400 trees, clusters)
//! - Segment B (6–13 s, frames 360..780): low FPV skim over the lake through pier lamps & spotlights
//! - Segment C (13–18 s, frames 780..1080): hangar close-up through fountain spray, exhaust smoke & skinned windsocks
//!
//! Examples:
//!   cargo run --release --example dusk_hangar
//!   cargo run --release --example dusk_hangar -- --bench-segments --size 1280x720
//!   cargo run --release --example dusk_hangar -- --bench-segments --save-segments /tmp/dusk
//!   cargo run --release --example dusk_hangar -- --shot out.png --frame 560
//!
//! Feature toggles for A/B comparison:
//!   --no-clusters   --no-ibl   --no-post   --no-bloom   --no-fxaa   --no-skin   --no-sort   --msaa
#[allow(dead_code)]
mod common;
use common::*;
use glam::{Mat4, Quat, Vec3};
use trilit::overlay::{Draw, Frame, TexId, TexWrite, Vertex as OvVertex};
use trilit::particles::{Forces, Look, ParticlesId, Spawn};
use trilit::render::{Options, Post, Renderer, ToneMap, View, NPASS, PASSES};
use trilit::scene::{Env, Image, Light, Material, Part, Scene, Spot, Vertex};
use trilit::skin::{pack_skin_ext, Channel, ChannelPath, Clip, Interp, JointNode, Skin};
use trilit::world::PartId;

const DT: f32 = 1.0 / 60.0;
const SEG_A_END: u32 = 360;
const SEG_B_END: u32 = 780;
const TOTAL_FRAMES: u32 = 1080;
const HUD_N: usize = 120;

#[derive(Clone)]
struct Cfg {
    clusters: bool,
    ibl: bool,
    post: bool,
    bloom: bool,
    fxaa: bool,
    skin: bool,
    sort: bool,
    msaa: bool,
    bench_segments: bool,
    size: (u32, u32),
    shot: Option<std::path::PathBuf>,
    frame: u32,
    save_prefix: Option<String>,
}

fn parse_cfg() -> Cfg {
    let mut c = Cfg {
        clusters: true,
        ibl: true,
        post: true,
        bloom: true,
        fxaa: true,
        skin: true,
        sort: true,
        msaa: false,
        bench_segments: false,
        size: (1280, 720),
        shot: None,
        frame: 560,
        save_prefix: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        match k.as_str() {
            "--no-clusters" => c.clusters = false,
            "--no-ibl" => c.ibl = false,
            "--no-post" => c.post = false,
            "--no-bloom" => c.bloom = false,
            "--no-fxaa" => c.fxaa = false,
            "--no-skin" => c.skin = false,
            "--no-sort" => c.sort = false,
            "--msaa" => c.msaa = true,
            "--bench-segments" => c.bench_segments = true,
            "--save-segments" => c.save_prefix = it.next(),
            "--frame" => c.frame = it.next().and_then(|v| v.parse().ok()).unwrap_or(c.frame),
            "--shot" => c.shot = it.next().map(std::path::PathBuf::from),
            "--size" => {
                if let Some((w, h)) = it.next().and_then(|v| {
                    v.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
                }) {
                    c.size = (w, h);
                }
            }
            "--bench" | "--frames" => { let _ = it.next(); }
            _ => {}
        }
    }
    c
}

/// Corrugated metal tangent-space normal map (64x64 linear).
fn corrugated_normal_img() -> Image {
    let n = 64u32;
    let mut rgba = Vec::with_capacity((n * n * 4) as usize);
    for y in 0..n {
        for x in 0..n {
            let rib = (x as f32 / n as f32) * std::f32::consts::TAU * 8.0;
            let nx = (rib.cos() * 0.55).clamp(-1.0, 1.0);
            let ny = (((y as f32 / n as f32) * std::f32::consts::TAU * 2.0).cos() * 0.08).clamp(-1.0, 1.0);
            let nz = (1.0 - nx * nx - ny * ny).max(0.05).sqrt();
            rgba.extend_from_slice(&[
                ((nx * 0.5 + 0.5) * 255.0) as u8,
                ((ny * 0.5 + 0.5) * 255.0) as u8,
                ((nz * 0.5 + 0.5) * 255.0) as u8,
                255,
            ]);
        }
    }
    Image { w: n, h: n, rgba }
}

/// Corrugated metal ORM (R = AO in valleys, G = roughness variation, B = brushed metal).
fn metal_orm_img() -> Image {
    let n = 64u32;
    let mut rgba = Vec::with_capacity((n * n * 4) as usize);
    for y in 0..n {
        for x in 0..n {
            let rib = ((x as f32 / n as f32) * std::f32::consts::TAU * 8.0).sin() * 0.5 + 0.5;
            let seam = (y % 32 == 0) as u8;
            let ao = if seam != 0 { 95 } else { (150.0 + rib * 105.0) as u8 };
            let rough = (75.0 + (1.0 - rib) * 65.0 + (y % 7) as f32 * 4.0).min(240.0) as u8;
            let metal = if seam != 0 { 160 } else { 235 };
            rgba.extend_from_slice(&[ao, rough, metal, 255]);
        }
    }
    Image { w: n, h: n, rgba }
}

/// Weathered wooden pier plank normal map.
fn plank_normal_img() -> Image {
    let n = 64u32;
    let mut rgba = Vec::with_capacity((n * n * 4) as usize);
    for y in 0..n {
        for x in 0..n {
            let seam = if y % 8 == 0 { 1.0_f32 } else { 0.0_f32 };
            let grain = ((x as f32 * 0.35 + (y as f32 * 0.9).sin() * 1.5).sin() * 0.14).clamp(-1.0, 1.0);
            let ny = if seam > 0.5 { -0.7 } else { grain * 0.4 };
            let nx = grain * 0.25;
            let nz = (1.0 - nx * nx - ny * ny).max(0.1).sqrt();
            rgba.extend_from_slice(&[
                ((nx * 0.5 + 0.5) * 255.0) as u8,
                ((ny * 0.5 + 0.5) * 255.0) as u8,
                ((nz * 0.5 + 0.5) * 255.0) as u8,
                255,
            ]);
        }
    }
    Image { w: n, h: n, rgba }
}

fn asset_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/dusk_hangar")
}

/// Load a CC0 PBR texture from `assets/dusk_hangar/`, falling back to a procedural texture if missing.
fn load_img_or(rel: &str, fallback: fn() -> Image) -> Image {
    let p = asset_dir().join(rel);
    if let Ok(im) = image::open(&p) {
        let rgba = im.to_rgba8();
        let (w, h) = rgba.dimensions();
        return Image { w, h, rgba: rgba.into_raw() };
    }
    eprintln!("note: missing {}, using procedural fallback", p.display());
    fallback()
}

/// Load a CC0 glTF model from `assets/dusk_hangar/` and instance it across `instances`.
fn add_gltf_instanced(sc: &mut Scene, rel: &str, instances: Vec<Mat4>) {
    let p = asset_dir().join(rel);
    match trilit::gltf::load(&p) {
        Ok(model) => {
            let range = model.add_to(sc, Mat4::IDENTITY);
            for pi in range {
                // Preserve glTF node/axis conversion matrix (Y-up -> ENU Z-up) stored by `add_to`.
                let base = sc.parts[pi].instances.first().copied().unwrap_or(Mat4::IDENTITY);
                sc.parts[pi].instances = instances.iter().map(|m| *m * base).collect();
            }
        }
        Err(e) => eprintln!("note: skipped glTF {} ({e})", p.display()),
    }
}

/// Subtle dark hangar trim emissive map (thin amber strip, leaves corrugated metal dark).
fn hangar_emissive_img() -> Image {
    let n = 64u32;
    let mut rgba = Vec::with_capacity((n * n * 4) as usize);
    for y in 0..n {
        for _x in 0..n {
            if y == 31 || y == 32 {
                rgba.extend_from_slice(&[255, 175, 80, 255]);
            } else {
                rgba.extend_from_slice(&[0, 0, 0, 255]);
            }
        }
    }
    Image { w: n, h: n, rgba }
}

/// Smooth terrain height around the lakeside hangar bay (z < 0 is lake floor).
fn terrain_height(x: f32, y: f32) -> f32 {
    // Flat hangar apron around x in [-26, 26], y in [10, 56]
    let apron_x = (x.abs() - 22.0).max(0.0);
    let apron_y = if y < 12.0 { 12.0 - y } else if y > 54.0 { y - 54.0 } else { 0.0 };
    let apron_d = apron_x.hypot(apron_y);
    let shore_y = 6.0 + (x * 0.032).sin() * 6.5 + (x * 0.071).cos() * 2.5;
    let hills = ((x * 0.018).sin() * (y * 0.016).cos() * 14.0
        + (x * 0.041 + 1.3).cos() * (y * 0.037).sin() * 5.0).max(0.0);
    // Keep front bay open to the lake (south, y < shore_y)
    let raw = if y < shore_y {
        let depth = (shore_y - y) * 0.22;
        (-depth).max(-4.5)
    } else {
        let rise = (y - shore_y) * 0.14;
        let side_bank = ((x.abs() - 38.0).max(0.0) * 0.16).min(18.0);
        0.4 + rise + hills * ((y - shore_y) / 60.0).clamp(0.0, 1.0) + side_bank * 0.5
    };
    let flat_w = (-apron_d * 0.12).exp();
    raw * (1.0 - flat_w) + 0.4 * flat_w
}

fn terrain_mesh() -> (Vec<Vertex>, Vec<u32>) {
    let n = 120usize;
    let half = 240.0f32;
    let step = (half * 2.0) / n as f32;
    let mut v = Vec::with_capacity((n + 1) * (n + 1));
    let mut idx = Vec::with_capacity(n * n * 6);
    for iy in 0..=n {
        for ix in 0..=n {
            let x = -half + ix as f32 * step;
            let y = -half + iy as f32 * step;
            let z = terrain_height(x, y);
            let hx = terrain_height(x + 1.5, y) - terrain_height(x - 1.5, y);
            let hy = terrain_height(x, y + 1.5) - terrain_height(x, y - 1.5);
            let nrm = Vec3::new(-hx, -hy, 3.0).normalize();
            let col = if z < 0.15 {
                [0.18, 0.15, 0.11, 1.0] // damp shoreline sand/pebbles
            } else if z < 1.2 && x.abs() < 34.0 && y > 6.0 && y < 60.0 {
                [0.24, 0.25, 0.26, 1.0] // hangar tarmac/gravel
            } else {
                let g = ((z * 0.04).clamp(0.0, 1.0)) * 0.08;
                [0.14 + g * 0.4, 0.22 + g * 0.6, 0.10, 1.0] // dusk pine/grass hillside
            };
            v.push(Vertex { pos: [x, y, z], nrm: nrm.into(), uv: [x / 20.0, y / 20.0], col, ext: [0.0; 4] });
        }
    }
    let row = (n + 1) as u32;
    for iy in 0..n as u32 {
        for ix in 0..n as u32 {
            let a = iy * row + ix;
            idx.extend([a, a + 1, a + row + 1, a, a + row + 1, a + row]);
        }
    }
    (v, idx)
}

/// Arched corrugated metal hangar shell centered at origin, open facing -Y (south toward the pier).
fn hangar_roof_mesh() -> (Vec<Vertex>, Vec<u32>) {
    let segs = 18usize;
    let half_w = 10.5f32;
    let half_d = 9.0f32;
    let wall_h = 5.2f32;
    let arch_h = 3.8f32;
    let mut v = Vec::new();
    let mut idx = Vec::new();
    // Arch cross-section extruded along Y (-half_d .. +half_d)
    for iy in 0..=1 {
        let y = if iy == 0 { -half_d } else { half_d };
        for s in 0..=segs {
            let f = s as f32 / segs as f32;
            let ang = f * std::f32::consts::PI;
            let x = ang.cos() * half_w;
            let z = wall_h + ang.sin() * arch_h;
            let nrm = Vec3::new(ang.cos(), 0.0, ang.sin()).normalize();
            v.push(Vertex { pos: [x, y, z], nrm: nrm.into(), uv: [f * 6.0, iy as f32 * 4.0], col: [1.0; 4], ext: [0.0; 4] });
        }
    }
    let r = (segs + 1) as u32;
    for s in 0..segs as u32 {
        idx.extend([s, s + 1, r + s + 1, s, r + s + 1, r + s]);
    }
    (v, idx)
}

/// Alpha-cutout feathery pine bough card texture (128×128 RGBA) for realistic conifer foliage.
fn pine_needle_img() -> Image {
    let n = 128u32;
    let mut rgba = vec![0u8; (n * n * 4) as usize];
    for y in 0..n {
        let v = y as f32 / (n - 1) as f32; // 0 = base (trunk), 1 = tip
        for x in 0..n {
            let u = x as f32 / (n - 1) as f32 - 0.5; // -0.5..0.5
            let ax = u.abs();
            // Tapered branch silhouette with jagged sub-frond lobes
            let lobe = ((v * 24.0 + ax * 14.0).sin() * 0.5 + 0.5) * 0.14
                + ((v * 48.0 - ax * 28.0).sin() * 0.5 + 0.5) * 0.08;
            let width = (1.0 - v * 0.86) * (0.34 + lobe);
            // Individual pine needle stipple along the edge
            let h = ((x * 73856093) ^ (y * 19349663)).wrapping_mul(2654435761) >> 24;
            let jitter = (h as f32 / 255.0 - 0.5) * 0.09;
            let inside = ax < (width + jitter) && v > 0.03 && v < 0.98;
            let stem = ax < 0.025 * (1.0 - v * 0.7) && v < 0.88;
            let i = ((y * n + x) * 4) as usize;
            if stem {
                rgba[i..i + 4].copy_from_slice(&[44, 30, 18, 255]);
            } else if inside {
                let edge = (ax / width.max(0.01)).clamp(0.0, 1.0);
                let shade = 0.58 + 0.42 * v - 0.14 * (1.0 - edge) + (h as f32 / 255.0 - 0.5) * 0.18;
                let r = (24.0 * shade).clamp(8.0, 100.0) as u8;
                let g = (108.0 * shade + 18.0 * edge).clamp(28.0, 195.0) as u8;
                let b = (34.0 * shade).clamp(10.0, 110.0) as u8;
                rgba[i..i + 4].copy_from_slice(&[r, g, b, 255]);
            }
        }
    }
    Image { w: n, h: n, rgba }
}

/// Furrowed dark pine bark texture (64×64 RGBA).
fn pine_bark_img() -> Image {
    let n = 64u32;
    let mut rgba = Vec::with_capacity((n * n * 4) as usize);
    for y in 0..n {
        for x in 0..n {
            let ridge = ((x as f32 * 0.65 + (y as f32 * 0.25).sin() * 1.4).sin() * 0.5 + 0.5) * 0.45
                + ((y as f32 * 0.9).sin() * 0.5 + 0.5) * 0.12;
            let s = 0.55 + ridge;
            rgba.extend_from_slice(&[
                (62.0 * s) as u8,
                (41.0 * s) as u8,
                (28.0 * s) as u8,
                255,
            ]);
        }
    }
    Image { w: n, h: n, rgba }
}

/// Multi-tier organic pine tree: tapered bark trunk + 5 drooping whorls of alpha-cut needle branch cards.
fn pine_tree_mesh() -> (Vec<Vertex>, Vec<u32>, Vec<Vertex>, Vec<u32>) {
    let mut tv = Vec::new();
    let mut ti = Vec::new();
    let mut bv = Vec::new();
    let mut bi = Vec::new();

    // 1. Tapered 7-sided trunk
    let sides = 7usize;
    for s in 0..=2 {
        let f = s as f32 / 2.0;
        let z = f * 8.4;
        let r = 0.30 * (1.0 - f * 0.80);
        for k in 0..sides {
            let a = k as f32 * std::f32::consts::TAU / sides as f32;
            let (ca, sa) = (a.cos(), a.sin());
            tv.push(Vertex { pos: [ca * r, sa * r, z], nrm: [ca, sa, 0.08], uv: [k as f32 / sides as f32 * 2.0, f * 4.0], col: [1.0; 4], ext: [0.0; 4] });
        }
    }
    for s in 0..2u32 {
        for k in 0..sides as u32 {
            let kn = (k + 1) % sides as u32;
            let (a0, a1) = (s * sides as u32 + k, (s + 1) * sides as u32 + k);
            let (b0, b1) = (s * sides as u32 + kn, (s + 1) * sides as u32 + kn);
            ti.extend([a0, b0, b1, a0, b1, a1]);
        }
    }

    // 2. Five drooping radial whorls of alpha-cut pine branch cards + crown spike card
    let tiers = [
        (1.6f32, 3.4f32, 2.25f32, 0.72f32, 7usize, 0.0f32, 0.72f32),
        (2.8,    3.0,    2.05,    0.64,    7,      0.45,   0.80),
        (4.1,    2.55,   1.75,    0.55,    6,      0.20,   0.90),
        (5.4,    2.05,   1.40,    0.44,    6,      0.72,   0.98),
        (6.6,    1.50,   1.05,    0.30,    5,      0.35,   1.08),
        (7.7,    1.05,   0.78,    0.18,    4,      0.62,   1.14),
    ];
    for (z0, len, half_w, droop, count, phase, ao) in tiers {
        for k in 0..count {
            let a = phase + k as f32 * std::f32::consts::TAU / count as f32;
            let dir = Vec3::new(a.cos(), a.sin(), 0.0);
            let side = Vec3::new(-a.sin(), a.cos(), 0.0);
            let tip = dir * len + Vec3::new(0.0, 0.0, z0 - droop);
            let root = dir * 0.14 + Vec3::new(0.0, 0.0, z0);
            let p0 = root - side * (half_w * 0.55);
            let p1 = root + side * (half_w * 0.55);
            let p2 = tip + side * (half_w * 0.42);
            let p3 = tip - side * (half_w * 0.42);
            let n_up = (dir * 0.35 + Vec3::Z).normalize();
            let base = bv.len() as u32;
            bv.push(Vertex { pos: p0.into(), nrm: n_up.into(), uv: [0.0, 0.0], col: [ao * 0.78, ao * 0.80, ao * 0.78, 1.0], ext: [0.0; 4] });
            bv.push(Vertex { pos: p1.into(), nrm: n_up.into(), uv: [1.0, 0.0], col: [ao * 0.78, ao * 0.80, ao * 0.78, 1.0], ext: [0.0; 4] });
            bv.push(Vertex { pos: p2.into(), nrm: n_up.into(), uv: [1.0, 1.0], col: [ao, ao * 1.04, ao * 0.96, 1.0], ext: [0.0; 4] });
            bv.push(Vertex { pos: p3.into(), nrm: n_up.into(), uv: [0.0, 1.0], col: [ao, ao * 1.04, ao * 0.96, 1.0], ext: [0.0; 4] });
            bi.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
    // Crossed upright crown tip cards
    for ang in [0.0f32, std::f32::consts::FRAC_PI_2] {
        let side = Vec3::new(ang.cos(), ang.sin(), 0.0) * 0.58;
        let base = bv.len() as u32;
        let nrm = Vec3::new(-ang.sin(), ang.cos(), 0.25).normalize();
        bv.push(Vertex { pos: (-side + Vec3::new(0.0, 0.0, 7.6)).into(), nrm: nrm.into(), uv: [0.0, 0.0], col: [0.95; 4], ext: [0.0; 4] });
        bv.push(Vertex { pos: ( side + Vec3::new(0.0, 0.0, 7.6)).into(), nrm: nrm.into(), uv: [1.0, 0.0], col: [0.95; 4], ext: [0.0; 4] });
        bv.push(Vertex { pos: ( side + Vec3::new(0.0, 0.0, 9.6)).into(), nrm: nrm.into(), uv: [1.0, 1.0], col: [1.12, 1.15, 1.06, 1.0], ext: [0.0; 4] });
        bv.push(Vertex { pos: (-side + Vec3::new(0.0, 0.0, 9.6)).into(), nrm: nrm.into(), uv: [0.0, 1.0], col: [1.12, 1.15, 1.06, 1.0], ext: [0.0; 4] });
        bi.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (tv, ti, bv, bi)
}

/// 3-bone GPU-skinned windsock swaying along +X in the dusk breeze.
fn skinned_windsock() -> (Vec<Vertex>, Vec<u32>, Skin, Clip) {
    let segs = 9usize;
    let sides = 8usize;
    let mut v = Vec::new();
    let mut idx = Vec::new();
    for s in 0..=segs {
        let f = s as f32 / segs as f32;
        let x = f * 2.8;
        let r = 0.42 * (1.0 - 0.55 * f);
        let (j0, j1, w1) = if f < 0.5 { (0u16, 1u16, f * 2.0) } else { (1u16, 2u16, (f - 0.5) * 2.0) };
        let ext = pack_skin_ext([j0, j1, 0, 0], [1.0 - w1, w1, 0.0, 0.0]);
        let stripe = if (s / 2) % 2 == 0 { [0.95, 0.28, 0.08, 1.0] } else { [0.96, 0.94, 0.90, 1.0] };
        for k in 0..sides {
            let a = k as f32 * std::f32::consts::TAU / sides as f32;
            let (ca, sa) = (a.cos(), a.sin());
            v.push(Vertex { pos: [x, ca * r, sa * r], nrm: [0.0, ca, sa], uv: [f, k as f32 / sides as f32], col: stripe, ext });
        }
        if s < segs {
            let b0 = (s * sides) as u32;
            let b1 = ((s + 1) * sides) as u32;
            for k in 0..sides as u32 {
                let kn = (k + 1) % sides as u32;
                idx.extend([b0 + k, b0 + kn, b1 + kn, b0 + k, b1 + kn, b1 + k]);
            }
        }
    }
    let skin = Skin {
        joints: vec![0, 1, 2],
        inverse_bind: vec![
            Mat4::IDENTITY,
            Mat4::from_translation(Vec3::new(-0.9, 0.0, 0.0)),
            Mat4::from_translation(Vec3::new(-1.8, 0.0, 0.0)),
        ],
        nodes: vec![
            JointNode::default(),
            JointNode { parent: Some(0), translation: [0.9, 0.0, 0.0], ..Default::default() },
            JointNode { parent: Some(1), translation: [0.9, 0.0, 0.0], ..Default::default() },
        ],
        mesh_node: None,
    };
    let q_u = Quat::from_rotation_y(-0.22) * Quat::from_rotation_z(0.18);
    let q_d = Quat::from_rotation_y(0.28) * Quat::from_rotation_z(-0.22);
    let clip = Clip {
        name: "flutter".into(),
        duration: 2.0,
        channels: vec![
            Channel {
                node: 1, path: ChannelPath::Rotation, interp: Interp::Linear,
                times: vec![0.0, 0.5, 1.0, 1.5, 2.0],
                values: [0.0, 0.0, 0.0, 1.0, q_u.x, q_u.y, q_u.z, q_u.w, 0.0, 0.0, 0.0, 1.0, q_d.x, q_d.y, q_d.z, q_d.w, 0.0, 0.0, 0.0, 1.0].to_vec(),
            },
            Channel {
                node: 2, path: ChannelPath::Rotation, interp: Interp::Linear,
                times: vec![0.0, 0.5, 1.0, 1.5, 2.0],
                values: [0.0, 0.0, 0.0, 1.0, q_d.x, q_d.y, q_d.z, q_d.w, 0.0, 0.0, 0.0, 1.0, q_u.x, q_u.y, q_u.z, q_u.w, 0.0, 0.0, 0.0, 1.0].to_vec(),
            },
        ],
    };
    (v, idx, skin, clip)
}

fn magic_hour_env() -> Env {
    Env {
        sun_dir: Vec3::new(-0.78, 0.56, 0.14).normalize().into(),
        sun: [2.4, 1.15, 0.52],
        hemi_sky: [0.055, 0.085, 0.22],
        hemi_ground: [0.015, 0.014, 0.022],
        shadow: true,
        shadow_half: 20.0,
        shadow_half2: 80.0,
        shadow_half3: 240.0,
        shadow_size: 2048,
        zenith: [0.008, 0.022, 0.085],
        horizon: [0.46, 0.14, 0.07],
        sun_disc: [14.0, 5.2, 1.4],
        sun_visible: 1.0,
        fog_mode: 2,
        fog: [0.032, 0.030, 0.062],
        fog_a: 0.0028,
        ..Env::default()
    }
}

/// Deterministic 3-segment camera trajectory (18 s loop at fixed dt = 1/60 s).
fn camera_at(frame: u32) -> (Vec3, Vec3, f32, u8) {
    let k = frame % TOTAL_FRAMES;
    if k < SEG_A_END {
        // Segment A (0..6 s): high-altitude overview of lake, hangar, pier & forest
        let u = k as f32 / SEG_A_END as f32;
        let a = -2.25 + u * 1.15;
        let eye = Vec3::new(a.cos() * 92.0, a.sin() * 82.0 + 6.0, 54.0 - u * 14.0);
        (eye, Vec3::new(0.0, 12.0, 2.0), 50.0, 0)
    } else if k < SEG_B_END {
        // Segment B (6..13 s): low FPV skim at 3 m over the water alongside pier lamps & spotlights
        let u = (k - SEG_A_END) as f32 / (SEG_B_END - SEG_A_END) as f32;
        let s = u * u * (3.0 - 2.0 * u);
        let eye = Vec3::new(-11.5 + (s * 2.2).sin() * 3.8, -50.0 + s * 52.0, 3.2 + (u * 3.14).sin() * 1.0);
        let at = Vec3::new(0.8, eye.y + 20.0, 2.6);
        (eye, at, 58.0, 1)
    } else {
        // Segment C (13..18 s): oblique hangar close-up framing arch, seaplane, fountain spray, smoke & windsocks
        let u = (k - SEG_B_END) as f32 / (TOTAL_FRAMES - SEG_B_END) as f32;
        let s = u * u * (3.0 - 2.0 * u);
        let eye = Vec3::new(-16.5 + s * 28.0, 4.0 + s * 2.5, 4.8 + (u * 3.14).sin() * 1.4);
        let at = Vec3::new(0.0, 22.0, 3.8);
        (eye, at, 54.0, 2)
    }
}

struct DuskHangar {
    cfg: Cfg,
    frame_k: u32,
    skin: Option<Skin>,
    clip: Option<Clip>,
    joints: Vec<Mat4>,
    socks: Option<PartId>,
    marks: Option<PartId>,
    lights: Vec<Light>,
    mark_mats: Vec<Mat4>,
    spray: Option<ParticlesId>,
    smoke: Option<ParticlesId>,
    // Live window FPS HUD
    hud_ms: [f32; HUD_N],
    hud_k: usize,
    hud_last: Option<std::time::Instant>,
    hud_verts: Vec<OvVertex>,
    hud_idx: Vec<u32>,
    hud_tex: bool,
    fps_acc: f32,
    fps_n: u32,
}

impl DuskHangar {
    fn new(cfg: Cfg) -> Self {
        Self {
            cfg, frame_k: 0, skin: None, clip: None, joints: Vec::new(),
            socks: None, marks: None, lights: Vec::new(), mark_mats: Vec::new(),
            spray: None, smoke: None,
            hud_ms: [0.0; HUD_N], hud_k: 0, hud_last: None,
            hud_verts: Vec::new(), hud_idx: Vec::new(), hud_tex: false,
            fps_acc: 0.0, fps_n: 0,
        }
    }

    fn rect(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, c: [u8; 4]) {
        let b = self.hud_verts.len() as u32;
        for (x, y) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)] {
            self.hud_verts.push(OvVertex { pos: [x, y], uv: [0.5, 0.5], color: c });
        }
        self.hud_idx.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
    }
}

impl Demo for DuskHangar {
    fn options(&self) -> Options {
        let mut opt = Options::default();
        opt.tune.light_clusters = self.cfg.clusters;
        opt.tune.ibl = self.cfg.ibl;
        opt.tune.skinning = self.cfg.skin;
        opt.tune.particle_sort = self.cfg.sort;
        opt.tune.scene_copy = true;
        if self.cfg.msaa { opt.tune.msaa = Some(true); }
        if self.cfg.post {
            opt.tune.post = Post {
                tone_map: ToneMap::Agx,
                exposure: 1.0,
                bloom: if self.cfg.bloom { 0.24 } else { 0.0 },
                bloom_threshold: 0.95,
                fxaa: self.cfg.fxaa,
            };
        }
        opt
    }

    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default();
        sc.env = Some(magic_hour_env());
        // CC0 1k PBR textures from Poly Haven (assets/dusk_hangar/ASSETS.md)
        sc.images.push(load_img_or("textures/corrugated_iron_02/nor_gl.jpg", corrugated_normal_img));  // 0
        sc.images.push(load_img_or("textures/corrugated_iron_02/arm.jpg", metal_orm_img));             // 1
        sc.images.push(load_img_or("textures/brown_planks_05/nor_gl.jpg", plank_normal_img));          // 2
        sc.images.push(hangar_emissive_img());                                                         // 3
        sc.images.push(load_img_or("textures/corrugated_iron_02/diffuse.jpg", || Image { w: 1, h: 1, rgba: vec![160, 170, 180, 255] })); // 4
        sc.images.push(load_img_or("textures/brown_planks_05/diffuse.jpg", || Image { w: 1, h: 1, rgba: vec![110, 82, 58, 255] }));      // 5
        sc.images.push(load_img_or("textures/brown_planks_05/arm.jpg", metal_orm_img));                                                  // 6
        sc.images.push(load_img_or("textures/asphalt_02/diffuse.jpg", || Image { w: 1, h: 1, rgba: vec![72, 74, 78, 255] }));            // 7
        sc.images.push(load_img_or("textures/asphalt_02/nor_gl.jpg", plank_normal_img));                                                 // 8
        sc.images.push(load_img_or("textures/asphalt_02/arm.jpg", metal_orm_img));                                                       // 9
        sc.images.push(pine_needle_img());                                                                                               // 10
        sc.images.push(pine_bark_img());                                                                                                 // 11

        // 1. Expansive lake water (mode 5)
        let wv = vec![
            Vertex { pos: [-320.0, -320.0, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.0, 0.0], col: [4.5, 0.0, 0.0, 0.0], ext: [0.0; 4] },
            Vertex { pos: [ 320.0, -320.0, 0.0], nrm: [0.0, 0.0, 1.0], uv: [1.0, 0.0], col: [4.5, 0.0, 0.0, 0.0], ext: [0.0; 4] },
            Vertex { pos: [ 320.0,  320.0, 0.0], nrm: [0.0, 0.0, 1.0], uv: [1.0, 1.0], col: [4.5, 0.0, 0.0, 0.0], ext: [0.0; 4] },
            Vertex { pos: [-320.0,  320.0, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.0, 1.0], col: [4.5, 0.0, 0.0, 0.0], ext: [0.0; 4] },
        ];
        let mut wmat = Material { base: [0.02, 0.055, 0.095, 1.0], mode: 5, blend: true, ..Default::default() };
        wmat.swap = [1.0, 0.0];
        wmat.imp = [0.04, 0.10, 0.14, 0.3];
        sc.parts.push(Part::new("lake", wv, vec![0, 1, 2, 0, 2, 3], wmat, vec![Mat4::IDENTITY]));

        // 2. Terrain shoreline & surrounding hills
        let (tv, ti) = terrain_mesh();
        sc.parts.push(Part::new("terrain", tv, ti, Material { base: [1.0; 4], ..Default::default() }, vec![Mat4::IDENTITY]));

        let (cv, ci) = cube();
        let (sv, si) = sphere(14);

        // 3. Wooden pier & pilings jutting out over the lake (y = -34 .. +12) — CC0 brown_planks_05 PBR
        let mut pier = vec![Mat4::from_scale_rotation_translation(Vec3::new(7.2, 46.0, 0.45), Quat::IDENTITY, Vec3::new(0.0, -11.0, 0.72))];
        for k in 0..10 {
            let y = -32.0 + k as f32 * 4.6;
            for x in [-3.1f32, 3.1] {
                pier.push(Mat4::from_scale_rotation_translation(Vec3::new(0.45, 0.45, 3.6), Quat::IDENTITY, Vec3::new(x, y, -1.0)));
            }
        }
        sc.parts.push(Part::new(
            "pier", cv.clone(), ci.clone(),
            Material { base: [0.85, 0.78, 0.72, 1.0], image: Some(5), roughness: 1.0, normal_map: Some(2), normal_scale: 1.0, mr_map: Some(6), ao_map: Some(6), ao_strength: 0.9, pbr_uv: [0.0, 0.0, 2.5, 10.0], ..Default::default() },
            pier,
        ));

        // 3b. Hangar tarmac apron pad — CC0 asphalt_02 PBR
        sc.parts.push(Part::new(
            "apron", cv.clone(), ci.clone(),
            Material { base: [0.82, 0.84, 0.88, 1.0], image: Some(7), roughness: 1.0, normal_map: Some(8), normal_scale: 0.9, mr_map: Some(9), ao_map: Some(9), ao_strength: 0.85, pbr_uv: [0.0, 0.0, 6.0, 6.0], ..Default::default() },
            vec![Mat4::from_scale_rotation_translation(Vec3::new(34.0, 28.0, 0.16), Quat::IDENTITY, Vec3::new(0.0, 26.0, 0.34))],
        ));

        // 4. Metal lakeside hangar — CC0 corrugated_iron_02 PBR
        let (rv, ri) = hangar_roof_mesh();
        let metal_wall_mat = Material {
            base: [0.76, 0.80, 0.84, 1.0],
            image: Some(4),
            metal: 0.85, roughness: 0.95,
            normal_map: Some(0), normal_scale: 1.1,
            mr_map: Some(1), ao_map: Some(1), ao_strength: 0.9,
            emissive: [1.3, 0.8, 0.35], emissive_map: Some(3),
            pbr_uv: [0.0, 0.0, 3.0, 2.0],
            double: true,
            ..Default::default()
        };
        sc.parts.push(Part::new("hangar_roof", rv, ri, metal_wall_mat.clone(), vec![Mat4::from_translation(Vec3::new(0.0, 28.0, 0.4))]));
        let walls = vec![
            Mat4::from_scale_rotation_translation(Vec3::new(0.6, 18.0, 5.4), Quat::IDENTITY, Vec3::new(-10.2, 28.0, 3.1)), // left
            Mat4::from_scale_rotation_translation(Vec3::new(0.6, 18.0, 5.4), Quat::IDENTITY, Vec3::new( 10.2, 28.0, 3.1)), // right
            Mat4::from_scale_rotation_translation(Vec3::new(21.0, 0.6, 6.2), Quat::IDENTITY, Vec3::new(0.0, 37.0, 3.5)),   // back
        ];
        sc.parts.push(Part::new("hangar_walls", cv.clone(), ci.clone(), metal_wall_mat, walls));

        // Glowing warm interior beacon & neon roof sign (HDR Bloom showcase)
        sc.parts.push(Part::new(
            "hangar_sign", cv.clone(), ci.clone(),
            Material { base: [1.0, 0.8, 0.4, 1.0], emissive: [8.0, 4.0, 1.2], unlit: true, ..Default::default() },
            vec![
                Mat4::from_scale_rotation_translation(Vec3::new(11.0, 0.25, 0.42), Quat::IDENTITY, Vec3::new(0.0, 19.0, 6.1)),
                Mat4::from_scale_rotation_translation(Vec3::new(0.5, 0.5, 0.5), Quat::IDENTITY, Vec3::new(0.0, 28.0, 9.5)),
            ],
        ));

        // Reflective metallic fuel tanks & seaplane parked at hangar entrance (shows procedural sky IBL)
        sc.parts.push(Part::new(
            "ibl_chrome", sv.clone(), si.clone(),
            Material { base: [0.92, 0.94, 0.97, 1.0], metal: 1.0, roughness: 0.08, ..Default::default() },
            vec![
                Mat4::from_scale_rotation_translation(Vec3::new(1.35, 4.4, 1.15), Quat::IDENTITY, Vec3::new(0.0, 21.5, 2.30)), // fuselage
                Mat4::from_scale_rotation_translation(Vec3::new(0.55, 0.55, 0.55), Quat::IDENTITY, Vec3::new(0.0, 17.0, 2.30)), // nose cone
            ],
        ));
        sc.parts.push(Part::new(
            "plane_parts", cv.clone(), ci.clone(),
            Material { base: [0.78, 0.82, 0.88, 1.0], metal: 0.90, roughness: 0.18, ..Default::default() },
            vec![
                Mat4::from_scale_rotation_translation(Vec3::new(11.6, 1.5, 0.22), Quat::IDENTITY, Vec3::new(0.0, 20.8, 3.45)),  // main wing
                Mat4::from_scale_rotation_translation(Vec3::new(3.8, 0.8, 0.16), Quat::IDENTITY, Vec3::new(0.0, 25.4, 2.75)),   // h-tail
                Mat4::from_scale_rotation_translation(Vec3::new(0.20, 1.5, 2.1), Quat::IDENTITY, Vec3::new(0.0, 25.4, 3.55)),   // v-fin
                Mat4::from_scale_rotation_translation(Vec3::new(0.65, 5.4, 0.52), Quat::IDENTITY, Vec3::new(-2.0, 20.6, 0.85)), // left float
                Mat4::from_scale_rotation_translation(Vec3::new(0.65, 5.4, 0.52), Quat::IDENTITY, Vec3::new( 2.0, 20.6, 0.85)), // right float
                Mat4::from_scale_rotation_translation(Vec3::new(4.2, 0.22, 0.22), Quat::IDENTITY, Vec3::new(0.0, 20.6, 1.15)),  // float crossbar
                Mat4::from_scale_rotation_translation(Vec3::new(0.20, 0.20, 2.2), Quat::IDENTITY, Vec3::new(-2.0, 20.6, 2.25)), // strut L (float->wing)
                Mat4::from_scale_rotation_translation(Vec3::new(0.20, 0.20, 2.2), Quat::IDENTITY, Vec3::new( 2.0, 20.6, 2.25)), // strut R (float->wing)
                Mat4::from_scale_rotation_translation(Vec3::new(0.22, 0.22, 1.3), Quat::IDENTITY, Vec3::new(-0.9, 20.6, 1.70)), // body strut L
                Mat4::from_scale_rotation_translation(Vec3::new(0.22, 0.22, 1.3), Quat::IDENTITY, Vec3::new( 0.9, 20.6, 1.70)), // body strut R
                Mat4::from_scale_rotation_translation(Vec3::new(2.5, 0.10, 0.20), Quat::IDENTITY, Vec3::new(0.0, 16.8, 2.30)),  // prop
            ],
        ));

        // 5. Photorealistic CC0 Poly Haven glTF street lamps & lakeside props
        let mut lamp_inst = Vec::with_capacity(20);
        for k in 0..10 {
            let y = -32.0 + k as f32 * 4.6;
            for x in [-3.35f32, 3.35] {
                lamp_inst.push(Mat4::from_scale_rotation_translation(Vec3::splat(0.95), Quat::IDENTITY, Vec3::new(x, y, 0.92)));
            }
        }
        add_gltf_instanced(&mut sc, "street_lamp_01/street_lamp_01_1k.gltf", lamp_inst);

        // Fuel propane tanks beside the left hangar wall
        add_gltf_instanced(&mut sc, "propane_tank/propane_tank_1k.gltf", vec![
            Mat4::from_scale_rotation_translation(Vec3::splat(2.1), Quat::from_rotation_z(0.4), Vec3::new(-13.2, 20.5, 0.42)),
            Mat4::from_scale_rotation_translation(Vec3::splat(2.1), Quat::from_rotation_z(-0.2), Vec3::new(-13.2, 22.8, 0.42)),
            Mat4::from_scale_rotation_translation(Vec3::splat(1.9), Quat::from_rotation_z(1.1), Vec3::new(-15.0, 21.6, 0.42)),
        ]);

        // Weathered barrels & wooden cargo crates on the apron & pier
        add_gltf_instanced(&mut sc, "Barrel_01/Barrel_01_1k.gltf", vec![
            Mat4::from_scale_rotation_translation(Vec3::splat(1.1), Quat::from_rotation_z(0.3), Vec3::new(8.2, 16.5, 0.42)),
            Mat4::from_scale_rotation_translation(Vec3::splat(1.1), Quat::from_rotation_z(1.7), Vec3::new(9.2, 17.1, 0.42)),
            Mat4::from_scale_rotation_translation(Vec3::splat(1.1), Quat::from_rotation_z(0.8), Vec3::new(8.6, 17.9, 0.42)),
            Mat4::from_scale_rotation_translation(Vec3::splat(1.0), Quat::from_rotation_z(0.5), Vec3::new(-8.3, 17.2, 0.42)),
            Mat4::from_scale_rotation_translation(Vec3::splat(1.0), Quat::from_rotation_z(2.1), Vec3::new(-8.9, 18.4, 0.42)),
            Mat4::from_scale_rotation_translation(Vec3::splat(1.0), Quat::from_rotation_z(0.2), Vec3::new(2.2, 4.0, 0.94)),
        ]);
        add_gltf_instanced(&mut sc, "wooden_crate_01/wooden_crate_01_1k.gltf", vec![
            Mat4::from_scale_rotation_translation(Vec3::splat(1.2), Quat::from_rotation_z(0.2), Vec3::new(-7.6, 20.5, 0.42)),
            Mat4::from_scale_rotation_translation(Vec3::splat(1.1), Quat::from_rotation_z(-0.35), Vec3::new(-7.2, 22.1, 0.42)),
            Mat4::from_scale_rotation_translation(Vec3::splat(1.15), Quat::from_rotation_z(0.1), Vec3::new(7.4, 21.0, 0.42)),
            Mat4::from_scale_rotation_translation(Vec3::splat(1.0), Quat::from_rotation_z(-0.15), Vec3::new(-2.1, -6.0, 0.94)),
            Mat4::from_scale_rotation_translation(Vec3::splat(0.9), Quat::from_rotation_z(0.45), Vec3::new(-1.8, -4.6, 0.94)),
        ]);

        // Mossy rocks pushed outward left/right along the shoreline (keep hangar entrance & pier clear)
        let mut rock_rng = Rng::new(777);
        let mut rock_inst = Vec::with_capacity(18);
        for k in 0..18 {
            let x = if k < 9 { rock_rng.range(-58.0, -24.0) } else { rock_rng.range(24.0, 58.0) };
            let y = 6.0 + (x * 0.032).sin() * 6.5 + (x * 0.071).cos() * 2.5 + rock_rng.range(-2.0, 2.5);
            let z = terrain_height(x, y).max(-0.2);
            let s = rock_rng.range(1.2, 2.8);
            rock_inst.push(Mat4::from_scale_rotation_translation(
                Vec3::new(s, s * rock_rng.range(0.8, 1.2), s * 0.8),
                Quat::from_rotation_z(rock_rng.range(0.0, std::f32::consts::TAU)),
                Vec3::new(x, y, z - 0.15),
            ));
        }
        add_gltf_instanced(&mut sc, "rock_moss_set_01/rock_moss_set_01_1k.gltf", rock_inst);

        // 6. 2,400 instanced alpha-cut pine trees across surrounding hills (deterministic PRNG)
        let (trv, tri, bv, bi) = pine_tree_mesh();
        let mut rng = Rng::new(20261219);
        let mut tree_inst = Vec::with_capacity(2400);
        let mut tree_cols = Vec::with_capacity(2400);
        for _ in 0..2400 {
            let mut x = rng.range(-190.0, 190.0);
            let mut y = rng.range(12.0, 195.0);
            // Keep hangar bay & apron clear
            if x.abs() < 26.0 && y < 56.0 {
                x = if x < 0.0 { x - 28.0 } else { x + 28.0 };
                y += 10.0;
            }
            let z = terrain_height(x, y);
            if z < 0.8 { continue; }
            let sc_h = rng.range(0.95, 2.05);
            let sc_w = rng.range(0.85, 1.40);
            tree_inst.push(Mat4::from_scale_rotation_translation(
                Vec3::new(sc_w, sc_w, sc_h),
                Quat::from_rotation_z(rng.range(0.0, std::f32::consts::TAU)),
                Vec3::new(x, y, z - 0.15),
            ));
            let tint = rng.range(0.82, 1.18);
            tree_cols.push([tint * 0.94, tint * 1.04, tint * 0.90]);
        }
        let mut trunks = Part::new("forest_trunks", trv, tri, Material { base: [1.0; 4], image: Some(11), roughness: 0.0, ..Default::default() }, tree_inst.clone());
        trunks.icol = Some(tree_cols.clone());
        sc.parts.push(trunks);
        let mut trees = Part::new(
            "forest_boughs", bv, bi,
            Material { base: [0.68, 1.0, 0.72, 1.0], image: Some(10), cut: 0.40, double: true, roughness: 0.0, ..Default::default() },
            tree_inst,
        );
        trees.icol = Some(tree_cols);
        sc.parts.push(trees);

        // 7. 3 GPU-skinned windsocks swaying along the pier & apron
        let (wv_s, wi_s, skin, clip) = skinned_windsock();
        let sock_idx = sc.parts.len();
        let sock_inst = vec![
            Mat4::from_translation(Vec3::new(13.5, 18.0, 5.8)),
            Mat4::from_translation(Vec3::new(-13.5, 18.0, 5.8)),
            Mat4::from_translation(Vec3::new(3.6, -28.0, 4.4)),
        ];
        sc.parts.push(Part::new(
            "windsocks", wv_s, wi_s,
            Material { base: [1.0; 4], double: true, ..Default::default() },
            sock_inst,
        ));
        sc.skins.push((sock_idx, skin.clone()));
        self.skin = Some(skin);
        self.clip = Some(clip);

        // 8. Glowing lamp marker bulbs (updated every frame)
        let n_lamps = 100usize;
        let mut marks = Part::new("marks", sv, si, Material { base: [3.6, 3.6, 3.6, 1.0], unlit: true, ..Default::default() }, vec![Mat4::IDENTITY; n_lamps]);
        marks.icol = Some(vec![[1.0, 0.72, 0.35]; n_lamps]);
        sc.parts.push(marks);
        sc
    }

    fn setup(&mut self, r: &mut Renderer) {
        self.socks = r.part("windsocks");
        self.marks = r.part("marks");

        // Pier fountain water spray (refractive + soft + depth collision)
        let spray = r.add_particles(
            4096,
            Look { size: [0.10, 0.24], color: [[0.85, 0.92, 1.0, 0.65], [0.6, 0.72, 0.9, 0.0]], lit: 0.9, soft: 0.35, refract: 0.75, ..Default::default() },
            Forces { accel: [0.0, 0.0, -9.81], wind: [1.2, 0.4, 0.0], drag: 0.3, floor: Some((0.0, 0.0)), ..Default::default() },
        );
        r.set_particle_depth_collision(spray, 0.45);
        self.spray = Some(spray);

        // Hangar exhaust smoke plume (back-to-front GPU bitonic depth sorting)
        let smoke = r.add_particles(
            1024,
            Look { size: [0.8, 3.4], color: [[0.75, 0.48, 0.32, 0.38], [0.20, 0.22, 0.30, 0.0]], lit: 0.75, soft: 0.55, ..Default::default() },
            Forces { accel: [0.0, 0.0, 1.0], wind: [1.8, 0.5, 0.0], drag: 0.55, ..Default::default() },
        );
        r.set_particle_sort(smoke, true);
        self.smoke = Some(smoke);
    }

    fn update(&mut self, r: &mut Renderer, _t_wall: f32) -> View {
        let t = self.frame_k as f32 * DT;
        r.water = [t, 2.8, 1.2];

        // Animate 3-bone GPU-skinned windsocks
        if let (Some(id), Some(sk), Some(cl)) = (self.socks, &self.skin, &self.clip) {
            sk.pose(Some(cl), t, true, &mut self.joints);
            r.update_joints(id, &self.joints);
        }

        // Dynamic lights: 20 warm pier lamps + 76 lakeside/runway guide lights + 4 shadowed rotating spotlights
        self.lights.clear();
        self.mark_mats.clear();
        for k in 0..10 {
            let y = -32.0 + k as f32 * 4.6;
            for x in [-3.4f32, 3.4] {
                let p = Vec3::new(x, y, 4.35);
                self.lights.push(Light { pos: p.into(), color: [1.0, 0.68, 0.30], intensity: 22.0, range: 18.0, spot: None, shadow: false });
                self.mark_mats.push(Mat4::from_scale_rotation_translation(Vec3::splat(0.24), Quat::IDENTITY, p));
            }
        }
        for k in 0..76 {
            let row = k % 2;
            let i = k / 2;
            let x = if row == 0 { -22.0 - (i as f32 * 0.4) } else { 22.0 + (i as f32 * 0.4) };
            let y = -48.0 + i as f32 * 2.8;
            let p = Vec3::new(x, y, 0.9 + (t * 2.0 + k as f32 * 0.5).sin() * 0.12);
            let col = if row == 0 { [0.22, 0.72, 1.0] } else { [1.0, 0.36, 0.18] };
            self.lights.push(Light { pos: p.into(), color: col, intensity: 10.0, range: 12.0, spot: None, shadow: false });
            self.mark_mats.push(Mat4::from_scale_rotation_translation(Vec3::splat(0.16), Quat::IDENTITY, p));
        }
        for s in 0..4 {
            let pos = match s {
                0 => Vec3::new(-9.0, 19.0, 5.2),
                1 => Vec3::new( 9.0, 19.0, 5.2),
                2 => Vec3::new(-3.2, -32.0, 4.6),
                _ => Vec3::new( 3.2, -32.0, 4.6),
            };
            let sweep = (t * 0.55 + s as f32 * 1.4).sin() * 0.48;
            let base_dir = if s < 2 { Vec3::new(sweep.sin(), -1.0, -0.26) } else { Vec3::new(sweep.sin(), 1.0, -0.24) };
            self.lights.push(Light {
                pos: pos.into(),
                color: [1.0, 0.92, 0.78],
                intensity: 340.0,
                range: 75.0,
                spot: Some(Spot { dir: base_dir.normalize().into(), inner: 0.14, outer: 0.30 }),
                shadow: true,
            });
        }
        r.set_lights(&self.lights);
        if let Some(id) = self.marks {
            if !self.mark_mats.is_empty() { r.update_instances(id, 0, &self.mark_mats); }
        }

        // Deterministic fixed-seed particle spawns
        if let Some(sp) = self.spray {
            let mut batch = Vec::with_capacity(16);
            for j in 0..16 {
                let a = (self.frame_k * 13 + j * 37) as f32 * 0.19;
                batch.push(Spawn {
                    pos: [-6.8, 12.0, 1.0],
                    vel: [2.2 + a.cos() * 1.1, a.sin() * 1.4, 6.2 + (a * 1.7).sin() * 0.8],
                    life: 1.6,
                    size: 1.0,
                });
            }
            r.emit_particles(sp, &batch);
        }
        if let Some(sm) = self.smoke {
            if self.frame_k % 2 == 0 {
                let a = self.frame_k as f32 * 0.11;
                r.emit_particles(sm, &[Spawn { pos: [9.8, 22.0, 2.2], vel: [0.9 + a.cos() * 0.25, -0.4, 1.1], life: 4.0, size: 1.0 }]);
            }
        }
        r.advance_particles(DT);

        let now = std::time::Instant::now();
        if let Some(last) = self.hud_last {
            let ms = (now - last).as_secs_f32() * 1e3;
            self.hud_ms[self.hud_k % HUD_N] = ms;
            self.hud_k += 1;
            self.fps_acc += ms;
            self.fps_n += 1;
            if self.fps_n == 60 {
                let avg = self.fps_acc / 60.0;
                let seg = match camera_at(self.frame_k).3 { 0 => "A(overview)", 1 => "B(pier-skim)", _ => "C(hangar-close)" };
                println!("live frame {:4} [{}] | {:.1} fps ({avg:.2} ms)", self.frame_k, seg, 1e3 / avg.max(1e-3));
                self.fps_acc = 0.0;
                self.fps_n = 0;
            }
        }
        self.hud_last = Some(now);

        let (eye, at, fov, _) = camera_at(self.frame_k);
        self.frame_k += 1;
        camera(r, eye, at, fov)
    }

    fn draw(&mut self, r: &mut Renderer, view: &View, shot: Option<&std::path::Path>) -> Result<(), trilit::Error> {
        if shot.is_some() || self.cfg.bench_segments {
            return r.frame(Some(view), None, shot);
        }
        // Live window FPS bar graph overlay
        self.hud_verts.clear();
        self.hud_idx.clear();
        let (x0, y0, w, h) = (16.0, 16.0, 2.0 * HUD_N as f32 + 16.0, 72.0);
        self.rect(x0, y0, x0 + w, y0 + h, [0, 0, 0, 150]);
        let top = self.hud_ms.iter().fold(0.0f32, |a, &b| a.max(b)).max(16.7);
        for j in 0..HUD_N {
            let ms = self.hud_ms[(self.hud_k + j) % HUD_N];
            let x = x0 + 8.0 + j as f32 * 2.0;
            let c = if ms > 16.7 { [230, 80, 60, 255] } else if ms > 8.4 { [240, 190, 60, 255] } else { [90, 210, 130, 255] };
            self.rect(x, y0 + h - 8.0 - (ms / top).min(1.0) * (h - 16.0), x + 1.5, y0 + h - 8.0, c);
        }
        let white = [255u8; 4];
        let writes = if self.hud_tex { vec![] } else { vec![TexWrite { id: TexId(1), full: Some([1, 1]), pos: [0, 0], size: [1, 1], rgba: &white, linear: false }] };
        self.hud_tex = true;
        let draws = [Draw { tex: TexId(1), clip: [0.0, 0.0, 1e5, 1e5], indices: 0..self.hud_idx.len() as u32, base_vertex: 0 }];
        let ui = Frame { verts: &self.hud_verts, indices: &self.hud_idx, draws: &draws, writes: &writes, free: &[], scale: 1.0 };
        r.frame(Some(view), Some(ui), None)
    }
}

fn summarize(label: &str, cpu: &mut [f32], gpu: &mut [f32], pass_sum: &[f32; NPASS], pass_n: &[u32; NPASS]) {
    cpu.sort_by(f32::total_cmp);
    gpu.sort_by(f32::total_cmp);
    let mean_cpu = cpu.iter().sum::<f32>() / cpu.len().max(1) as f32;
    let mean_gpu = gpu.iter().sum::<f32>() / gpu.len().max(1) as f32;
    let p99_gpu = gpu.get(gpu.len() * 99 / 100).copied().unwrap_or(0.0);
    let fps = if mean_gpu > 0.0 { 1e3 / mean_gpu } else { 0.0 };
    let low1 = if p99_gpu > 0.0 { 1e3 / p99_gpu } else { 0.0 };
    let passes: Vec<String> = PASSES.iter().enumerate().filter(|(i, _)| pass_n[*i] > 0)
        .map(|(i, p)| format!("{} {:.3}", p.name(), pass_sum[i] / pass_n[i] as f32)).collect();
    println!("{label}: GPU {mean_gpu:.3} ms ({fps:.1} fps, 1% low {low1:.1} fps) | CPU rec {mean_cpu:.3} ms | passes: {}", passes.join(", "));
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = parse_cfg();
    let mut demo = DuskHangar::new(cfg.clone());

    if let Some(shot) = cfg.shot.clone() {
        let mut opt = demo.options();
        opt.vsync = false;
        let mut r = Renderer::new_headless(cfg.size, &opt)?;
        let sc = demo.scene();
        r.set_scene(&sc);
        demo.setup(&mut r);
        demo.frame_k = cfg.frame.saturating_sub(20);
        for k in 0..21 {
            let vw = demo.update(&mut r, k as f32 * DT);
            r.frame(Some(&vw), None, (k == 20).then_some(shot.as_path()))?;
        }
        println!("saved {}", shot.display());
        return Ok(());
    }

    if cfg.bench_segments {
        let mut opt = demo.options();
        opt.vsync = false;
        let mut r = Renderer::new_headless(cfg.size, &opt)?;
        let sc = demo.scene();
        r.set_scene(&sc);
        demo.setup(&mut r);

        let mut cpu = [Vec::new(), Vec::new(), Vec::new()];
        let mut gpu = [Vec::new(), Vec::new(), Vec::new()];
        let mut psum = [[0.0f32; NPASS]; 3];
        let mut pn = [[0u32; NPASS]; 3];

        for k in 0..TOTAL_FRAMES {
            let seg = camera_at(k).3 as usize;
            let vw = demo.update(&mut r, k as f32 * DT);
            let save_path = cfg.save_prefix.as_ref().and_then(|pfx| match k {
                180 => Some(std::path::PathBuf::from(format!("{pfx}_a.png"))),
                580 => Some(std::path::PathBuf::from(format!("{pfx}_b.png"))),
                940 => None,
                860 => Some(std::path::PathBuf::from(format!("{pfx}_c.png"))),
                _ => None,
            });
            let t0 = std::time::Instant::now();
            r.frame(Some(&vw), None, save_path.as_deref())?;
            let rec = t0.elapsed().as_secs_f32() * 1e3;
            if k % 360 >= 20 {
                cpu[seg].push(rec);
                if r.gpu_ms.is_finite() { gpu[seg].push(r.gpu_ms); }
                for (i, g) in r.gpu_pass.iter().enumerate() {
                    if g.is_finite() { psum[seg][i] += *g; pn[seg][i] += 1; }
                }
            }
        }
        println!("dusk_hangar benchmark ({}x{}, clusters={}, ibl={}, post={}, bloom={}, fxaa={}, skin={}, sort={}, msaa={}) | {}",
            cfg.size.0, cfg.size.1, cfg.clusters, cfg.ibl, cfg.post, cfg.bloom, cfg.fxaa, cfg.skin, cfg.sort, cfg.msaa, r.info);
        summarize("  Segment A (overview 0-6s) ", &mut cpu[0], &mut gpu[0], &psum[0], &pn[0]);
        summarize("  Segment B (pier skim 6-13s)", &mut cpu[1], &mut gpu[1], &psum[1], &pn[1]);
        summarize("  Segment C (hangar 13-18s) ", &mut cpu[2], &mut gpu[2], &psum[2], &pn[2]);
        return Ok(());
    }

    run("trilit: Dusk Lakeside Hangar & Pier", demo)
}
