//! Showcase & 3-segment reproducible benchmark:
//! "Dusk Lakeside Hangar & Pier"
//!
//! Combines every major 3lit rendering subsystem in a magic-hour lakeside aviation scene
//! built from CC0 1k PBR textures & glTF assets (`assets/dusk_hangar/ASSETS.md`) with
//! fixed-seed PRNG and fixed timestep (`dt = 1.0 / 60.0`):
//! - Segment A (0–6 s, frames 0..360): high-altitude overview (3-cascade shadows, 2,400 3-species conifers, clustered lights)
//! - Segment B (6–13 s, frames 360..780): low FPV skim over depth-tinted water past moored floatplane, pier streetlamps & spotlights
//! - Segment C (13–18 s, frames 780..1080): hangar close-up framing bush floatplane, steel trusses, water jet, chimney smoke & skinned windsocks
//!
//! Examples:
//!   cargo run --release --example dusk_hangar
//!   cargo run --release --example dusk_hangar -- --quality medium
//!   cargo run --release --example dusk_hangar -- --bench-segments --size 1280x720
//!   cargo run --release --example dusk_hangar -- --bench-segments --save-segments /tmp/dusk
//!   cargo run --release --example dusk_hangar -- --shot out.png --frame 580
//!
//! Feature toggles for A/B comparison:
//!   --quality <auto|low|medium|high|native>
//!   --no-clusters   --no-ibl   --no-post   --no-bloom   --no-fxaa   --no-skin   --no-sort   --msaa   --no-msaa
//!   (MSAA follows the quality tier unless --msaa or --no-msaa is given; Metal leaves it off by default)
//!   --wall          with --bench-segments: per-frame wall time with a GPU wait (the "CPU rec" column), so work outside the frame counts
//!   --feed          with --bench-segments: also draw a 640 x 360 camera feed into a live screen every second frame (30 Hz)
//!   --ssr <steps>   lake reflection by screen-space ray steps instead of the planar mirror pass (0 = sky colour only)
#[allow(dead_code)]
mod common;
use common::*;
use glam::{Mat4, Quat, Vec3};
use trilit::axes::Y_UP_TO_ENU;
use std::sync::Arc;
use trilit::overlay::{Draw, Frame, TexId, TexWrite, Vertex as OvVertex};
use trilit::particles::{Forces, Look, ParticlesId, Plane, Spawn, Splash};
use trilit::render::{Options, Post, Renderer, ToneMap, View, NPASS, PASSES};
use trilit::scene::{CloudNoise, Env, GrassField, GrassMask, Image, ImpBake, ImpVar, Light, Material, NightSky, Part, Prim, Probe, Scene, Spot, Vertex, MOON_DISTANCE, MOON_RADIUS};
use trilit::sea::{Sea, SeaField, SeaRocks, SeaWave};
use trilit::skin::{pack_skin_ext, JointNode, Skin};
use trilit::world::PartId;

const DT: f32 = 1.0 / 60.0;
/// Wind of the whole scene [m/s, east and north]: water, windsocks, smoke, spray and grass all follow it. It turns round at midday
const WIND: [f32; 2] = [4.6, 1.95];
const SEG_A_END: u32 = 360;
const SEG_B_END: u32 = 780;
const TOTAL_FRAMES: u32 = 1080;
const HUD_N: usize = 120;

const N_PIER_LAMPS: usize = 20;
const N_HANGAR_LAMPS: usize = 6;
const N_BUOYS: usize = 72; // 36 port/starboard pairs strictly in open lake water
const N_SPOTS: usize = 4;
const N_MARKS: usize = N_BUOYS + N_SPOTS;

#[derive(Clone)]
struct Cfg {
    clusters: bool,
    ibl: bool,
    post: bool,
    bloom: bool,
    fxaa: bool,
    skin: bool,
    sort: bool,
    /// None = quality tier default
    msaa: Option<bool>,
    wall: bool,
    feed: bool,
    /// Lake reflection: planar mirror pass, or screen-space with this many steps (0 = sky colour only)
    ssr: Option<u32>,
    quality: String,
    bench_segments: bool,
    size: (u32, u32),
    shot: Option<std::path::PathBuf>,
    seq: Option<std::path::PathBuf>,
    every: u32,
    frames: u32,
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
        msaa: None,
        wall: false,
        feed: false,
        ssr: None,
        quality: "high".into(),
        bench_segments: false,
        size: (1280, 720),
        shot: None,
        seq: None,
        every: 4,
        frames: 180,
        frame: 580,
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
            "--msaa" => c.msaa = Some(true),
            "--no-msaa" => c.msaa = Some(false),
            "--wall" => c.wall = true,
            "--feed" => c.feed = true,
            "--ssr" => c.ssr = it.next().and_then(|v| v.parse().ok()),
            "--quality" => {
                if let Some(q) = it.next() {
                    c.quality = q;
                }
            }
            "--bench-segments" => c.bench_segments = true,
            "--save-segments" => c.save_prefix = it.next(),
            "--frame" => c.frame = it.next().and_then(|v| v.parse().ok()).unwrap_or(c.frame),
            "--shot" => c.shot = it.next().map(std::path::PathBuf::from),
            "--seq" => c.seq = it.next().map(std::path::PathBuf::from),
            "--every" => c.every = it.next().and_then(|v| v.parse().ok()).unwrap_or(c.every).max(1),
            "--frames" => c.frames = it.next().and_then(|v| v.parse().ok()).unwrap_or(c.frames).max(1),
            "--size" => {
                if let Some((w, h)) = it.next().and_then(|v| {
                    v.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
                }) {
                    c.size = (w, h);
                }
            }
            "--bench" => { let _ = it.next(); }
            _ => {}
        }
    }
    c
}

fn asset_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/dusk_hangar")
}

fn solid_img(rgba: [u8; 4]) -> Image {
    Image { w: 1, h: 1, rgba: rgba.to_vec() }
}

/// Load a CC0 PBR texture from `assets/dusk_hangar/`, falling back to a 1x1 color if missing.
fn load_img_or(rel: &str, fallback_rgba: [u8; 4]) -> Image {
    let p = asset_dir().join(rel);
    if let Ok(im) = image::open(&p) {
        let rgba = im.to_rgba8();
        let (w, h) = rgba.dimensions();
        return Image { w, h, rgba: rgba.into_raw() };
    }
    eprintln!("note: missing {}, using solid fallback", p.display());
    solid_img(fallback_rgba)
}

/// Load a single-object CC0 glTF model and place it at `instances`, preserving its Y-up -> ENU transform.
fn add_gltf_instanced(sc: &mut Scene, rel: &str, instances: Vec<Mat4>) -> std::ops::Range<usize> {
    let start = sc.parts.len();
    let p = asset_dir().join(rel);
    match trilit::gltf::load(&p) {
        Ok(model) => {
            let range = model.add_to(sc, Mat4::IDENTITY);
            for pi in range.clone() {
                let base = sc.parts[pi].instances.first().copied().unwrap_or(Mat4::IDENTITY);
                sc.parts[pi].instances = instances.iter().map(|m| *m * base).collect();
            }
            range
        }
        Err(e) => {
            eprintln!("note: skipped glTF {} ({e})", p.display());
            start..start
        }
    }
}

/// Load individual meshes from a multi-variant CC0 glTF kit (`modular_wooden_pier`, `rock_moss_set_01`,
/// `shrub_02`, `conifer_set`), baking `local_bake` (in glTF Y-up space -> ENU) into each chosen mesh.
fn add_gltf_kit_meshes(
    sc: &mut Scene,
    rel: &str,
    prefix: &str,
    picks: &[(usize, Mat4, Vec<Mat4>, Option<Vec<[f32; 3]>>)],
    foliage_mode1: bool,
) {
    let p = asset_dir().join(rel);
    let Ok(mut doc) = trilit::gltf::read(&p, Default::default()) else {
        eprintln!("note: skipped kit glTF {}", p.display());
        return;
    };
    doc.take_images(&mut sc.images);
    for (mesh_idx, gltf_local, instances, icol) in picks {
        if *mesh_idx >= doc.meshes.len() || instances.is_empty() {
            continue;
        }
        let mut prims = doc.baked(*mesh_idx, Y_UP_TO_ENU * *gltf_local);
        if foliage_mode1 {
            for pr in &mut prims {
                if pr.mat.cut > 0.0 {
                    // Use trilit's dedicated foliage shader (mip-alpha preservation, no plastic Fresnel glaze)
                    pr.mat.mode = 1;
                    pr.mat.roughness = 0.0;
                    pr.mat.mr_map = None;
                }
            }
        }
        sc.parts.push(Part {
            name: format!("{prefix}_{mesh_idx}"),
            prims,
            instances: instances.clone(),
            icol: icol.clone(),
            lods: vec![],
            lod_auto: true,
            lod_shape: 0,
        });
    }
}

/// Smooth terrain height around the lakeside hangar bay (`z < 0` is submerged lakebed).
fn terrain_height(x: f32, y: f32) -> f32 {
    // Level hangar apron & slipway transition around x in [-24, 24], y in [10, 52]
    let apron_x = (x.abs() - 22.0).max(0.0);
    let apron_y = if y < 11.5 { 11.5 - y } else if y > 50.0 { y - 50.0 } else { 0.0 };
    let apron_d = apron_x.hypot(apron_y);

    // Gentle natural cove shoreline curving around the bay
    let cove = ((x / 65.0).powi(2)).min(1.6) * -7.5;
    let shore_y = 8.5 + cove + (x * 0.035).sin() * 4.2 + (x * 0.082).cos() * 1.8;

    let ridge = ((x * 0.015).sin() * (y * 0.014).cos() * 16.0
        + (x * 0.037 + 1.1).cos() * (y * 0.031).sin() * 6.0
        + (x * 0.075).sin() * (y * 0.068 + 0.7).cos() * 2.2)
        .max(0.0);

    let raw = if y < shore_y {
        let depth = (shore_y - y) * 0.24;
        (-depth).max(-6.8)
    } else {
        let d = y - shore_y;
        let rise = d * 0.165;
        let flank = ((x.abs() - 34.0).max(0.0) * 0.18).min(22.0);
        0.36 + rise + ridge * (d / 55.0).clamp(0.0, 1.0) + flank * (d / 28.0).clamp(0.0, 1.0) * 0.55
    };
    let flat_w = (-apron_d * 0.16).exp();
    raw * (1.0 - flat_w) + 0.38 * flat_w
}

fn terrain_mesh() -> (Vec<Vertex>, Vec<u32>) {
    let n = 140usize;
    let half = 250.0f32;
    let step = (half * 2.0) / n as f32;
    let mut v = Vec::with_capacity((n + 1) * (n + 1));
    let mut idx = Vec::with_capacity(n * n * 6);
    for iy in 0..=n {
        for ix in 0..=n {
            let x = -half + ix as f32 * step;
            let y = -half + iy as f32 * step;
            let z = terrain_height(x, y);
            let hx = terrain_height(x + 1.4, y) - terrain_height(x - 1.4, y);
            let hy = terrain_height(x, y + 1.4) - terrain_height(x, y - 1.4);
            let nrm = Vec3::new(-hx, -hy, 2.8).normalize();
            //Modulate CC0 forest_ground_04 texture with natural elevation & wet shoreline darkening
            let col = if z < 0.05 {
                [0.42, 0.40, 0.36, 1.0] // wet submerged pebbles/sand
            } else if z < 0.48 {
                let f = ((z - 0.05) / 0.43).clamp(0.0, 1.0);
                [0.48 + 0.34 * f, 0.46 + 0.36 * f, 0.40 + 0.34 * f, 1.0]
            } else {
                let h_tint = (z / 28.0).clamp(0.0, 1.0);
                [0.82 - 0.14 * h_tint, 0.86 - 0.08 * h_tint, 0.76 - 0.10 * h_tint, 1.0]
            };
            // Coastal sand share (0..1) for `Material::sand`: grains, wind ripples, dynamic wave wetting & spot-by-spot drying
            let on_apron = x.abs() < 22.5 && y > 10.5 && y < 49.0;
            let sand_w = if on_apron {
                0.0
            } else {
                (1.0 - ((z - 0.55) / 1.35).clamp(0.0, 1.0)).powi(2)
            };
            v.push(Vertex { pos: [x, y, z], nrm: nrm.into(), uv: [x / 5.5, y / 5.5], col, ext: [sand_w, 0.0, 0.0, 0.0] });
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

/// Subdivided lake water mesh (`mode: 5`) encoding real water depth (`col.x`) & shoreline foam (`col.w`).
fn lake_water_mesh() -> (Vec<Vertex>, Vec<u32>) {
    let n = 128usize;
    let half = 300.0f32;
    let step = (half * 2.0) / n as f32;
    let mut v = Vec::with_capacity((n + 1) * (n + 1));
    let mut idx = Vec::with_capacity(n * n * 6);
    for iy in 0..=n {
        for ix in 0..=n {
            let x = -half + ix as f32 * step;
            let y = -half + iy as f32 * step;
            let bed = terrain_height(x, y);
            let depth = (0.02 - bed).clamp(0.0, 7.0);
            let foam = if depth > 0.02 && depth < 0.55 {
                (1.0 - (depth - 0.02) / 0.53).powi(2) * 0.38
            } else {
                0.0
            };
            v.push(Vertex {
                pos: [x, y, 0.0],
                nrm: [0.0, 0.0, 1.0],
                uv: [(x + half) / (half * 2.0), (y + half) / (half * 2.0)],
                col: [depth, 0.0, 0.0, foam],
                ext: [0.0; 4],
            });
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

/// Helper to append a closed cylinder/frustum along Z to `(v, idx)`.
fn push_cyl_z(v: &mut Vec<Vertex>, idx: &mut Vec<u32>, center_xy: [f32; 2], z0: f32, z1: f32, r0: f32, r1: f32, sides: usize, col: [f32; 4]) {
    let base = v.len() as u32;
    for k in 0..sides {
        let a = k as f32 * std::f32::consts::TAU / sides as f32;
        let (ca, sa) = (a.cos(), a.sin());
        let n = Vec3::new(ca, sa, (r0 - r1) / (z1 - z0).max(1e-3)).normalize();
        v.push(Vertex { pos: [center_xy[0] + ca * r0, center_xy[1] + sa * r0, z0], nrm: n.into(), uv: [k as f32 / sides as f32, 0.0], col, ext: [0.0; 4] });
        v.push(Vertex { pos: [center_xy[0] + ca * r1, center_xy[1] + sa * r1, z1], nrm: n.into(), uv: [k as f32 / sides as f32, 1.0], col, ext: [0.0; 4] });
    }
    for k in 0..sides as u32 {
        let kn = (k + 1) % sides as u32;
        let (a0, a1) = (base + k * 2, base + k * 2 + 1);
        let (b0, b1) = (base + kn * 2, base + kn * 2 + 1);
        idx.extend([a0, b0, b1, a0, b1, a1]);
    }
}

/// Proper airport windsock mast (`height` m from base footing up to swivel arm & steel throat ring at `(0, 0, height)`).
fn windsock_mast_mesh(height: f32) -> (Vec<Vertex>, Vec<u32>) {
    let mut v = Vec::new();
    let mut idx = Vec::new();
    // Concrete footing pedestal
    push_cyl_z(&mut v, &mut idx, [-0.18, 0.0], -0.15, 0.25, 0.22, 0.18, 10, [0.48, 0.49, 0.50, 1.0]);
    // Aviation red-and-white striped tapered steel mast pole at x = -0.18 (so throat ring sits at x = 0.0!)
    let bands = 6usize;
    for b in 0..bands {
        let f0 = b as f32 / bands as f32;
        let f1 = (b + 1) as f32 / bands as f32;
        let z0 = 0.22 + f0 * (height - 0.05);
        let z1 = 0.22 + f1 * (height - 0.05);
        let r0 = 0.065 * (1.0 - 0.38 * f0);
        let r1 = 0.065 * (1.0 - 0.38 * f1);
        let col = if b % 2 == 0 { [0.90, 0.91, 0.93, 1.0] } else { [0.82, 0.18, 0.10, 1.0] };
        push_cyl_z(&mut v, &mut idx, [-0.18, 0.0], z0, z1, r0, r1, 10, col);
    }
    // Horizontal swivel arm from pole (-0.18, 0, height) to throat hoop (0.0, 0, height) + circular steel throat hoop
    let hoop_sides = 14usize;
    let r_hoop = 0.43f32;
    let r_tube = 0.022f32;
    let base = v.len() as u32;
    for i in 0..hoop_sides {
        let th = i as f32 * std::f32::consts::TAU / hoop_sides as f32;
        let c_pt = Vec3::new(0.0, th.cos() * r_hoop, height + th.sin() * r_hoop);
        let rad = Vec3::new(0.0, th.cos(), th.sin());
        for j in 0..6 {
            let ph = j as f32 * std::f32::consts::TAU / 6.0;
            let n = (rad * ph.cos() + Vec3::X * ph.sin()).normalize();
            let p = c_pt + n * r_tube;
            v.push(Vertex { pos: p.into(), nrm: n.into(), uv: [0.0, 0.0], col: [0.22, 0.24, 0.27, 1.0], ext: [0.0; 4] });
        }
    }
    for i in 0..hoop_sides as u32 {
        let i_n = (i + 1) % hoop_sides as u32;
        for j in 0..6u32 {
            let j_n = (j + 1) % 6;
            let a = base + i * 6 + j;
            let b = base + i_n * 6 + j;
            let c = base + i_n * 6 + j_n;
            let d = base + i * 6 + j_n;
            idx.extend([a, b, c, a, c, d]);
        }
    }
    // Diagonal struts from pole top (-0.18, 0, height) to top/bottom of throat hoop
    for sgn in [-1.0f32, 1.0] {
        let b = v.len() as u32;
        let p0 = Vec3::new(-0.18, 0.0, height + sgn * 0.12);
        let p1 = Vec3::new(0.0, 0.0, height + sgn * r_hoop);
        for (p, dz) in [(p0, -0.018), (p0, 0.018), (p1, 0.018), (p1, -0.018)] {
            v.push(Vertex { pos: [p.x, p.y, p.z + dz], nrm: [0.0, 1.0, 0.0], uv: [0.0, 0.0], col: [0.25, 0.27, 0.30, 1.0], ext: [0.0; 4] });
        }
        idx.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    (v, idx)
}

/// Floating marine channel navigation buoy (submerged counter-weight + painted float drum + cage tower + lens seat at z = 0.88).
fn marine_buoy_mesh() -> (Vec<Vertex>, Vec<u32>) {
    let mut v = Vec::new();
    let mut idx = Vec::new();
    // Dark submerged ballast skirt (z = -0.35 .. 0.04)
    push_cyl_z(&mut v, &mut idx, [0.0, 0.0], -0.35, 0.04, 0.26, 0.44, 12, [0.12, 0.13, 0.15, 1.0]);
    // Painted main float drum (tinted by per-instance `icol`: port red / starboard cyan-green)
    push_cyl_z(&mut v, &mut idx, [0.0, 0.0], 0.04, 0.30, 0.44, 0.42, 12, [0.95, 0.95, 0.95, 1.0]);
    push_cyl_z(&mut v, &mut idx, [0.0, 0.0], 0.30, 0.38, 0.42, 0.26, 12, [0.85, 0.85, 0.85, 1.0]);
    // Steel lattice mast & lantern pedestal (z = 0.38 .. 0.80)
    for k in 0..4 {
        let a = k as f32 * std::f32::consts::FRAC_PI_2 + 0.4;
        push_cyl_z(&mut v, &mut idx, [a.cos() * 0.15, a.sin() * 0.15], 0.36, 0.78, 0.022, 0.018, 6, [0.22, 0.24, 0.27, 1.0]);
    }
    push_cyl_z(&mut v, &mut idx, [0.0, 0.0], 0.76, 0.84, 0.17, 0.15, 10, [0.18, 0.20, 0.22, 1.0]);
    (v, idx)
}

/// 3-bone GPU-skinned windsock, lying along +X (posed by `windsock_pose`).
fn skinned_windsock() -> (Vec<Vertex>, Vec<u32>, Skin) {
    let segs = 12usize;
    let sides = 12usize;
    let mut v = Vec::new();
    let mut idx = Vec::new();
    for s in 0..=segs {
        let f = s as f32 / segs as f32;
        let x = f * 2.75;
        let r = 0.42 * (1.0 - 0.56 * f);
        let (j0, j1, w1) = if f < 0.5 { (0u16, 1u16, f * 2.0) } else { (1u16, 2u16, (f - 0.5) * 2.0) };
        let ext = pack_skin_ext([j0, j1, 0, 0], [1.0 - w1, w1, 0.0, 0.0]);
        // Aviation 5-band international orange & white stripes
        let band = ((f * 4.99) as usize) % 2;
        let stripe = if band == 0 { [0.92, 0.24, 0.05, 1.0] } else { [0.94, 0.92, 0.88, 1.0] };
        for k in 0..sides {
            let a = k as f32 * std::f32::consts::TAU / sides as f32;
            let (ca, sa) = (a.cos(), a.sin());
            v.push(Vertex { pos: [x, ca * r, sa * r], nrm: [0.08, ca, sa], uv: [f, k as f32 / sides as f32], col: stripe, ext });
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
    (v, idx, skin)
}

/// Joint matrices of the windsock in a wind of `speed` m/s at time `t`: the cloth hangs where its weight balances the push of the air
/// (droops at 3 m/s, about level from 8 m/s on), more so towards the tip, and flutters faster the harder it blows.
fn windsock_pose(skin: &Skin, speed: f32, t: f32, out: &mut Vec<Mat4>) {
    let s = speed * (1.0 + 0.10 * (t * 0.83).sin() + 0.06 * (t * 2.1 + 1.0).sin());
    let droop = (2.9 / s.max(0.05)).powi(2).atan();
    let f = t * (2.0 + 0.6 * speed);
    let a = 0.02 + 0.012 * speed.min(10.0);
    let bend = [
        (0.06 * (t * 0.6).sin(), 0.25 * droop),
        (a * f.sin(), 0.50 * droop + 0.6 * a * (f * 1.3).sin()),
        (1.4 * a * (f - 1.2).sin(), 0.50 * droop + 0.9 * a * (f * 1.3 - 1.2).sin()),
    ];
    let mut world = Mat4::IDENTITY;
    out.clear();
    for ((node, (yaw, pitch)), inv) in skin.nodes.iter().zip(bend).zip(&skin.inverse_bind) {
        world *= Mat4::from_rotation_translation(Quat::from_rotation_z(yaw) * Quat::from_rotation_y(pitch), node.translation.into());
        out.push(world * *inv);
    }
}

/// Deterministic 3D Worley/value noise for scattered golden evening volumetric clouds.
fn evening_clouds() -> CloudNoise {
    let hash3 = |x: i32, y: i32, z: i32| -> f32 {
        let mut h = (x.wrapping_mul(374761393))
            .wrapping_add(y.wrapping_mul(668265263))
            .wrapping_add(z.wrapping_mul(1274126177));
        h = (h ^ (h >> 13)).wrapping_mul(1103515245);
        ((h ^ (h >> 16)) as u32 & 0xFFFF) as f32 / 65535.0
    };
    let vnoise = |fx: f32, fy: f32, fz: f32, per: i32| -> f32 {
        let ix = fx.floor() as i32;
        let iy = fy.floor() as i32;
        let iz = fz.floor() as i32;
        let tx = fx - ix as f32;
        let ty = fy - iy as f32;
        let tz = fz - iz as f32;
        let sx = tx * tx * (3.0 - 2.0 * tx);
        let sy = ty * ty * (3.0 - 2.0 * ty);
        let sz = tz * tz * (3.0 - 2.0 * tz);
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
            let u = x as f32 / 512.0;
            let v = y as f32 / 512.0;
            let n = vnoise(u * 6.0, v * 6.0, 0.5, 6) * 0.62
                + vnoise(u * 14.0, v * 14.0, 2.3, 14) * 0.28
                + vnoise(u * 28.0, v * 28.0, 5.1, 28) * 0.10;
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
    CloudNoise { weather, shape, threshold: 0.56 }
}

/// Shoreline grass blade clump for `Renderer::set_grass`.
fn grass_clump() -> (Vec<f32>, Vec<u32>) {
    let mut rng = Rng::new(71);
    let (mut v, mut idx) = (Vec::new(), Vec::new());
    for b in 0..9u32 {
        let (x, z) = (rng.range(-0.06, 0.06), rng.range(-0.06, 0.06));
        let a = rng.f() * std::f32::consts::TAU;
        let (dx, dz) = (a.cos() * 0.014, a.sin() * 0.014);
        let (nx, nz) = (-a.sin(), a.cos());
        let order = b as f32 / 9.0;
        let (ph, hgt) = (rng.f(), rng.range(0.55, 1.05));
        let dry = if rng.f() < 0.22 { 0.45 } else { 0.08 };
        for (px, py, pz, t) in [(x - dx, 0.0, z - dz, 0.0), (x + dx, 0.0, z + dz, 0.0), (x + dx * 1.4, hgt, z + dz * 1.4, 1.0)] {
            v.extend([px, py, pz, nx, 0.35, nz, t, order, ph, 0.45, 0.72, 0.82, 0.62, dry]);
        }
        idx.extend([b * 3, b * 3 + 1, b * 3 + 2]);
    }
    (v, idx)
}

fn magic_hour_env() -> Env {
    Env {
        // Low golden-hour sun setting over the western lake hills, casting long crisp shadows across pier & hangar
        sun_dir: Vec3::new(-0.76, 0.62, 0.145).normalize().into(),
        sun: [3.60, 1.55, 0.62],
        hemi_sky: [0.055, 0.095, 0.22],
        hemi_ground: [0.016, 0.015, 0.020],
        shadow: true,
        shadow_half: 22.0,
        shadow_half2: 85.0,
        shadow_half3: 250.0,
        shadow_size: 2048,
        zenith: [0.008, 0.024, 0.11],
        horizon: [0.58, 0.19, 0.065],
        sun_disc: [18.0, 7.2, 2.0],
        sun_visible: 1.0,
        cloud: [0.85, 0.44, 0.24],
        cover: 0.38,
        // Crisp atmospheric depth haze (never milky grey!)
        fog_mode: 2,
        fog: [0.036, 0.032, 0.064],
        fog_a: 0.00135,
        ..Env::default()
    }
}

fn midnight_env() -> Env {
    let moon_dir = Vec3::new(0.24, 0.90, 0.34).normalize();
    Env {
        // Subtle cool moonlight aligned with the real moon so warm pier lamps, hangar bay & buoys dominate
        sun_dir: moon_dir.into(),
        sun: [0.08, 0.12, 0.24],
        hemi_sky: [0.004, 0.009, 0.026],
        hemi_ground: [0.001, 0.002, 0.005],
        shadow: true,
        shadow_half: 22.0,
        shadow_half2: 85.0,
        shadow_half3: 250.0,
        shadow_size: 2048,
        zenith: [0.0008, 0.002, 0.009],
        horizon: [0.005, 0.011, 0.030],
        sun_disc: [0.0, 0.0, 0.0],
        sun_visible: 0.0,
        cloud: [0.02, 0.04, 0.08],
        cover: 0.18,
        fog_mode: 2,
        fog: [0.002, 0.004, 0.011],
        fog_a: 0.00125,
        night: Some(NightSky {
            stars: 1.0,
            mag_limit: 5.8,
            milky_way: 0.32,
            moon_pos: (moon_dir * MOON_DISTANCE).into(),
            moon_radius: MOON_RADIUS * 2.2,
            moon_k: 1.45,
            moon_color: [0.92, 0.90, 0.82],
            moon_illum: 0.88,
            moon_in_air: true,
            ..NightSky::default()
        }),
        ..Env::default()
    }
}

fn dawn_env() -> Env {
    Env {
        // Crisp low eastern sunrise breaking through cool rose-gold morning air
        sun_dir: Vec3::new(0.78, 0.58, 0.17).normalize().into(),
        sun: [3.20, 1.95, 1.18],
        hemi_sky: [0.11, 0.14, 0.26],
        hemi_ground: [0.024, 0.020, 0.022],
        shadow: true,
        shadow_half: 22.0,
        shadow_half2: 85.0,
        shadow_half3: 250.0,
        shadow_size: 2048,
        zenith: [0.035, 0.072, 0.20],
        horizon: [0.68, 0.38, 0.28],
        sun_disc: [15.0, 9.0, 5.2],
        sun_visible: 1.0,
        cloud: [0.95, 0.68, 0.56],
        cover: 0.34,
        fog_mode: 2,
        fog: [0.055, 0.048, 0.072],
        fog_a: 0.00165,
        ..Env::default()
    }
}

fn midday_env() -> Env {
    Env {
        // Clear deep-blue midday sky with a blazing sun high over the right treeline
        sun_dir: Vec3::new(0.42, 0.68, 0.60).normalize().into(),
        sun: [5.40, 4.95, 4.10],
        hemi_sky: [0.22, 0.34, 0.56],
        hemi_ground: [0.10, 0.09, 0.072],
        shadow: true,
        shadow_half: 22.0,
        shadow_half2: 85.0,
        shadow_half3: 250.0,
        shadow_size: 2048,
        zenith: [0.012, 0.065, 0.42],
        horizon: [0.08, 0.28, 0.72],
        sun_disc: [14.0, 12.0, 8.2],
        sun_visible: 1.0,
        cloud: [1.10, 1.12, 1.15],
        cover: 0.08,
        fog_mode: 2,
        fog: [0.16, 0.26, 0.42],
        fog_a: 0.00024,
        ..Env::default()
    }
}

/// Discrete time-of-day environment for each 18 s camera turn (no mid-turn stepped jumps).
/// 0 = Dusk, 1 = Midnight, 2 = Dawn, 3 = Midday.
fn phase_env(phase: u32) -> Env {
    match phase % 4 {
        0 => magic_hour_env(),
        1 => midnight_env(),
        2 => dawn_env(),
        _ => midday_env(),
    }
}

/// Deterministic 3-segment camera trajectory (18 s loop at fixed dt = 1/60 s).
fn camera_at(frame: u32) -> (Vec3, Vec3, f32, u8) {
    let k = frame % TOTAL_FRAMES;
    if k < SEG_A_END {
        // Segment A (0..6 s): high-altitude sweeping helicopter overview of cove, channel buoys, pier, floatplanes, hangar & oak forest
        let u = k as f32 / SEG_A_END as f32;
        let a = -2.22 + u * 1.10;
        let eye = Vec3::new(a.cos() * 88.0, a.sin() * 78.0 + 2.0, 48.0 - u * 12.0);
        (eye, Vec3::new(0.0, 8.0, 2.5), 50.0, 0)
    } else if k < SEG_B_END {
        // Segment B (6..13 s): low FPV drone skim at ~3 m over the water between moored floatplane (left) and glowing timber pier (right)
        let u = (k - SEG_A_END) as f32 / (SEG_B_END - SEG_A_END) as f32;
        let s = u * u * (3.0 - 2.0 * u);
        let eye = Vec3::new(-6.6 + (s * 2.0).sin() * 1.6, -46.0 + s * 48.0, 3.0 + (u * 3.14).sin() * 0.85);
        let at = Vec3::new(-0.8, eye.y + 22.0, 2.7);
        (eye, at, 56.0, 1)
    } else {
        // Segment C (13..18 s): cinematic hangar dolly framing bush floatplane, steel trusses, dock water jet, chimney smoke & windsocks
        let u = (k - SEG_B_END) as f32 / (TOTAL_FRAMES - SEG_B_END) as f32;
        let s = u * u * (3.0 - 2.0 * u);
        let eye = Vec3::new(-13.5 + s * 24.0, 5.5 + s * 3.0, 4.1 + (u * 3.14).sin() * 1.1);
        let at = Vec3::new(0.0, 22.2, 2.8);
        (eye, at, 50.0, 2)
    }
}

/// Sheltered coastal cove waves rolling in toward +y (hangar shoreline).
fn cove_waves(t: f64, wdir: f32, out: &mut Vec<SeaWave>) {
    let mut g = Rng::new(9);
    out.clear();
    let base_dir = if wdir >= 0.0 { std::f64::consts::FRAC_PI_2 + 0.14 } else { std::f64::consts::FRAC_PI_2 - 0.22 };
    for i in 0..16 {
        let f = i as f64 / 15.0;
        let omega = std::f64::consts::TAU / (6.8 * (1.35f64 / 6.8).powf(f));
        let k = omega * omega / 9.81;
        let a = base_dir + g.range(-1.0, 1.0) as f64 * (0.18 + 0.55 * f);
        let amp = (0.020 / k).min(0.095) * if f < 0.35 { 1.0 } else { 0.8 };
        out.push(SeaWave::at([a.cos(), a.sin()], k, omega, amp, g.range(0.0, 6.28) as f64, t, [0.0; 2]));
    }
}

/// Deterministic shoreline boulders (shared between glTF placement and `SeaRocks::from_ground`).
fn shore_boulders() -> ([Vec<Mat4>; 6], Vec<[f32; 3]>) {
    let mut rock_rng = Rng::new(777);
    let mut rock_bins: [Vec<Mat4>; 6] = Default::default();
    let mut centers = Vec::with_capacity(54);
    for k in 0..54 {
        let x = if k < 27 { rock_rng.range(-78.0, -23.5) } else { rock_rng.range(23.5, 78.0) };
        let cove = ((x / 65.0).powi(2)).min(1.6) * -7.5;
        let shore_y = 8.5 + cove + (x * 0.035).sin() * 4.2 + (x * 0.082).cos() * 1.8;
        let y = shore_y + rock_rng.range(-2.2, 4.5);
        let z = terrain_height(x, y);
        let s = rock_rng.range(1.0, 2.2);
        centers.push([x, y, s * 1.15]);
        rock_bins[k % 6].push(Mat4::from_scale_rotation_translation(
            Vec3::new(s, s * rock_rng.range(0.82, 1.18), s * rock_rng.range(0.75, 1.05)),
            Quat::from_rotation_z(rock_rng.range(0.0, std::f32::consts::TAU)),
            Vec3::new(x, y, z - 0.12),
        ));
    }
    (rock_bins, centers)
}

/// Height of the ground including approximate coastal boulder domes for `SeaRocks::from_ground`.
fn rock_ground(x: f32, y: f32, stones: &[[f32; 3]]) -> f32 {
    let base = terrain_height(x, y);
    let mut top = base;
    for s in stones {
        let d = (x - s[0]).hypot(y - s[1]);
        if d < s[2] * 1.4 {
            let dome = terrain_height(s[0], s[1]) + (s[2] - d).max(0.0) * 1.6;
            top = top.max(dome);
        }
    }
    top
}

struct DuskHangar {
    cfg: Cfg,
    sea: Sea,
    frame_k: u32,
    last_phase: u32,
    skin: Option<Skin>,
    joints: Vec<Mat4>,
    socks: Option<PartId>,
    buoys: Option<PartId>,
    marks: Option<PartId>,
    lights: Vec<Light>,
    buoy_mats: Vec<Mat4>,
    mark_mats: Vec<Mat4>,
    spray: Option<ParticlesId>,
    mist: Option<ParticlesId>,
    drops: Option<ParticlesId>,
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
        let sea = Sea {
            level: 0.0,
            deep: [0.012, 0.042, 0.068],
            shallow: [0.05, 0.22, 0.24],
            turbidity: 0.16,
            absorb: Some([0.38, 0.08, 0.05]),
            whitecaps: 0.0025,
            salinity: 35.0,
            organic: 0.52,
            trails: false,
            radius: 4000.0,
            ..Default::default()
        };
        Self {
            cfg,
            sea,
            frame_k: 0,
            last_phase: 0,
            skin: None,
            joints: Vec::new(),
            socks: None,
            buoys: None,
            marks: None,
            lights: Vec::with_capacity(128),
            buoy_mats: Vec::with_capacity(N_BUOYS),
            mark_mats: Vec::with_capacity(N_MARKS),
            spray: None,
            mist: None,
            drops: None,
            smoke: None,
            hud_ms: [0.0; HUD_N],
            hud_k: 0,
            hud_last: None,
            hud_verts: Vec::new(),
            hud_idx: Vec::new(),
            hud_tex: false,
            fps_acc: 0.0,
            fps_n: 0,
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
        opt.quality = self.cfg.quality.clone();
        opt.tune.light_clusters = self.cfg.clusters;
        opt.tune.ibl = self.cfg.ibl;
        opt.tune.skinning = self.cfg.skin;
        opt.tune.particle_sort = self.cfg.sort;
        opt.tune.scene_copy = true;
        opt.tune.front_to_back = true;
        opt.tune.half_res_mist = true;
        opt.tune.half_res_scene_copy = true;
        opt.tune.shadow_far_hz = [15.0, 7.5];
        if self.cfg.msaa.is_some() { opt.tune.msaa = self.cfg.msaa; }
        if self.cfg.post {
            opt.tune.post = Post {
                tone_map: ToneMap::Agx,
                exposure: 0.96,
                bloom: if self.cfg.bloom { 0.22 } else { 0.0 },
                bloom_threshold: 0.95,
                fxaa: self.cfg.fxaa,
            };
        }
        opt
    }

    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default();
        sc.env = Some(magic_hour_env());

        // Base CC0 1k PBR ground & tarmac textures (assets/dusk_hangar/ASSETS.md)
        sc.images.push(load_img_or("textures/forest_ground_04/diffuse.jpg", [78, 72, 56, 255])); // 0
        sc.images.push(load_img_or("textures/forest_ground_04/nor_gl.jpg",  [128, 128, 255, 255])); // 1
        sc.images.push(load_img_or("textures/forest_ground_04/arm.jpg",     [220, 220, 0, 255])); // 2
        sc.images.push(load_img_or("textures/asphalt_02/diffuse.jpg",       [68, 70, 74, 255])); // 3
        sc.images.push(load_img_or("textures/asphalt_02/nor_gl.jpg",        [128, 128, 255, 255])); // 4
        sc.images.push(load_img_or("textures/asphalt_02/arm.jpg",           [220, 200, 0, 255])); // 5

        // 1. Open saltwater cove (`Renderer::set_sea`) — replaces flat `lake_water_mesh` with real waves, surf foam & salinity
        let _ = lake_water_mesh;

        // 2. Forested hills & sandy coastal shoreline — CC0 `forest_ground_04` PBR + `Material::sand`
        let (tv, ti) = terrain_mesh();
        sc.parts.push(Part::new(
            "terrain",
            tv,
            ti,
            Material {
                base: [1.0; 4],
                image: Some(0),
                normal_map: Some(1),
                normal_scale: 0.85,
                mr_map: Some(2),
                ao_map: Some(2),
                ao_strength: 0.85,
                roughness: 0.95,
                ground: true,
                sand: true,
                ..Default::default()
            },
            vec![Mat4::IDENTITY],
        ));

        let (cv, ci) = cube();
        let (sv, si) = sphere(12);

        // 3. Hangar tarmac apron + concrete slipway ramp into the lake — CC0 `asphalt_02` PBR
        let asphalt_mat = Material {
            base: [0.80, 0.82, 0.86, 1.0],
            image: Some(3),
            roughness: 0.92,
            normal_map: Some(4),
            normal_scale: 0.9,
            mr_map: Some(5),
            ao_map: Some(5),
            ao_strength: 0.85,
            pbr_uv: [0.0, 0.0, 7.0, 7.0],
            ..Default::default()
        };
        sc.parts.push(Part::new(
            "apron",
            cv.clone(),
            ci.clone(),
            asphalt_mat.clone(),
            vec![
                Mat4::from_scale_rotation_translation(Vec3::new(38.0, 28.0, 0.18), Quat::IDENTITY, Vec3::new(0.0, 26.0, 0.32)),
                // Concrete/asphalt seaplane slipway ramp sloping gently into the bay beside the pier
                Mat4::from_scale_rotation_translation(
                    Vec3::new(9.5, 9.0, 0.22),
                    Quat::from_rotation_x(0.095),
                    Vec3::new(-9.5, 9.2, 0.02),
                ),
            ],
        ));

        // Painted aviation-yellow taxi lead-in stripe & steel seaplane beaching dolly under Hangar Seaplane #1
        sc.parts.push(Part::new(
            "dolly_and_markings",
            cv.clone(),
            ci.clone(),
            Material { base: [0.88, 0.66, 0.12, 1.0], metal: 0.35, roughness: 0.45, ..Default::default() },
            vec![
                Mat4::from_scale_rotation_translation(Vec3::new(0.18, 8.5, 0.015), Quat::IDENTITY, Vec3::new(0.0, 16.0, 0.415)),
                // Steel floatplane beaching trolley frame under Seaplane #1 (x = +-1.27, y = 22.8)
                Mat4::from_scale_rotation_translation(Vec3::new(3.1, 4.4, 0.10), Quat::IDENTITY, Vec3::new(0.0, 22.8, 0.52)),
                Mat4::from_scale_rotation_translation(Vec3::new(0.20, 4.8, 0.14), Quat::IDENTITY, Vec3::new(-1.27, 22.8, 0.56)),
                Mat4::from_scale_rotation_translation(Vec3::new(0.20, 4.8, 0.14), Quat::IDENTITY, Vec3::new( 1.27, 22.8, 0.56)),
                // Towbar extending forward from dolly
                Mat4::from_scale_rotation_translation(Vec3::new(0.10, 2.2, 0.07), Quat::IDENTITY, Vec3::new(0.0, 19.5, 0.48)),
            ],
        ));
        // Rubber dolly wheels + dockside water-pump hydrant stand
        sc.parts.push(Part::new(
            "dark_hardware",
            cv.clone(),
            ci.clone(),
            Material { base: [0.11, 0.12, 0.14, 1.0], metal: 0.65, roughness: 0.45, ..Default::default() },
            vec![
                Mat4::from_scale_rotation_translation(Vec3::new(0.18, 0.44, 0.44), Quat::IDENTITY, Vec3::new(-1.53, 24.6, 0.52)),
                Mat4::from_scale_rotation_translation(Vec3::new(0.18, 0.44, 0.44), Quat::IDENTITY, Vec3::new( 1.53, 24.6, 0.52)),
                Mat4::from_scale_rotation_translation(Vec3::new(0.18, 0.44, 0.44), Quat::IDENTITY, Vec3::new(-1.53, 21.0, 0.52)),
                Mat4::from_scale_rotation_translation(Vec3::new(0.18, 0.44, 0.44), Quat::IDENTITY, Vec3::new( 1.53, 21.0, 0.52)),
                // Pier-head searchlight steel pedestals (at y = -33.6, x = +-3.25)
                Mat4::from_scale_rotation_translation(Vec3::new(0.16, 0.16, 1.25), Quat::IDENTITY, Vec3::new(-3.25, -33.6, 1.54)),
                Mat4::from_scale_rotation_translation(Vec3::new(0.16, 0.16, 1.25), Quat::IDENTITY, Vec3::new( 3.25, -33.6, 1.54)),
                // Dockside washdown pump hydrant on left pier edge (y = -8.5, x = -3.45)
                Mat4::from_scale_rotation_translation(Vec3::new(0.22, 0.22, 0.56), Quat::IDENTITY, Vec3::new(-3.45, -8.5, 1.20)),
                Mat4::from_scale_rotation_translation(Vec3::new(0.32, 0.10, 0.10), Quat::from_rotation_y(-0.45), Vec3::new(-3.62, -8.5, 1.44)),
            ],
        ));

        // 4. Authentic CC0 `modular_wooden_pier` timber sections (deck top aligned to ENU z = 0.92 m, pilings down to -2.68 m)
        // Local bake centers each 2.51m x 3.38m section and places plank top at local z = 0.0.
        let pier_bake = Mat4::from_translation(Vec3::new(-0.975, -2.648, 1.355));
        let mut pier_sec2 = Vec::new();
        let mut pier_sec3 = Vec::new();
        let mut pier_end = Vec::new();
        let n_bays = 14usize;
        for b in 0..n_bays {
            let y = -32.4 + b as f32 * 3.34;
            for sx in [-1.76f32, 1.76] {
                let m = Mat4::from_scale_rotation_translation(Vec3::new(1.42, 1.01, 1.0), Quat::IDENTITY, Vec3::new(sx, y, 0.92));
                if b == 0 {
                    pier_end.push(m);
                } else if b % 2 == 0 {
                    pier_sec2.push(m);
                } else {
                    pier_sec3.push(m);
                }
            }
        }
        add_gltf_kit_meshes(
            &mut sc,
            "modular_wooden_pier/modular_wooden_pier_1k.gltf",
            "pier",
            &[
                (2, pier_bake, pier_end, None),
                (3, pier_bake, pier_sec2, None),
                (4, pier_bake, pier_sec3, None),
            ],
            false,
        );

        // 5. Architectural Steel-Truss Lakeside Hangar (`hangar/lakeside_hangar.gltf`)
        add_gltf_instanced(&mut sc, "hangar/lakeside_hangar.gltf", vec![
            Mat4::from_translation(Vec3::new(0.0, 28.0, 0.40)),
        ]);

        // 6. Two bush floatplanes (`seaplane/bush_seaplane.gltf`):
        //    #1 parked on beaching dolly at hangar threshold; #2 moored on the lake left of the pier!
        add_gltf_instanced(&mut sc, "seaplane/bush_seaplane.gltf", vec![
            Mat4::from_translation(Vec3::new(0.0, 22.8, 0.62)),
            // afloat: keel 0.375 m under water, nose up 0.8 degrees (`waterline` and `trimDeg` in `seaplane/seaplane.json`)
            Mat4::from_scale_rotation_translation(Vec3::ONE, Quat::from_rotation_z(0.32) * Quat::from_rotation_x(-0.014), Vec3::new(-13.8, -20.5, -0.365)),
        ]);

        // 7. Photorealistic CC0 Poly Haven Lamps, Searchlights & Maintenance Props
        // 20 cast-iron street lamps lining the wooden pier
        let mut lamp_inst = Vec::with_capacity(N_PIER_LAMPS);
        for k in 0..10 {
            let y = -31.8 + k as f32 * 4.65;
            for x in [-3.30f32, 3.30] {
                lamp_inst.push(Mat4::from_scale_rotation_translation(Vec3::splat(0.95), Quat::IDENTITY, Vec3::new(x, y, 0.92)));
            }
        }
        let lamp_range = add_gltf_instanced(&mut sc, "street_lamp_01/street_lamp_01_1k.gltf", lamp_inst);
        // Make streetlamp lantern glass & inner bulb glow warm amber (prim 1 = glass, prim 2 = bulb)
        for pi in lamp_range {
            for idx in [1usize, 2usize] {
                if let Some(prim) = sc.parts[pi].prims.get_mut(idx) {
                    prim.mat.base = [1.0, 0.86, 0.62, 1.0];
                    prim.mat.emissive = [2.4, 1.55, 0.65];
                    prim.mat.glow_ch = 1;
                    prim.mat.image = None;
                    prim.mat.mr_map = None;
                    prim.mat.blend = false;
                    prim.mat.roughness = 0.25;
                }
            }
        }

        // 6 hanging industrial high-bay pendant lamps suspended from the hangar's steel tie-beams
        let mut pendant_inst = Vec::with_capacity(N_HANGAR_LAMPS);
        for y in [20.5f32, 25.5, 30.5] {
            for x in [-4.2f32, 4.2] {
                pendant_inst.push(Mat4::from_translation(Vec3::new(x, y, 6.28)));
            }
        }
        let pend_range = add_gltf_instanced(&mut sc, "hanging_industrial_lamp/hanging_industrial_lamp_1k.gltf", pendant_inst);
        // Make industrial pendant glass dome glow warm white-amber (prim 1 = glass dome);
        // layer: 2 prevents the thin wire guard from sub-pixel occluding the dome at distance under MSAA 1.
        for pi in pend_range {
            if let Some(prim) = sc.parts[pi].prims.get_mut(1) {
                prim.mat.base = [1.0, 0.90, 0.72, 1.0];
                prim.mat.emissive = [2.1, 1.50, 0.78];
                prim.mat.glow_ch = 1;
                prim.mat.image = None;
                prim.mat.mr_map = None;
                prim.mat.blend = false;
                prim.mat.roughness = 0.25;
                prim.mat.layer = 2;
            }
        }

        // 4 portable searchlights mounted on hangar header corners & pier-head pedestals
        add_gltf_instanced(&mut sc, "portable_searchlight/portable_searchlight_1k.gltf", vec![
            Mat4::from_scale_rotation_translation(Vec3::splat(2.6), Quat::from_rotation_z(0.2),  Vec3::new(-9.0, 17.6, 6.15)),
            Mat4::from_scale_rotation_translation(Vec3::splat(2.6), Quat::from_rotation_z(-0.2), Vec3::new( 9.0, 17.6, 6.15)),
            Mat4::from_scale_rotation_translation(Vec3::splat(2.4), Quat::from_rotation_z(2.9),  Vec3::new(-3.25, -33.6, 2.22)),
            Mat4::from_scale_rotation_translation(Vec3::splat(2.4), Quat::from_rotation_z(-2.9), Vec3::new( 3.25, -33.6, 2.22)),
        ]);

        // Aircraft maintenance tool carts, fuel propane tanks, barrels & cargo crates
        add_gltf_instanced(&mut sc, "tool_cart/tool_cart_1k.gltf", vec![
            Mat4::from_scale_rotation_translation(Vec3::splat(1.15), Quat::from_rotation_z(0.55), Vec3::new(-7.4, 23.2, 0.41)),
            Mat4::from_scale_rotation_translation(Vec3::splat(1.15), Quat::from_rotation_z(-1.2), Vec3::new( 7.8, 25.0, 0.41)),
        ]);
        add_gltf_instanced(&mut sc, "propane_tank/propane_tank_1k.gltf", vec![
            Mat4::from_scale_rotation_translation(Vec3::splat(2.0), Quat::from_rotation_z(0.4),  Vec3::new(-13.4, 21.0, 0.41)),
            Mat4::from_scale_rotation_translation(Vec3::splat(2.0), Quat::from_rotation_z(-0.2), Vec3::new(-13.4, 23.1, 0.41)),
            Mat4::from_scale_rotation_translation(Vec3::splat(1.85), Quat::from_rotation_z(1.1), Vec3::new(-14.9, 22.0, 0.41)),
        ]);
        add_gltf_instanced(&mut sc, "Barrel_01/Barrel_01_1k.gltf", vec![
            Mat4::from_scale_rotation_translation(Vec3::splat(1.05), Quat::from_rotation_z(0.3), Vec3::new( 8.6, 19.4, 0.41)),
            Mat4::from_scale_rotation_translation(Vec3::splat(1.05), Quat::from_rotation_z(1.7), Vec3::new( 9.5, 20.0, 0.41)),
            Mat4::from_scale_rotation_translation(Vec3::splat(1.05), Quat::from_rotation_z(0.8), Vec3::new( 8.9, 20.8, 0.41)),
            Mat4::from_scale_rotation_translation(Vec3::splat(1.00), Quat::from_rotation_z(0.5), Vec3::new(-8.6, 19.6, 0.41)),
            Mat4::from_scale_rotation_translation(Vec3::splat(0.95), Quat::from_rotation_z(0.2), Vec3::new( 2.35, 3.8, 0.93)),
        ]);
        add_gltf_instanced(&mut sc, "wooden_crate_01/wooden_crate_01_1k.gltf", vec![
            Mat4::from_scale_rotation_translation(Vec3::splat(1.15), Quat::from_rotation_z(0.2),   Vec3::new(-8.2, 21.4, 0.41)),
            Mat4::from_scale_rotation_translation(Vec3::splat(1.05), Quat::from_rotation_z(-0.35), Vec3::new(-7.9, 22.3, 0.41)),
            Mat4::from_scale_rotation_translation(Vec3::splat(1.10), Quat::from_rotation_z(0.12),  Vec3::new( 8.2, 22.4, 0.41)),
            Mat4::from_scale_rotation_translation(Vec3::splat(0.95), Quat::from_rotation_z(-0.15), Vec3::new(-2.25, -5.2, 0.93)),
            Mat4::from_scale_rotation_translation(Vec3::splat(0.88), Quat::from_rotation_z(0.42),  Vec3::new(-2.05, -3.9, 0.93)),
        ]);

        // 8. Individual CC0 `rock_moss_set_01` boulders strictly along outer rocky banks (|x| >= 23 m -> ZERO overlap with buoys or pier!)
        let (rock_bins, rock_centers) = shore_boulders();
        let rock_picks: Vec<_> = (0..6).map(|mi| (mi, Mat4::IDENTITY, rock_bins[mi].clone(), None)).collect();
        add_gltf_kit_meshes(&mut sc, "rock_moss_set_01/rock_moss_set_01_1k.gltf", "shore_rock", &rock_picks, false);

        // Sea rock foam grid (breaking waves & backwash foam around rocky banks and coastal boulders)
        self.sea.rocks = Some(Arc::new(SeaRocks::from_ground(
            [-90.0, -30.0],
            1.0,
            180,
            70,
            0.0,
            0.45,
            |x, y| rock_ground(x, y, &rock_centers),
        )));
        // Shallow-water wave height limit so waves flatten gently on the sandy shore without swamping the apron (z = 0.38 m)
        let (cols, rows, ox, oy, cell) = (180u32, 140u32, -180.0f32, -200.0f32, 2.0f32);
        let limit = (0..cols * rows)
            .map(|q| (-0.55 * terrain_height(ox + (q % cols) as f32 * cell, oy + (q / cols) as f32 * cell)).max(0.20))
            .collect();
        self.sea.field = Some(Arc::new(SeaField {
            origin: [ox, oy],
            cell,
            cols,
            rows,
            height: vec![1.0; (cols * rows) as usize],
            limit,
        }));

        // 9. Individual CC0 `shrub_02` foliage underbrush along shoreline boulders & treeline
        let mut shrub_rng = Rng::new(1414);
        let mut shrub_bins: [Vec<Mat4>; 4] = Default::default();
        for k in 0..112 {
            let x = if k % 2 == 0 { shrub_rng.range(-85.0, -20.5) } else { shrub_rng.range(20.5, 85.0) };
            let y = shrub_rng.range(4.0, 68.0);
            let z = terrain_height(x, y);
            if z < 0.45 { continue; }
            let s = shrub_rng.range(0.9, 1.75);
            shrub_bins[k % 4].push(Mat4::from_scale_rotation_translation(
                Vec3::new(s, s, s * shrub_rng.range(0.85, 1.15)),
                Quat::from_rotation_z(shrub_rng.range(0.0, std::f32::consts::TAU)),
                Vec3::new(x, y, z - 0.05),
            ));
        }
        // Preserve each shrub's upright glTF rotation (`-90 deg` / variant pose without gallery X offset)
        let shrub_rot = Mat4::from_quat(Quat::from_xyzw(0.10, -0.71, 0.0, 0.70).normalize());
        let shrub_picks: Vec<_> = (0..4).map(|mi| (mi, shrub_rot, shrub_bins[mi].clone(), None)).collect();
        add_gltf_kit_meshes(&mut sc, "shrub_02/shrub_02_1k.gltf", "shrub", &shrub_picks, true);

        // 10. Royalty-Free Oak Forest (`oak_trees/oak_trees.gltf`: mature `oak_tall` + under-canopy `oak_sapling`)
        let mut rng = Rng::new(20261219);
        let mut oak_tall_inst = Vec::with_capacity(340);
        let mut oak_tall_cols = Vec::with_capacity(340);
        let mut oak_sap_inst = Vec::with_capacity(200);
        let mut oak_sap_cols = Vec::with_capacity(200);

        for _ in 0..380 {
            let mut x = rng.range(-195.0, 195.0);
            let mut y = rng.range(10.0, 185.0);
            // Keep hangar bay, apron & front sightlines clear
            if x.abs() < 28.0 && y < 56.0 {
                x = if x < 0.0 { x - 29.0 } else { x + 29.0 };
                y += 10.0;
            }
            let z = terrain_height(x, y);
            if z < 0.75 { continue; }
            let sc_h = rng.range(0.75, 1.32);
            let sc_w = sc_h * rng.range(0.88, 1.15);
            let tilt = Quat::from_rotation_x(rng.range(-0.04, 0.04)) * Quat::from_rotation_y(rng.range(-0.04, 0.04));
            let rot = Quat::from_rotation_z(rng.range(0.0, std::f32::consts::TAU)) * tilt;
            oak_tall_inst.push(Mat4::from_scale_rotation_translation(Vec3::new(sc_w, sc_w, sc_h), rot, Vec3::new(x, y, z - 0.20)));
            let tint = rng.range(0.82, 1.14);
            // Natural oak foliage variation (deep forest green + subtle warm late-summer olive tones)
            oak_tall_cols.push([tint * rng.range(0.92, 1.08), tint * rng.range(0.96, 1.06), tint * rng.range(0.84, 0.96)]);
        }

        for _ in 0..220 {
            let mut x = rng.range(-155.0, 155.0);
            let y = rng.range(6.0, 130.0);
            if x.abs() < 25.0 && y < 52.0 {
                x = if x < 0.0 { x - 26.0 } else { x + 26.0 };
            }
            let z = terrain_height(x, y);
            if z < 0.55 { continue; }
            let s = rng.range(1.3, 2.7);
            let rot = Quat::from_rotation_z(rng.range(0.0, std::f32::consts::TAU));
            oak_sap_inst.push(Mat4::from_scale_rotation_translation(Vec3::splat(s), rot, Vec3::new(x, y, z - 0.10)));
            let tint = rng.range(0.85, 1.15);
            oak_sap_cols.push([tint * 0.96, tint * 1.04, tint * 0.88]);
        }

        add_gltf_kit_meshes(
            &mut sc,
            "oak_trees/oak_trees.gltf",
            "oak",
            &[
                (0, Mat4::IDENTITY, oak_sap_inst, Some(oak_sap_cols)),
                (1, Mat4::IDENTITY, oak_tall_inst, Some(oak_tall_cols)),
            ],
            true,
        );
        if let Some(sapling) = sc.parts.iter_mut().find(|p| p.name == "oak_0") {
            trilit::lod::wood_lods(sapling, &[0.006, 0.012, 0.024, 0.048], 0.5);
        }
        // Bake a GPU octahedral impostor atlas for distant `oak_tall` trees (> ~90 m away) so far hillside trees
        // drop from 37,800 triangles each to a single 2-triangle billboard card with smooth cross-fading.
        if let Some(oak_part) = sc.parts.iter_mut().find(|p| p.name == "oak_1") {
            if oak_part.prims.len() >= 2 {
                if let (Some(bark_img), Some(leaf_img)) = (oak_part.prims[0].mat.image, oak_part.prims[1].mat.image) {
                    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
                    for pr in &oak_part.prims {
                        for v in &pr.verts {
                            let q = Vec3::from(v.pos);
                            lo = lo.min(q);
                            hi = hi.max(q);
                        }
                    }
                    let cy = 0.5 * (lo.z + hi.z);
                    let half = (hi.x.abs().max(lo.x.abs()).max(hi.y.abs()).max(lo.y.abs()).max((hi.z - lo.z) * 0.5)).max(1.0) * 1.04;
                    let atlas = sc.images.len();
                    sc.images.push(Image { w: 0, h: 0, rgba: vec![] });
                    let wood = (oak_part.prims[0].verts.clone(), oak_part.prims[0].idx.clone());
                    let leaf = (oak_part.prims[1].verts.clone(), oak_part.prims[1].idx.clone());
                    sc.imp_bakes.push(ImpBake {
                        name: "oak_tall".into(),
                        vars: vec![ImpVar { wood, leaf, half, cy }],
                        bark: bark_img,
                        leaf: leaf_img,
                        out: atlas,
                    });
                    // Cross-fade when tree frame spans ~110 px on screen (keeps foreground trees 3D, switches far hillside to impostors)
                    let imp_px = 110.0;
                    let fade = 0.20;
                    let e_sw = 2.0 * half / imp_px;
                    let swap = [e_sw, fade];
                    oak_part.prims[0].mat.mode = 2;
                    oak_part.prims[0].mat.cut = 0.001;
                    oak_part.prims[0].mat.swap = swap;
                    oak_part.prims[1].mat.mode = 1;
                    oak_part.prims[1].mat.swap = swap;
                    oak_part.lods = vec![(0.5 * e_sw, vec![vec![], vec![]])];
                    // Between the full tree and the billboard: twigs thinner than half a pixel become ribbons, and below 240 px the leaf
                    // cards thin out one by one, so hundreds of hillside trees do not each draw 37,800 triangles
                    trilit::lod::card_lods(oak_part, 2.0 * half / 240.0, 0.46, 0.5);
                    trilit::lod::wood_lods(oak_part, &[0.012, 0.02, 0.03, 0.045, 0.065], 0.5);
                    // The billboard casts no shadow, so from the switch on the coarsest level of the tree goes on casting it
                    // (same vertices, so the same bounds and the same switch): the shadow on the ground does not vanish with the tree
                    let coarse = oak_part.lods.iter().rev().map(|l| &l.1).find(|ix| ix.iter().any(|i| !i.is_empty())).cloned().unwrap_or_default();
                    let caster = Part {
                        name: "oak_1-shadow".into(),
                        prims: oak_part.prims.iter().map(|p| Prim { verts: p.verts.clone(), idx: vec![], mat: Material { shadow_only: true, swap: [0.0; 2], ..p.mat.clone() } }).collect(),
                        instances: oak_part.instances.clone(),
                        icol: oak_part.icol.clone(),
                        lods: vec![(0.5 * e_sw, coarse)],
                        lod_auto: false,
                        lod_shape: 0,
                    };
                    let qv = |x: f32, y: f32, k: f32| Vertex {
                        pos: [k * half, k * half, cy + k * half],
                        nrm: [0.0, 0.0, 1.0],
                        uv: [x, y],
                        col: [1.0; 4],
                        ext: [0.0; 4],
                    };
                    let quad = vec![qv(-0.5, -0.5, -1.0), qv(0.5, -0.5, 1.0), qv(0.5, 0.5, 1.0), qv(-0.5, 0.5, -1.0)];
                    let bb_mat = Material {
                        base: [1.0; 4],
                        image: Some(atlas),
                        cut: 0.45,
                        double: true,
                        mode: 4,
                        swap,
                        imp: [half, cy, 0.0, 0.0],
                        no_cast: true,
                        ..Default::default()
                    };
                    let bb_insts = oak_part.instances.clone();
                    let bb_cols = oak_part.icol.clone();
                    sc.parts.push(caster);
                    sc.parts.push(Part {
                        name: "oak_1-billboard".into(),
                        prims: vec![Prim { verts: quad, idx: vec![], mat: bb_mat }],
                        instances: bb_insts,
                        icol: bb_cols,
                        lods: vec![(0.5 * e_sw * (1.0 - fade) * 0.6, vec![vec![0, 1, 2, 0, 2, 3]])],
                        lod_auto: false,
                        lod_shape: 0,
                    });
                }
            }
        }

        // 11. Three Complete Windsock Masts + GPU-Skinned Swaying Aviation Windsocks
        let (mv_apron, mi_apron) = windsock_mast_mesh(5.40);
        sc.parts.push(Part::new(
            "windsock_masts_apron",
            mv_apron,
            mi_apron,
            Material { base: [1.0; 4], metal: 0.45, roughness: 0.42, ..Default::default() },
            vec![
                Mat4::from_translation(Vec3::new(-18.0, 15.5, 0.40)),
                Mat4::from_translation(Vec3::new( 18.0, 15.5, 0.40)),
            ],
        ));
        let (mv_pier, mi_pier) = windsock_mast_mesh(3.48);
        sc.parts.push(Part::new(
            "windsock_mast_pier",
            mv_pier,
            mi_pier,
            Material { base: [1.0; 4], metal: 0.45, roughness: 0.42, ..Default::default() },
            vec![Mat4::from_translation(Vec3::new(3.25, -29.0, 0.92))],
        ));

        let (wv_s, wi_s, skin) = skinned_windsock();
        let sock_idx = sc.parts.len();
        sc.parts.push(Part::new(
            "windsocks",
            wv_s,
            wi_s,
            Material { base: [1.0; 4], roughness: 0.78, double: true, ..Default::default() },
            vec![
                Mat4::from_translation(Vec3::new(-18.0, 15.5, 5.80)),
                Mat4::from_translation(Vec3::new( 18.0, 15.5, 5.80)),
                Mat4::from_translation(Vec3::new( 3.25, -29.0, 4.40)),
            ],
        ));
        sc.skins.push((sock_idx, skin.clone()));
        self.skin = Some(skin);

        // 12. 72 Floating Marine Channel Navigation Buoys strictly in open lake water (y = -108 .. -14.4, x = +-19.5)
        let (bv_m, bi_m) = marine_buoy_mesh();
        let mut buoy_cols = Vec::with_capacity(N_BUOYS);
        for k in 0..N_BUOYS {
            buoy_cols.push(if k % 2 == 0 { [0.14, 0.58, 0.78] } else { [0.82, 0.20, 0.12] });
        }
        let mut buoys_part = Part::new(
            "channel_buoys",
            bv_m,
            bi_m,
            Material { base: [1.0; 4], metal: 0.30, roughness: 0.42, ..Default::default() },
            vec![Mat4::IDENTITY; N_BUOYS],
        );
        buoys_part.icol = Some(buoy_cols);
        sc.parts.push(buoys_part);

        // 13. Glowing marine beacon lenses & searchlight bulbs (per-instance color matched to light role!)
        let mut mark_cols = Vec::with_capacity(N_MARKS);
        for k in 0..N_BUOYS {
            mark_cols.push(if k % 2 == 0 { [0.18, 0.85, 1.0] } else { [1.0, 0.30, 0.12] });
        }
        for _ in 0..N_SPOTS { mark_cols.push([1.15, 1.06, 0.90]); }
        let mut marks = Part::new(
            "marks",
            sv,
            si,
            Material { base: [2.6, 2.6, 2.6, 1.0], unlit: true, layer: 4, ..Default::default() },
            vec![Mat4::IDENTITY; N_MARKS],
        );
        marks.icol = Some(mark_cols);
        sc.parts.push(marks);
        let _ = Prim { verts: vec![], idx: vec![], mat: Material::default() };
        sc
    }

    fn setup(&mut self, r: &mut Renderer) {
        self.socks = r.part("windsocks");
        self.buoys = r.part("channel_buoys");
        self.marks = r.part("marks");

        // Volumetric golden-lit evening clouds
        r.set_clouds(Some(&evening_clouds()));
        // Shoreline, pier piling & coastal boulder wetness darkening + gloss (0..0.25 m above z = 0)
        // Sand vertices (`Material::sand`) automatically switch to dynamic wave-driven wetting & drying with `set_sea`.
        r.set_wetness_level(Some(0.0));
        r.set_water_reflection(None);
        r.set_water_ssr(self.cfg.ssr.unwrap_or(16));
        // Box-projected reflection probes: (1) inside the hangar bay for realistic wall/window/pendant reflections on the floatplane & floor,
        // (2) over the lakeside pier & moored floatplane cove for pier-lamp & forested-shore reflections.
        r.set_probes(
            &[
                Probe {
                    pos: [0.0, 26.5, 4.2],
                    min: [-11.5, 17.0, 0.4],
                    max: [ 11.5, 34.5, 8.2],
                    margin: 4.0,
                },
                Probe {
                    pos: [-6.0, -16.0, 3.2],
                    min: [-28.0, -38.0, 0.0],
                    max: [ 20.0,  14.0, 14.0],
                    margin: 8.0,
                },
            ],
            256,
        );

        // Wind-animated shoreline grass along the flat cove banks (masked out of lake water, pier & tarmac apron)
        let (clump_verts, clump_idx) = grass_clump();
        let (gw, gh, g_orig) = (180u32, 120u32, [-90.0f32, -70.0f32]);
        let g_data: Vec<u8> = (0..gh)
            .flat_map(|j| (0..gw).map(move |i| (i, j)))
            .map(|(i, j)| {
                let x = g_orig[0] + i as f32 + 0.5;
                let y = -(g_orig[1] + j as f32 + 0.5);
                let z = terrain_height(x, y);
                let on_apron = x.abs() < 21.5 && y > 9.0 && y < 44.0;
                if on_apron || !(0.28..1.65).contains(&z) { 255 } else { 0 }
            })
            .collect();
        r.set_grass(Some(&GrassField {
            clump_verts,
            clump_idx,
            ground: 0.36,
            mask: Some(GrassMask { data: g_data, w: gw, h: gh, origin: g_orig, size: [gw as f32, gh as f32] }),
            strip: None,
            height: None,
            mesh: None,
        }));

        // Dockside washdown water pump jet arcing cleanly over the open lake water (sparkling white/cyan spray + mist)
        let spray = r.add_particles(
            4096,
            Look {
                size: [0.055, 0.095],
                color: [[1.15, 1.25, 1.40, 0.48], [0.85, 0.95, 1.05, 0.0]],
                stretch: 0.022,
                lit: 1.0,
                soft: 0.40,
                refract: 0.0,
                ..Default::default()
            },
            Forces { accel: [0.0, 0.0, -9.81], wind: [WIND[0], WIND[1], 0.0], drag: 0.25, ..Default::default() },
        );
        r.set_particle_depth_collision(spray, 0.35);
        self.spray = Some(spray);

        // Where the jet meets the lake it throws up drops and leaves froth on the surface, with a breath of fine spray above
        let wind = [WIND[0], WIND[1], 0.0];
        let drops = r.add_particles(
            4096,
            Look { size: [0.035, 0.02], color: [[1.0, 1.08, 1.18, 0.55], [0.9, 1.0, 1.1, 0.25]], stretch: 0.03, lit: 1.0, soft: 0.05, ..Default::default() },
            Forces { wind, drag: 0.6, floor: Some((0.0, 0.0)), ..Default::default() },
        );
        let froth = r.add_particles(
            2048,
            Look { size: [0.05, 0.20], color: [[0.95, 1.0, 1.05, 0.16], [0.90, 0.96, 1.02, 0.0]], lit: 1.0, soft: 0.10, ..Default::default() },
            Forces { accel: [0.0; 3], drag: 2.5, ..Default::default() },
        );
        let mist = r.add_particles(
            1024,
            Look { size: [0.12, 0.60], color: [[0.85, 0.90, 0.96, 0.02], [0.80, 0.86, 0.94, 0.0]], lit: 0.85, soft: 0.35, ..Default::default() },
            Forces { accel: [0.0, 0.0, -0.6], wind, drag: 1.8, ..Default::default() },
        );
        r.set_particle_planes(spray, &[Plane { point: [0.0; 3], normal: [0.0, 0.0, 1.0], bounce: 0.0, friction: 0.0, rect: None, splash: true }]);
        r.set_particle_splash(spray, &[
            Splash { count: 2.6, speed: [0.06, 0.30], along: 1.0, out: [0.9, 3.2], radius: 0.10, life: [0.35, 0.8], size: [0.6, 1.5], ..Splash::new(drops) },
            Splash { count: 0.6, speed: [0.03, 0.20], along: 1.0, radius: 0.28, life: [0.35, 0.9], size: [0.6, 1.4], ..Splash::new(froth) },
            Splash { count: 0.12, speed: [0.05, 0.15], along: 1.0, out: [0.3, 1.1], radius: 0.25, life: [0.5, 1.1], size: [0.6, 1.3], ..Splash::new(mist) },
        ]);
        self.drops = Some(drops);
        self.mist = Some(mist);

        // Auxiliary generator chimney exhaust smoke plume (GPU bitonic back-to-front depth sorting)
        let smoke = r.add_particles(
            1024,
            Look {
                size: [0.42, 3.6],
                color: [[0.58, 0.52, 0.48, 0.24], [0.22, 0.25, 0.33, 0.0]],
                lit: 0.80,
                soft: 0.65,
                ..Default::default()
            },
            Forces { accel: [0.0, 0.0, 0.45], wind: [WIND[0], WIND[1], 0.0], drag: 0.78, ..Default::default() },
        );
        r.set_particle_sort(smoke, true);
        self.smoke = Some(smoke);
    }

    fn update(&mut self, r: &mut Renderer, _t_wall: f32) -> View {
        let t = self.frame_k as f32 * DT;
        // Switch Dusk -> Midnight -> Dawn -> Midday once per 18 s camera turn (4x loop = 72 s); no mid-turn stepping.
        // Keep --bench-segments fixed at Dusk.
        if !self.cfg.bench_segments {
            let phase = (self.frame_k / TOTAL_FRAMES) % 4;
            if phase != self.last_phase || self.cfg.shot.is_some() {
                self.last_phase = phase;
                r.set_lighting(&phase_env(phase));
                let wdir = if phase == 3 { -1.0f32 } else { 1.0 };
                let srot = Quat::from_rotation_z((WIND[1] * wdir).atan2(WIND[0] * wdir));
                if let Some(id) = self.socks {
                    r.update_instances(id, 0, &[
                        Mat4::from_rotation_translation(srot, Vec3::new(-18.0, 15.5, 5.80)),
                        Mat4::from_rotation_translation(srot, Vec3::new( 18.0, 15.5, 5.80)),
                        Mat4::from_rotation_translation(srot, Vec3::new( 3.25, -29.0, 4.40)),
                    ]);
                }
                if let Some(sp) = self.spray {
                    r.set_particle_forces(sp, Forces { accel: [0.0, 0.0, -9.81], wind: [WIND[0] * wdir, WIND[1] * wdir, 0.0], drag: 0.25, ..Default::default() });
                }
                if let Some(mi) = self.mist {
                    r.set_particle_forces(mi, Forces { accel: [0.0, 0.0, -0.6], wind: [WIND[0] * wdir, WIND[1] * wdir, 0.0], drag: 1.8, ..Default::default() });
                }
                if let Some(dr) = self.drops {
                    r.set_particle_forces(dr, Forces { wind: [WIND[0] * wdir, WIND[1] * wdir, 0.0], drag: 0.6, floor: Some((0.0, 0.0)), ..Default::default() });
                }
                if let Some(sm) = self.smoke {
                    r.set_particle_forces(sm, Forces { accel: [0.0, 0.0, 0.45], wind: [WIND[0] * wdir, WIND[1] * wdir, 0.0], drag: 0.78, ..Default::default() });
                }
            }
        }
        let wdir = if !self.cfg.bench_segments && self.last_phase == 3 { -1.0f32 } else { 1.0 };
        r.water = [t, WIND[0] * wdir, WIND[1] * wdir];
        cove_waves(t as f64, wdir, &mut self.sea.waves);
        r.set_sea(Some(&self.sea));

        // Animate 3-bone GPU-skinned aviation windsocks
        if let (Some(id), Some(sk)) = (self.socks, &self.skin) {
            windsock_pose(sk, WIND[0].hypot(WIND[1]), t, &mut self.joints);
            r.update_joints(id, &self.joints);
        }

        // Dynamic lights (102 total): 20 pier streetlamps + 6 hangar pendants + 72 open-water channel buoys + 4 shadowed searchlights.
        // Turn all lamps off during Midday (phase 3).
        let lamps_on = self.cfg.bench_segments || self.last_phase != 3;
        self.lights.clear();
        self.buoy_mats.clear();
        self.mark_mats.clear();

        // 1) 20 warm cast-iron pier streetlamps (lantern glass center at z = 0.92 + 3.32*0.95 = 4.07 m)
        if lamps_on {
            for k in 0..10 {
                let y = -31.8 + k as f32 * 4.65;
                for x in [-3.30f32, 3.30] {
                    let p = Vec3::new(x, y, 4.05);
                    self.lights.push(Light { pos: p.into(), color: [1.0, 0.68, 0.30], intensity: 18.0, range: 17.0, spot: None, shadow: false });
                }
            }
        }

        // 2) 6 warm industrial high-bay pendant lamps illuminating the bush floatplane inside the hangar (glass dome at z = 4.95..5.24 m)
        if lamps_on {
            for y in [20.5f32, 25.5, 30.5] {
                for x in [-4.2f32, 4.2] {
                    let p = Vec3::new(x, y, 4.92);
                    self.lights.push(Light { pos: p.into(), color: [1.0, 0.74, 0.40], intensity: 28.0, range: 18.0, spot: None, shadow: false });
                }
            }
        }

        // 3) 72 floating marine channel buoys strictly out in open coastal water (riding the real `Sea` waves!)
        for k in 0..N_BUOYS {
            let row = k % 2;
            let i = k / 2;
            let x = if row == 0 { -19.5 - (i as f32 * 0.12) } else { 19.5 + (i as f32 * 0.12) };
            let y = -108.0 + i as f32 * 2.65;
            let phase = t * 1.85 + k as f32 * 0.65;
            let bob_z = self.sea.height(x, y);
            let tilt = Quat::from_rotation_y((phase * 0.8).cos() * 0.045);
            self.buoy_mats.push(Mat4::from_scale_rotation_translation(Vec3::ONE, tilt, Vec3::new(x, y, bob_z)));

            let beacon_p = Vec3::new(x, y, bob_z + 0.90);
            if lamps_on {
                let col = if row == 0 { [0.16, 0.78, 1.0] } else { [1.0, 0.30, 0.12] };
                self.lights.push(Light { pos: beacon_p.into(), color: col, intensity: 8.5, range: 11.5, spot: None, shadow: false });
            }
            self.mark_mats.push(Mat4::from_scale_rotation_translation(Vec3::splat(0.095), Quat::IDENTITY, beacon_p));
        }

        // 4) 4 shadowed sweeping searchlights mounted on `portable_searchlight` 3D fixtures
        if lamps_on {
        for s in 0..N_SPOTS {
            let pos = match s {
                0 => Vec3::new(-9.0, 17.45, 6.18),
                1 => Vec3::new( 9.0, 17.45, 6.18),
                2 => Vec3::new(-3.25, -33.75, 2.25),
                _ => Vec3::new( 3.25, -33.75, 2.25),
            };
            let sweep = (t * 0.52 + s as f32 * 1.4).sin() * 0.44;
            let base_dir = if s < 2 {
                Vec3::new(sweep.sin() * 0.8, -1.0, -0.28)
            } else {
                Vec3::new(sweep.sin() * 0.8, 1.0, -0.18)
            };
            let dir_n = base_dir.normalize();
            self.lights.push(Light {
                pos: pos.into(),
                color: [1.0, 0.93, 0.80],
                intensity: 320.0,
                range: 75.0,
                spot: Some(Spot { dir: dir_n.into(), inner: 0.14, outer: 0.30 }),
                shadow: true,
            });
            self.mark_mats.push(Mat4::from_scale_rotation_translation(Vec3::splat(0.085), Quat::IDENTITY, pos + dir_n * 0.14));
        }
        }

        r.set_lights(&self.lights);
        if let Some(id) = self.buoys {
            r.update_instances(id, 0, &self.buoy_mats);
        }
        if let Some(id) = self.marks {
            r.update_instances(id, 0, &self.mark_mats);
        }

        // Deterministic fixed-seed dockside water pump jet over the lake (its splash is made on the GPU, see `setup`)
        if let Some(sp) = self.spray {
            let mut batch = Vec::with_capacity(14);
            for j in 0..14 {
                let a = (self.frame_k * 13 + j * 37) as f32 * 0.19;
                batch.push(Spawn {
                    pos: [-3.75, -8.5, 1.46],
                    vel: [-4.6 + a.cos() * 0.28, -1.8 + a.sin() * 0.28, 3.8 + (a * 1.7).sin() * 0.22],
                    life: 1.25,
                    size: 0.85 + (j % 4) as f32 * 0.12,
                });
            }
            r.emit_particles(sp, &batch);
        }
        // Chimney exhaust smoke emerging from the generator exhaust pipe (12.75, 23.0, 6.88) with deterministic jitter & swirl
        if let Some(sm) = self.smoke {
            let h = |s: u32| -> f32 {
                let mut x = s.wrapping_mul(0x9E37_79B9);
                x ^= x >> 16;
                x = x.wrapping_mul(0x85EB_CA6B);
                x ^= x >> 13;
                (x & 0xFFFF) as f32 / 65535.0
            };
            let fk = self.frame_k as u32;
            if h(fk * 7 + 1) < 0.58 {
                let n_puffs = if h(fk * 11 + 3) < 0.28 { 2u32 } else { 1u32 };
                let mut puffs = Vec::with_capacity(n_puffs as usize);
                for p in 0..n_puffs {
                    let s = fk * 31 + p * 17;
                    let jx = (h(s + 1) - 0.5) * 0.42;
                    let jy = (h(s + 2) - 0.5) * 0.42;
                    let jz = h(s + 3) * 0.22;
                    let swirl = t * 0.9 + h(s + 4) * 6.28318;
                    puffs.push(Spawn {
                        pos: [12.75 + jx, 23.0 + jy, 6.88 + jz],
                        vel: [
                            0.55 + swirl.cos() * 0.45 + (h(s + 5) - 0.5) * 0.55,
                            0.18 + swirl.sin() * 0.45 + (h(s + 6) - 0.5) * 0.55,
                            1.15 + h(s + 7) * 0.75,
                        ],
                        life: 3.2 + h(s + 8) * 2.2,
                        size: 0.72 + h(s + 9) * 0.66,
                    });
                }
                r.emit_particles(sm, &puffs);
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

    if let Some(seq) = cfg.seq.clone() {
        std::fs::create_dir_all(&seq)?;
        let mut opt = demo.options();
        opt.vsync = false;
        let mut r = Renderer::new_headless(cfg.size, &opt)?;
        let sc = demo.scene();
        r.set_scene(&sc);
        demo.setup(&mut r);
        demo.frame_k = cfg.frame;
        let mut saved = 0u32;
        for k in 0..cfg.frames {
            let vw = demo.update(&mut r, k as f32 * DT);
            let path = (k % cfg.every == 0).then(|| {
                let p = seq.join(format!("{saved:04}.png"));
                saved += 1;
                p
            });
            r.frame(Some(&vw), None, path.as_deref())?;
        }
        println!("saved {saved} frames to {}", seq.display());
        return Ok(());
    }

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
        opt.diag.gpu_sync = cfg.wall;
        let mut r = Renderer::new_headless(cfg.size, &opt)?;
        let sc = demo.scene();
        r.set_scene(&sc);
        demo.setup(&mut r);
        let feed = cfg.feed.then(|| r.add_screen([640, 360]));

        let mut cpu = [Vec::new(), Vec::new(), Vec::new()];
        let mut gpu = [Vec::new(), Vec::new(), Vec::new()];
        let mut psum = [[0.0f32; NPASS]; 3];
        let mut pn = [[0u32; NPASS]; 3];

        for k in 0..TOTAL_FRAMES {
            let seg = camera_at(k).3 as usize;
            let vw = demo.update(&mut r, k as f32 * DT);
            let save_path = cfg.save_prefix.as_ref().and_then(|pfx| match k {
                180 => Some(std::path::PathBuf::from(format!("{pfx}_a.png"))),
                560 => Some(std::path::PathBuf::from(format!("{pfx}_b.png"))),
                860 => Some(std::path::PathBuf::from(format!("{pfx}_c.png"))),
                _ => None,
            });
            let t0 = std::time::Instant::now();
            if let (Some(id), 0) = (feed, k % 2) {
                // Feed camera: a second drone 1.5 s ahead on the same path
                let (eye, at, _, _) = camera_at(k + 90);
                let fov_y = 70f32.to_radians();
                let vp = Mat4::perspective_infinite_reverse_rh(fov_y, 16.0 / 9.0, 0.05) * Mat4::look_at_rh(eye, at, Vec3::Z);
                r.render_screen(id, &View { view_proj: vp, eye, fwd: (at - eye).normalize(), focus: at, fov_y });
            }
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
        println!("dusk_hangar benchmark ({}x{}, clusters={}, ibl={}, post={}, bloom={}, fxaa={}, skin={}, sort={}, msaa={}, wall={}, feed={}) | {}",
            cfg.size.0, cfg.size.1, cfg.clusters, cfg.ibl, cfg.post, cfg.bloom, cfg.fxaa, cfg.skin, cfg.sort, cfg.msaa.map_or("tier", |m| if m { "on" } else { "off" }), cfg.wall, cfg.feed, r.info);
        summarize("  Segment A (overview 0-6s) ", &mut cpu[0], &mut gpu[0], &psum[0], &pn[0]);
        summarize("  Segment B (pier skim 6-13s)", &mut cpu[1], &mut gpu[1], &psum[1], &pn[1]);
        summarize("  Segment C (hangar 13-18s) ", &mut cpu[2], &mut gpu[2], &psum[2], &pn[2]);
        return Ok(());
    }

    run("trilit: Dusk Lakeside Hangar & Pier", demo)
}
