//! Comprehensive stress-benchmark scene combining every major 3lit subsystem:
//! - 3-cascade sun shadows (near 18 m, mid 65 m, far 220 m)
//! - Up to 128 clustered dynamic lights (point lights + 4 shadowed sweeping spotlights)
//! - Procedural sky IBL (chrome spheres & brushed metallic arches)
//! - Mode 0 PBR maps (normal, metallic-roughness, AO, emissive strips) across 48 towers + 1,024 instanced bollards
//! - 16 GPU-skinned 3-bone articulated masts updated every frame
//! - Lake water with wave normals and dynamic light GGX specular reflections
//! - Depth-sorted smoke plumes + scene depth-buffer colliding sparks
//! - HDR post-processing (quarter-res bloom + ACES tone mapping + standalone FXAA) + `set_scene_copy(true)`
//!
//! Run in a window with live GPU pass timing:
//!   cargo run --release --example bench_scene -- --bench 5 --size 1280x720
//! Headless benchmark (no window, prints GPU pass ms after warm-up):
//!   cargo run --release --example bench_scene -- --headless-bench 120 --size 1280x720
//! Render screenshot:
//!   cargo run --release --example bench_scene -- --shot docs/bench_scene.jpg --frames 45
//!
//! A/B feature switches:
//!   --no-clusters   --no-ibl   --no-post   --no-bloom   --no-fxaa
//!   --no-skin       --no-sort  --msaa      --lights <N>
#[allow(dead_code)]
mod common;
use common::*;
use glam::{Mat4, Quat, Vec3};
use trilit::particles::{Forces, Look, ParticlesId, Spawn};
use trilit::render::{Options, Post, Renderer, ToneMap, View, NPASS, PASSES};
use trilit::scene::{Env, Image, Light, Material, Part, Scene, Spot, Vertex};
use trilit::skin::{pack_skin_ext, Channel, ChannelPath, Clip, Interp, JointNode, Skin};
use trilit::world::PartId;

#[derive(Clone, Copy)]
struct Cfg {
    clusters: bool,
    ibl: bool,
    post: bool,
    bloom: bool,
    fxaa: bool,
    skin: bool,
    sort: bool,
    msaa: bool,
    lights: usize,
    headless_bench: Option<u32>,
    size: (u32, u32),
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
        lights: 128,
        headless_bench: None,
        size: (1280, 720),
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
            "--lights" => {
                if let Some(n) = it.next().and_then(|v| v.parse::<usize>().ok()) {
                    c.lights = n.min(128);
                }
            }
            "--headless-bench" => c.headless_bench = it.next().and_then(|v| v.parse().ok()),
            "--size" => {
                if let Some((w, h)) = it.next().and_then(|v| {
                    v.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
                }) {
                    c.size = (w, h);
                }
            }
            "--shot" | "--frames" | "--bench" => { let _ = it.next(); } // handled by common::run
            _ => {}
        }
    }
    c
}

fn normal_tile_img() -> Image {
    let n = 64u32;
    let mut rgba = Vec::with_capacity((n * n * 4) as usize);
    for y in 0..n {
        for x in 0..n {
            let u = (x as f32 / n as f32) * std::f32::consts::TAU * 2.0;
            let v = (y as f32 / n as f32) * std::f32::consts::TAU * 2.0;
            let nx = (u.cos() * 0.45).clamp(-1.0, 1.0);
            let ny = (v.cos() * 0.45).clamp(-1.0, 1.0);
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

fn orm_img() -> Image {
    let n = 64u32;
    let mut rgba = Vec::with_capacity((n * n * 4) as usize);
    for y in 0..n {
        for x in 0..n {
            let seam = ((x % 16 == 0) || (y % 16 == 0)) as u8;
            let ao = if seam != 0 { 85 } else { 255 };
            let rough = (38 + ((x * 3 + y) % 185)) as u8;
            let metal = if (y / 16) % 2 == 0 { 235 } else { 35 };
            rgba.extend_from_slice(&[ao, rough, metal, 255]);
        }
    }
    Image { w: n, h: n, rgba }
}

fn emissive_img() -> Image {
    let n = 64u32;
    let mut rgba = Vec::with_capacity((n * n * 4) as usize);
    for y in 0..n {
        for x in 0..n {
            let win = (x % 16 >= 5 && x % 16 <= 10) && (y % 16 >= 4 && y % 16 <= 11);
            let hash = (x / 16).wrapping_mul(37).wrapping_add((y / 16).wrapping_mul(17)) % 5;
            if win && hash != 0 {
                if hash == 1 { rgba.extend_from_slice(&[120, 200, 255, 255]); }
                else { rgba.extend_from_slice(&[255, 195, 105, 255]); }
            } else {
                rgba.extend_from_slice(&[0, 0, 0, 255]);
            }
        }
    }
    Image { w: n, h: n, rgba }
}

fn skinned_mast() -> (Vec<Vertex>, Vec<u32>, Skin, Clip) {
    let segs = 10usize;
    let r = 0.25f32;
    let mut v = Vec::new();
    let mut idx = Vec::new();
    for s in 0..=segs {
        let f = s as f32 / segs as f32;
        let z = f * 7.5;
        let (j0, j1, w1) = if f < 0.5 { (0u16, 1u16, f * 2.0) } else { (1u16, 2u16, (f - 0.5) * 2.0) };
        let ext = pack_skin_ext([j0, j1, 0, 0], [1.0 - w1, w1, 0.0, 0.0]);
        for k in 0..8usize {
            let a = k as f32 * std::f32::consts::TAU / 8.0;
            let (ca, sa) = (a.cos(), a.sin());
            v.push(Vertex {
                pos: [ca * r * (1.0 - 0.4 * f), sa * r * (1.0 - 0.4 * f), z],
                nrm: [ca, sa, 0.0],
                uv: [k as f32 / 8.0, f * 4.0],
                col: [1.0; 4],
                ext,
            });
        }
        if s < segs {
            let b0 = (s * 8) as u32;
            let b1 = ((s + 1) * 8) as u32;
            for k in 0..8u32 {
                let kn = (k + 1) % 8;
                idx.extend([b0 + k, b0 + kn, b1 + kn, b0 + k, b1 + kn, b1 + k]);
            }
        }
    }
    let skin = Skin {
        joints: vec![0, 1, 2],
        inverse_bind: vec![
            Mat4::IDENTITY,
            Mat4::from_translation(Vec3::new(0.0, 0.0, -2.5)),
            Mat4::from_translation(Vec3::new(0.0, 0.0, -5.0)),
        ],
        nodes: vec![
            JointNode::default(),
            JointNode { parent: Some(0), translation: [0.0, 0.0, 2.5], ..Default::default() },
            JointNode { parent: Some(1), translation: [0.0, 0.0, 2.5], ..Default::default() },
        ],
        mesh_node: None,
    };
    let q_a = Quat::from_rotation_y(0.42);
    let q_b = Quat::from_rotation_y(-0.42);
    let clip = Clip {
        name: "sway".into(),
        duration: 4.0,
        channels: vec![
            Channel {
                node: 1, path: ChannelPath::Rotation, interp: Interp::Linear,
                times: vec![0.0, 1.0, 2.0, 3.0, 4.0],
                values: [0.0, 0.0, 0.0, 1.0, q_a.x, q_a.y, q_a.z, q_a.w, 0.0, 0.0, 0.0, 1.0, q_b.x, q_b.y, q_b.z, q_b.w, 0.0, 0.0, 0.0, 1.0].to_vec(),
            },
            Channel {
                node: 2, path: ChannelPath::Rotation, interp: Interp::Linear,
                times: vec![0.0, 1.0, 2.0, 3.0, 4.0],
                values: [0.0, 0.0, 0.0, 1.0, q_a.x, q_a.y, q_a.z, q_a.w, 0.0, 0.0, 0.0, 1.0, q_b.x, q_b.y, q_b.z, q_b.w, 0.0, 0.0, 0.0, 1.0].to_vec(),
            },
        ],
    };
    (v, idx, skin, clip)
}

fn twilight() -> Env {
    Env {
        sun_dir: Vec3::new(-0.55, 0.65, 0.24).normalize().into(),
        sun: [0.65, 0.48, 0.34],
        hemi_sky: [0.09, 0.14, 0.26],
        hemi_ground: [0.03, 0.03, 0.04],
        shadow: true,
        shadow_half: 18.0,
        shadow_half2: 65.0,
        shadow_half3: 220.0,
        shadow_size: 1024,
        zenith: [0.025, 0.055, 0.14],
        horizon: [0.28, 0.18, 0.20],
        sun_disc: [3.2, 1.8, 0.9],
        sun_visible: 1.0,
        fog_mode: 2,
        fog: [0.16, 0.12, 0.16],
        fog_a: 0.0022,
        ..Env::default()
    }
}

struct BenchScene {
    cfg: Cfg,
    marks: Option<PartId>,
    masts: Option<PartId>,
    skin: Option<Skin>,
    clip: Option<Clip>,
    joints: Vec<Mat4>,
    lights: Vec<Light>,
    mats: Vec<Mat4>,
    smoke: Option<ParticlesId>,
    sparks: Option<ParticlesId>,
    last_t: f32,
}

impl Demo for BenchScene {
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
                tone_map: ToneMap::Aces,
                exposure: 1.05,
                bloom: if self.cfg.bloom { 0.22 } else { 0.0 },
                bloom_threshold: 1.0,
                fxaa: self.cfg.fxaa,
            };
        }
        opt
    }

    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default();
        sc.env = Some(twilight());
        sc.images.push(normal_tile_img()); // 0
        sc.images.push(orm_img());         // 1
        sc.images.push(emissive_img());    // 2

        // Vast lake surface reflecting sky & 128 dynamic lights
        let wv = vec![
            Vertex { pos: [-350.0, -350.0, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.0, 0.0], col: [4.0, 0.0, 0.0, 0.0], ext: [0.0; 4] },
            Vertex { pos: [ 350.0, -350.0, 0.0], nrm: [0.0, 0.0, 1.0], uv: [1.0, 0.0], col: [4.0, 0.0, 0.0, 0.0], ext: [0.0; 4] },
            Vertex { pos: [ 350.0,  350.0, 0.0], nrm: [0.0, 0.0, 1.0], uv: [1.0, 1.0], col: [4.0, 0.0, 0.0, 0.0], ext: [0.0; 4] },
            Vertex { pos: [-350.0,  350.0, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.0, 1.0], col: [4.0, 0.0, 0.0, 0.0], ext: [0.0; 4] },
        ];
        let mut water_mat = Material { base: [0.025, 0.06, 0.10, 1.0], mode: 5, blend: true, ..Default::default() };
        water_mat.swap = [1.0, 0.0];
        water_mat.imp = [0.05, 0.11, 0.15, 0.35];
        sc.parts.push(Part::new("lake", wv, vec![0, 1, 2, 0, 2, 3], water_mat, vec![Mat4::IDENTITY]));

        let (cv, ci) = cube();
        let (sv, si) = sphere(16);

        // Central concrete plaza & causeways
        let mut decks = vec![Mat4::from_scale_rotation_translation(Vec3::new(34.0, 34.0, 0.8), Quat::IDENTITY, Vec3::new(0.0, 0.0, 0.1))];
        for dir in [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y] {
            let sz = if dir.x != 0.0 { Vec3::new(80.0, 8.0, 0.6) } else { Vec3::new(8.0, 80.0, 0.6) };
            decks.push(Mat4::from_scale_rotation_translation(sz, Quat::IDENTITY, dir * 56.0 + Vec3::Z * 0.05));
        }
        sc.parts.push(Part::new(
            "plaza", cv.clone(), ci.clone(),
            Material { base: [0.46, 0.44, 0.42, 1.0], roughness: 0.72, normal_map: Some(0), normal_scale: 0.55, ao_map: Some(1), ao_strength: 0.6, ..Default::default() },
            decks,
        ));

        // 48 PBR towers arranged across inner plaza and outer skyline (stresses 3-cascade shadows + PBR + clusters)
        let mut towers = Vec::new();
        for ring in 0..3 {
            let count = 12 + ring * 6;
            let rad = 16.0 + ring as f32 * 28.0;
            for k in 0..count {
                let a = k as f32 * std::f32::consts::TAU / count as f32 + ring as f32 * 0.25;
                let h = 6.0 + ((k * 7 + ring * 13) % 9) as f32 * 2.8;
                let w = 2.6 + (k % 3) as f32 * 0.9;
                towers.push(Mat4::from_scale_rotation_translation(
                    Vec3::new(w, w, h),
                    Quat::from_rotation_z(a),
                    Vec3::new(a.cos() * rad, a.sin() * rad, h * 0.5),
                ));
            }
        }
        sc.parts.push(Part::new(
            "pbr_towers", cv.clone(), ci.clone(),
            Material {
                base: [0.78, 0.76, 0.74, 1.0],
                emissive: [2.8, 2.2, 1.4],
                metal: 1.0,
                roughness: 1.0,
                normal_map: Some(0),
                normal_scale: 1.0,
                mr_map: Some(1),
                ao_map: Some(1),
                ao_strength: 0.85,
                emissive_map: Some(2),
                ..Default::default()
            },
            towers,
        ));

        // 1,024 instanced metallic bollards across the plaza (stresses culling, instancing, shadows, PBR)
        let mut bollards = Vec::with_capacity(1024);
        let mut bcols = Vec::with_capacity(1024);
        for gy in 0..32 {
            for gx in 0..32 {
                let x = (gx as f32 - 15.5) * 2.0;
                let y = (gy as f32 - 15.5) * 2.0;
                let h = 0.6 + ((gx * 5 + gy * 11) % 7) as f32 * 0.14;
                bollards.push(Mat4::from_scale_rotation_translation(
                    Vec3::new(0.28, 0.28, h),
                    Quat::IDENTITY,
                    Vec3::new(x, y, 0.5 + h * 0.5),
                ));
                bcols.push([0.45 + 0.5 * (gx as f32 / 31.0), 0.5 + 0.4 * (gy as f32 / 31.0), 0.85]);
            }
        }
        let mut bp = Part::new(
            "bollards", cv, ci,
            Material { base: [1.0; 4], metal: 0.85, roughness: 0.22, ..Default::default() },
            bollards,
        );
        bp.icol = Some(bcols);
        sc.parts.push(bp);

        // Reflective IBL chrome spheres circling the center
        let mut orbs = Vec::new();
        for k in 0..8 {
            let a = k as f32 * std::f32::consts::TAU / 8.0;
            orbs.push(Mat4::from_scale_rotation_translation(
                Vec3::splat(1.8),
                Quat::IDENTITY,
                Vec3::new(a.cos() * 8.5, a.sin() * 8.5, 2.4),
            ));
        }
        sc.parts.push(Part::new(
            "ibl_chrome_orbs", sv.clone(), si.clone(),
            Material { base: [0.96, 0.96, 0.98, 1.0], metal: 1.0, roughness: 0.06, ..Default::default() },
            orbs,
        ));

        // 16 GPU-skinned 3-bone masts
        let (mv, mi, skin, clip) = skinned_mast();
        let mast_idx = sc.parts.len();
        let mut mast_inst = Vec::new();
        for k in 0..16 {
            let a = k as f32 * std::f32::consts::TAU / 16.0;
            mast_inst.push(Mat4::from_rotation_translation(
                Quat::from_rotation_z(a),
                Vec3::new(a.cos() * 12.5, a.sin() * 12.5, 0.45),
            ));
        }
        sc.parts.push(Part::new(
            "skinned_masts", mv, mi,
            Material { base: [0.92, 0.28, 0.16, 1.0], metal: 0.85, roughness: 0.20, ..Default::default() },
            mast_inst,
        ));
        sc.skins.push((mast_idx, skin.clone()));
        self.skin = Some(skin);
        self.clip = Some(clip);

        // Glowing marker spheres for active dynamic lights
        let n_marks = self.cfg.lights.max(1);
        let mut marks = Part::new(
            "marks", sv, si,
            Material { base: [3.2, 3.2, 3.2, 1.0], unlit: true, ..Default::default() },
            vec![Mat4::IDENTITY; n_marks],
        );
        marks.icol = Some((0..n_marks).map(|k| {
            let h = (k as f32 / n_marks as f32) * std::f32::consts::TAU;
            [0.55 + 0.45 * h.cos(), 0.55 + 0.45 * (h + 2.09).cos(), 0.55 + 0.45 * (h + 4.18).cos()]
        }).collect());
        sc.parts.push(marks);
        sc
    }

    fn setup(&mut self, r: &mut Renderer) {
        self.marks = r.part("marks");
        self.masts = r.part("skinned_masts");

        // Dense depth-sorted smoke plume
        let smoke = r.add_particles(
            1024,
            Look { size: [0.7, 2.6], color: [[0.85, 0.48, 0.25, 0.42], [0.22, 0.24, 0.30, 0.0]], lit: 0.7, soft: 0.5, ..Default::default() },
            Forces { accel: [0.0, 0.0, 1.2], wind: [1.1, 0.4, 0.0], drag: 0.65, ..Default::default() },
        );
        r.set_particle_sort(smoke, true);
        self.smoke = Some(smoke);

        // Scene depth-buffer colliding sparks
        let sparks = r.add_particles(
            2048,
            Look { size: [0.09, 0.04], color: [[7.0, 3.6, 1.0, 1.0], [1.2, 0.25, 0.0, 0.0]], stretch: 0.04, lit: 0.0, additive: true, ..Default::default() },
            Forces { accel: [0.0, 0.0, -9.81], ..Default::default() },
        );
        r.set_particle_depth_collision(sparks, 0.62);
        self.sparks = Some(sparks);
    }

    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        let dt = (t - self.last_t).clamp(0.0, 0.1);
        self.last_t = t;
        r.water = [t, 3.0, 1.4];

        if let (Some(id), Some(sk), Some(cl)) = (self.masts, &self.skin, &self.clip) {
            sk.pose(Some(cl), t, true, &mut self.joints);
            r.update_joints(id, &self.joints);
        }

        let n_total = self.cfg.lights;
        let n_spot = n_total.min(4);
        let n_point = n_total.saturating_sub(n_spot);
        self.lights.clear();
        self.mats.clear();
        for k in 0..n_point {
            let ring = k % 4;
            let rad = 10.0 + ring as f32 * 14.0;
            let spd = if ring % 2 == 0 { 0.24 } else { -0.18 };
            let a = t * spd + k as f32 * std::f32::consts::TAU / n_point.max(1) as f32;
            let p = Vec3::new(a.cos() * rad, a.sin() * rad, 1.8 + 1.4 * (t * 1.1 + k as f32).sin());
            let h = (k as f32 / n_total.max(1) as f32) * std::f32::consts::TAU;
            let col = [0.55 + 0.45 * h.cos(), 0.55 + 0.45 * (h + 2.09).cos(), 0.55 + 0.45 * (h + 4.18).cos()];
            self.lights.push(Light { pos: p.into(), color: col, intensity: 16.0, range: 16.0, spot: None, shadow: false });
            self.mats.push(Mat4::from_scale_rotation_translation(Vec3::splat(0.24), Quat::IDENTITY, p));
        }
        for s in 0..n_spot {
            let a = s as f32 * std::f32::consts::FRAC_PI_2 + 0.3;
            let pos = Vec3::new(a.cos() * 28.0, a.sin() * 28.0, 9.0);
            let sweep = (t * 0.55 + s as f32 * 1.5).sin() * 0.55;
            let dir = (-pos.truncate().normalize().extend(-0.32) + Vec3::new(-a.sin() * sweep, a.cos() * sweep, 0.0)).normalize();
            self.lights.push(Light {
                pos: pos.into(),
                color: [1.0, 0.94, 0.84],
                intensity: 380.0,
                range: 70.0,
                spot: Some(Spot { dir: dir.into(), inner: 0.16, outer: 0.34 }),
                shadow: true,
            });
            self.mats.push(Mat4::from_scale_rotation_translation(Vec3::splat(0.4), Quat::IDENTITY, pos));
        }
        r.set_lights(&self.lights);
        if let Some(id) = self.marks {
            if !self.mats.is_empty() { r.update_instances(id, 0, &self.mats); }
        }

        if let Some(sm) = self.smoke {
            let mut batch = Vec::with_capacity(3);
            for j in 0..3 {
                let a = t * 1.7 + j as f32 * 2.09;
                batch.push(Spawn { pos: [a.cos() * 4.0, a.sin() * 4.0, 1.0], vel: [a.cos() * 0.4, a.sin() * 0.4, 1.2], life: 3.5, size: 1.0 });
            }
            r.emit_particles(sm, &batch);
        }
        if let Some(sp) = self.sparks {
            let mut batch = Vec::with_capacity(12);
            for j in 0..12 {
                let a = t * 8.0 + j as f32 * 0.52;
                batch.push(Spawn { pos: [0.0, 0.0, 5.0], vel: [a.cos() * 5.0, a.sin() * 5.0, 3.8], life: 2.2, size: 1.0 });
            }
            r.emit_particles(sp, &batch);
        }
        r.advance_particles(dt);

        let orbit = t * 0.14;
        let eye = Vec3::new(orbit.cos() * 42.0 - 10.0, orbit.sin() * 42.0 - 30.0, 18.0 + (t * 0.2).sin() * 4.0);
        camera(r, eye, Vec3::new(0.0, 0.0, 3.0), 52.0)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = parse_cfg();
    let mut demo = BenchScene {
        cfg,
        marks: None,
        masts: None,
        skin: None,
        clip: None,
        joints: Vec::new(),
        lights: Vec::new(),
        mats: Vec::new(),
        smoke: None,
        sparks: None,
        last_t: 0.0,
    };
    if let Some(frames) = cfg.headless_bench {
        let mut opt = demo.options();
        opt.vsync = false;
        let mut r = Renderer::new_headless(cfg.size, &opt)?;
        let sc = demo.scene();
        r.set_scene(&sc);
        demo.setup(&mut r);
        let warmup = 30u32;
        let mut cpu_ms = Vec::with_capacity(frames as usize);
        let mut gpu_sum = [0.0f32; NPASS];
        let mut gpu_n = [0u32; NPASS];
        let mut gpu_tot = 0.0f32;
        let mut gpu_tot_n = 0u32;
        for k in 0..(warmup + frames) {
            let t = k as f32 / 60.0;
            let vw = demo.update(&mut r, t);
            let t0 = std::time::Instant::now();
            r.frame(Some(&vw), None, None)?;
            if k >= warmup {
                cpu_ms.push(t0.elapsed().as_secs_f32() * 1e3);
                if r.gpu_ms.is_finite() { gpu_tot += r.gpu_ms; gpu_tot_n += 1; }
                for (i, g) in r.gpu_pass.iter().enumerate() {
                    if g.is_finite() { gpu_sum[i] += *g; gpu_n[i] += 1; }
                }
            }
        }
        cpu_ms.sort_by(f32::total_cmp);
        let mean_cpu = cpu_ms.iter().sum::<f32>() / cpu_ms.len().max(1) as f32;
        let p95_cpu = cpu_ms.get(cpu_ms.len() * 95 / 100).copied().unwrap_or(0.0);
        let passes: Vec<String> = PASSES.iter().enumerate().filter(|(i, _)| gpu_n[*i] > 0)
            .map(|(i, p)| format!("{} {:.3}", p.name(), gpu_sum[i] / gpu_n[i] as f32)).collect();
        let mean_gpu = if gpu_tot_n > 0 { gpu_tot / gpu_tot_n as f32 } else { f32::NAN };
        println!(
            "bench_scene (headless, lights={}, clusters={}, ibl={}, post={}, bloom={}, fxaa={}, skin={}, sort={}, msaa={}):\n  {frames} frames | CPU record mean {mean_cpu:.3} ms (p95 {p95_cpu:.3} ms) | GPU total {mean_gpu:.3} ms ({:.1} fps)\n  GPU passes [ms]: {}\n  {}",
            cfg.lights, cfg.clusters, cfg.ibl, cfg.post, cfg.bloom, cfg.fxaa, cfg.skin, cfg.sort, cfg.msaa,
            if mean_gpu.is_finite() && mean_gpu > 0.0 { 1e3 / mean_gpu } else { 0.0 },
            passes.join(", "),
            r.info
        );
        return Ok(());
    }
    run("trilit: bench_scene (stress benchmark)", demo)
}
