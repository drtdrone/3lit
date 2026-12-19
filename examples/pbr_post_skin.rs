//! Showcase of the renderer improvements:
//! - Clustered Forward+ (48 dynamic point lights + shadowed spotlight) with water specular reflections
//! - Mode 0 PBR maps (procedural normal, metallic-roughness, AO, emissive) + GGX specular
//! - GPU skeletal skinning (3-bone animated mast via `skin::Skin` + `update_joints`)
//! - GPU bitonic depth-sorted smoke + scene depth-buffer bouncing sparks
//! - HDR post-processing (quarter-res Bloom, ACES tone mapping, FXAA) + `set_scene_copy(true)`
//!
//!   cargo run --release --example pbr_post_skin
//!   cargo run --release --example pbr_post_skin -- --shot showcase.png
mod common;
use common::*;
use glam::{Mat4, Quat, Vec3};
use trilit::particles::{Forces, Look, ParticlesId, Spawn};
use trilit::render::{Options, Post, Renderer, ToneMap, View};
use trilit::scene::{Env, Image, Light, Material, Part, Scene, Spot, Vertex};
use trilit::skin::{pack_skin_ext, Channel, ChannelPath, Clip, Interp, JointNode, Skin};
use trilit::world::PartId;

const LAMPS: usize = 48;

struct Showcase {
    marks: Option<PartId>,
    mast: Option<PartId>,
    skin: Option<Skin>,
    clip: Option<Clip>,
    joints: Vec<Mat4>,
    lights: Vec<Light>,
    mats: Vec<Mat4>,
    smoke: Option<ParticlesId>,
    sparks: Option<ParticlesId>,
    last_t: f32,
}

/// Procedural brick/tile tangent-space normal map (64x64 linear).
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

/// Procedural ORM texture (R = AO, G = roughness gradient, B = metallic bands).
fn orm_img() -> Image {
    let n = 64u32;
    let mut rgba = Vec::with_capacity((n * n * 4) as usize);
    for y in 0..n {
        for x in 0..n {
            let edge = ((x % 16 == 0) || (y % 16 == 0)) as u8;
            let ao = if edge != 0 { 90 } else { 255 };
            let rough = (40 + ((x * 3) % 180)) as u8;
            let metal = if (y / 16) % 2 == 0 { 235 } else { 30 };
            rgba.extend_from_slice(&[ao, rough, metal, 255]);
        }
    }
    Image { w: n, h: n, rgba }
}

/// Procedural emissive window/strip pattern (sRGB).
fn emissive_img() -> Image {
    let n = 64u32;
    let mut rgba = Vec::with_capacity((n * n * 4) as usize);
    for y in 0..n {
        for x in 0..n {
            let strip = (x % 16 >= 6 && x % 16 <= 9) && (y % 16 >= 5 && y % 16 <= 10);
            if strip { rgba.extend_from_slice(&[255, 190, 90, 255]); }
            else { rgba.extend_from_slice(&[0, 0, 0, 255]); }
        }
    }
    Image { w: n, h: n, rgba }
}

/// 3-bone articulated segmented mast (12 segments from z = 0..4.5 m).
fn skinned_mast() -> (Vec<Vertex>, Vec<u32>, Skin, Clip) {
    let segs = 12usize;
    let r = 0.22f32;
    let mut v = Vec::new();
    let mut idx = Vec::new();
    for s in 0..=segs {
        let f = s as f32 / segs as f32;
        let z = f * 4.5;
        let (j0, j1, w1) = if f < 0.5 { (0u16, 1u16, f * 2.0) } else { (1u16, 2u16, (f - 0.5) * 2.0) };
        let ext = pack_skin_ext([j0, j1, 0, 0], [1.0 - w1, w1, 0.0, 0.0]);
        for k in 0..8usize {
            let a = k as f32 * std::f32::consts::TAU / 8.0;
            let (ca, sa) = (a.cos(), a.sin());
            v.push(Vertex {
                pos: [ca * r * (1.0 - 0.35 * f), sa * r * (1.0 - 0.35 * f), z],
                nrm: [ca, sa, 0.0],
                uv: [k as f32 / 8.0, f * 3.0],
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
            Mat4::from_translation(Vec3::new(0.0, 0.0, -1.5)),
            Mat4::from_translation(Vec3::new(0.0, 0.0, -3.0)),
        ],
        nodes: vec![
            JointNode::default(),
            JointNode { parent: Some(0), translation: [0.0, 0.0, 1.5], ..Default::default() },
            JointNode { parent: Some(1), translation: [0.0, 0.0, 1.5], ..Default::default() },
        ],
        mesh_node: None,
    };
    let q_a = Quat::from_rotation_y(0.45);
    let q_b = Quat::from_rotation_y(-0.45);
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

fn dusk() -> Env {
    Env {
        sun_dir: Vec3::new(-0.5, 0.75, 0.08).normalize().into(),
        sun: [0.12, 0.08, 0.06],
        hemi_sky: [0.04, 0.06, 0.12],
        hemi_ground: [0.015, 0.015, 0.02],
        shadow: false,
        zenith: [0.015, 0.025, 0.06],
        horizon: [0.14, 0.09, 0.11],
        sun_disc: [0.9, 0.5, 0.25],
        ..Env::default()
    }
}

impl Demo for Showcase {
    fn options(&self) -> Options {
        let mut opt = Options::default();
        opt.tune.scene_copy = true;
        opt.tune.post = Post {
            tone_map: ToneMap::Aces,
            exposure: 1.0,
            bloom: 0.28,
            bloom_threshold: 1.0,
            fxaa: true,
        };
        opt
    }

    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default();
        sc.env = Some(dusk());
        sc.images.push(normal_tile_img()); // 0: normal
        sc.images.push(orm_img());         // 1: ORM (AO + roughness + metal)
        sc.images.push(emissive_img());    // 2: emissive strips

        // Dusk lake with dynamic light GGX reflections
        let wv = vec![
            Vertex { pos: [-80.0, -80.0, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.0, 0.0], col: [3.0, 0.0, 0.0, 0.0], ext: [0.0; 4] },
            Vertex { pos: [ 80.0, -80.0, 0.0], nrm: [0.0, 0.0, 1.0], uv: [1.0, 0.0], col: [3.0, 0.0, 0.0, 0.0], ext: [0.0; 4] },
            Vertex { pos: [ 80.0,  80.0, 0.0], nrm: [0.0, 0.0, 1.0], uv: [1.0, 1.0], col: [3.0, 0.0, 0.0, 0.0], ext: [0.0; 4] },
            Vertex { pos: [-80.0,  80.0, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.0, 1.0], col: [3.0, 0.0, 0.0, 0.0], ext: [0.0; 4] },
        ];
        let mut water_mat = Material { base: [0.03, 0.07, 0.11, 1.0], mode: 5, blend: true, ..Default::default() };
        water_mat.swap = [1.0, 0.0];
        water_mat.imp = [0.06, 0.12, 0.16, 0.35];
        sc.parts.push(Part::new("lake", wv, vec![0, 1, 2, 0, 2, 3], water_mat, vec![Mat4::IDENTITY]));

        // Central stone dock + PBR metallic/normal/AO/emissive pillars
        let (cv, ci) = cube();
        sc.parts.push(Part::new(
            "dock", cv.clone(), ci.clone(),
            Material { base: [0.45, 0.43, 0.40, 1.0], roughness: 0.65, normal_map: Some(0), normal_scale: 0.6, ao_map: Some(1), ao_strength: 0.6, ..Default::default() },
            vec![Mat4::from_scale_rotation_translation(Vec3::new(10.0, 10.0, 0.5), Quat::IDENTITY, Vec3::new(0.0, 0.0, 0.1))],
        ));
        let mut pillars = Vec::new();
        for a in [-4.0f32, 4.0] {
            for b in [-4.0f32, 4.0] {
                pillars.push(Mat4::from_scale_rotation_translation(Vec3::new(0.9, 0.9, 3.6), Quat::IDENTITY, Vec3::new(a, b, 2.0)));
            }
        }
        sc.parts.push(Part::new(
            "pbr_pillars", cv, ci,
            Material {
                base: [0.85, 0.78, 0.68, 1.0],
                emissive: [3.5, 2.2, 0.8],
                metal: 1.0,
                roughness: 1.0,
                normal_map: Some(0),
                normal_scale: 1.0,
                mr_map: Some(1),
                ao_map: Some(1),
                ao_strength: 0.8,
                emissive_map: Some(2),
                ..Default::default()
            },
            pillars,
        ));

        // 3-bone GPU-skinned swaying mast in the center
        let (mv, mi, skin, clip) = skinned_mast();
        let mast_idx = sc.parts.len();
        sc.parts.push(Part::new(
            "mast", mv, mi,
            Material { base: [0.85, 0.25, 0.18, 1.0], metal: 0.8, roughness: 0.25, ..Default::default() },
            vec![Mat4::from_translation(Vec3::new(0.0, 0.0, 0.35))],
        ));
        sc.skins.push((mast_idx, skin.clone()));
        self.skin = Some(skin);
        self.clip = Some(clip);

        // HDR glowing lamp markers for 48 clustered dynamic lights
        let (sv, si) = sphere(10);
        let mut marks = Part::new(
            "marks", sv, si,
            Material { base: [3.0, 3.0, 3.0, 1.0], unlit: true, ..Default::default() },
            vec![Mat4::IDENTITY; LAMPS],
        );
        marks.icol = Some((0..LAMPS).map(|k| {
            let h = (k as f32 / LAMPS as f32) * std::f32::consts::TAU;
            [0.55 + 0.45 * h.cos(), 0.55 + 0.45 * (h + 2.09).cos(), 0.55 + 0.45 * (h + 4.18).cos()]
        }).collect());
        sc.parts.push(marks);
        sc
    }

    fn setup(&mut self, r: &mut Renderer) {
        self.marks = r.part("marks");
        self.mast = r.part("mast");
        // Depth-sorted warm smoke rising above the dock
        let smoke = r.add_particles(
            256,
            Look { size: [0.4, 1.6], color: [[0.9, 0.5, 0.25, 0.55], [0.2, 0.22, 0.28, 0.0]], lit: 0.6, soft: 0.4, ..Default::default() },
            Forces { accel: [0.0, 0.0, 0.8], wind: [0.6, 0.2, 0.0], drag: 0.7, ..Default::default() },
        );
        r.set_particle_sort(smoke, true);
        self.smoke = Some(smoke);
        // Sparks colliding with the scene depth buffer
        let sparks = r.add_particles(
            512,
            Look { size: [0.08, 0.03], color: [[6.0, 3.0, 0.8, 1.0], [1.0, 0.2, 0.0, 0.0]], stretch: 0.04, lit: 0.0, additive: true, ..Default::default() },
            Forces { accel: [0.0, 0.0, -9.81], ..Default::default() },
        );
        r.set_particle_depth_collision(sparks, 0.6);
        self.sparks = Some(sparks);
    }

    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        let dt = (t - self.last_t).clamp(0.0, 0.1);
        self.last_t = t;
        r.water = [t, 2.5, 1.2];

        // Animate 3-bone GPU-skinned mast
        if let (Some(id), Some(sk), Some(cl)) = (self.mast, &self.skin, &self.clip) {
            sk.pose(Some(cl), t, true, &mut self.joints);
            r.update_joints(id, &self.joints);
        }

        // 48 clustered dynamic point lights orbiting over the water + 1 sweeping shadowed spot
        self.lights.clear();
        self.mats.clear();
        for k in 0..LAMPS {
            let ring = if k < 24 { 7.5 } else { 15.0 };
            let dir = if k < 24 { 0.35 } else { -0.22 };
            let a = t * dir + k as f32 * std::f32::consts::TAU / 24.0;
            let p = Vec3::new(a.cos() * ring, a.sin() * ring, 1.4 + 0.7 * (t * 1.3 + k as f32).sin());
            let h = (k as f32 / LAMPS as f32) * std::f32::consts::TAU;
            let col = [0.55 + 0.45 * h.cos(), 0.55 + 0.45 * (h + 2.09).cos(), 0.55 + 0.45 * (h + 4.18).cos()];
            self.lights.push(Light { pos: p.into(), color: col, intensity: 14.0, range: 14.0, spot: None, shadow: false });
            self.mats.push(Mat4::from_scale_rotation_translation(Vec3::splat(0.18), Quat::IDENTITY, p));
        }
        let sweep = (t * 0.6).sin() * 0.55;
        self.lights.push(Light {
            pos: [0.0, -16.0, 5.0],
            color: [1.0, 0.95, 0.85],
            intensity: 350.0,
            range: 45.0,
            spot: Some(Spot { dir: [sweep.sin(), sweep.cos(), -0.35], inner: 0.15, outer: 0.32 }),
            shadow: true,
        });
        r.set_lights(&self.lights);
        if let Some(id) = self.marks { r.update_instances(id, 0, &self.mats); }

        if let Some(sm) = self.smoke {
            r.emit_particles(sm, &[Spawn { pos: [0.0, 0.0, 0.7], vel: [(t * 3.1).sin() * 0.3, (t * 2.7).cos() * 0.3, 0.8], life: 3.0, size: 1.0 }]);
        }
        if let Some(sp) = self.sparks {
            let mut batch = Vec::with_capacity(4);
            for j in 0..4 {
                let a = t * 7.0 + j as f32 * 1.57;
                batch.push(Spawn { pos: [0.0, 0.0, 3.8], vel: [a.cos() * 3.0, a.sin() * 3.0, 2.5], life: 2.0, size: 1.0 });
            }
            r.emit_particles(sp, &batch);
        }
        r.advance_particles(dt);

        camera(r, Vec3::new(-11.0, -18.0, 8.5), Vec3::new(0.0, 0.0, 1.5), 52.0)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run("trilit: pbr + clustered lights + skinning + hdr post", Showcase {
        marks: None, mast: None, skin: None, clip: None,
        joints: Vec::new(), lights: Vec::new(), mats: Vec::new(),
        smoke: None, sparks: None, last_t: 0.0,
    })
}
