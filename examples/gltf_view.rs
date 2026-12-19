//! Opens a glTF 2.0 file (`.glb` or `.gltf`, feature `gltf`) and orbits it under a studio/evening sky.
//! Without a file it opens the bundled `examples/assets/demo.gltf` (crates, a glass pyramid, a spot and a point light).
//! Lights from `KHR_lights_punctual` are used as dynamic lights; the first spot casts shadows.
//! Skinned models automatically play their first skeletal animation clip (`model.skins` + `model.clips`).
//!   cargo run --release --example gltf_view -- path/to/model.glb
//!   cargo run --release --example gltf_view -- --shot gltf.png
mod common;
use common::*;
use glam::{Mat4, Vec3};
use trilit::render::{Options, Post, Renderer, ToneMap, View};
use trilit::scene::{Env, Light, Scene};
use trilit::skin::{Clip, Skin};
use trilit::world::PartId;

struct SkinnedPart {
    name: String,
    id: Option<PartId>,
    skin: Skin,
    joints: Vec<Mat4>,
}

struct Viewer {
    lights: Vec<Light>,
    skins: Vec<SkinnedPart>,
    clips: Vec<Clip>,
    center: Vec3,
    radius: f32,
}

impl Demo for Viewer {
    fn options(&self) -> Options {
        let mut opt = Options::default();
        opt.tune.post = Post { tone_map: ToneMap::Agx, exposure: 1.05, bloom: 0.14, bloom_threshold: 1.0, fxaa: true };
        opt
    }
    fn scene(&mut self) -> Scene {
        let path = args().file.unwrap_or_else(|| concat!(env!("CARGO_MANIFEST_DIR"), "/examples/assets/demo.gltf").into());
        let model = match trilit::gltf::load(&path) { Ok(m) => m, Err(e) => { eprintln!("{e}"); std::process::exit(1) } };
        for w in &model.warnings { eprintln!("note: {w}"); }
        // Frame the camera on the bounds of every placed vertex (evaluating rest/first-frame skinning when skinned).
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        let first_clip = model.clips.iter().max_by(|a, b| a.duration.total_cmp(&b.duration));
        let mut tmp_j = Vec::new();
        for (pi, p) in model.parts.iter().enumerate() {
            let sk = model.skins.iter().find(|(i, _)| *i == pi).map(|(_, s)| s);
            if let Some(s) = sk { s.pose(first_clip, 0.0, true, &mut tmp_j); }
            for m in &p.instances {
                for pr in &p.prims {
                    for v in &pr.verts {
                        let mut pos = Vec3::from(v.pos);
                        if sk.is_some() {
                            let unpack = |f: f32| (f.floor() as usize, (f - f.floor()) * 2.0);
                            let (j0, w0) = unpack(v.ext[0]); let (j1, w1) = unpack(v.ext[1]);
                            let (j2, w2) = unpack(v.ext[2]); let (j3, w3) = unpack(v.ext[3]);
                            let gm = |j: usize| tmp_j.get(j).copied().unwrap_or(Mat4::IDENTITY);
                            let sm = gm(j0) * w0 + gm(j1) * w1 + gm(j2) * w2 + gm(j3) * w3;
                            pos = sm.transform_point3(pos);
                        }
                        let q = m.transform_point3(pos);
                        lo = lo.min(q);
                        hi = hi.max(q);
                    }
                }
            }
        }
        if lo.x > hi.x { lo = Vec3::ZERO; hi = Vec3::ZERO; }
        self.center = (lo + hi) * 0.5;
        self.radius = ((hi - lo).length() * 0.5).max(0.5);
        self.lights = model.lights.clone();
        if let Some(s) = self.lights.iter_mut().find(|l| l.spot.is_some()) { s.shadow = true; }
        self.skins = model.skins.iter().map(|(pi, sk)| SkinnedPart {
            name: model.parts[*pi].name.clone(),
            id: None,
            skin: sk.clone(),
            joints: vec![Mat4::IDENTITY; sk.joints.len()],
        }).collect();
        self.clips = model.clips.clone();
        if !self.skins.is_empty() {
            let dur = self.clips.iter().map(|c| c.duration).fold(0.0f32, f32::max);
            println!("loaded {}: {} parts, {} skins ({} joints), {} clips ({dur:.2}s)",
                path.display(), model.parts.len(), self.skins.len(), self.skins[0].skin.joints.len(), self.clips.len());
        }
        let mut sc = Scene::default();
        let d = Vec3::new(-0.5, 0.6, 0.45).normalize();
        let bright = !self.skins.is_empty() && self.lights.is_empty();
        sc.env = Some(if bright {
            Env {
                sun_dir: d.into(),
                sun: [2.2, 2.05, 1.9],
                hemi_sky: [0.55, 0.62, 0.72],
                hemi_ground: [0.22, 0.20, 0.19],
                zenith: [0.16, 0.26, 0.44],
                horizon: [0.58, 0.64, 0.72],
                shadow_half: (self.radius * 3.0).max(4.0),
                shadow_far: (self.radius * 12.0).max(20.0),
                ..Env::default()
            }
        } else {
            Env {
                sun_dir: d.into(),
                sun: [0.35, 0.3, 0.26],
                hemi_sky: [0.12, 0.15, 0.22],
                hemi_ground: [0.04, 0.04, 0.045],
                zenith: [0.05, 0.08, 0.2],
                horizon: [0.35, 0.3, 0.32],
                sun_disc: [2.0, 1.6, 1.2],
                ..Env::default()
            }
        });
        if bright {
            // Subtle shadow-receiving studio floor under standalone skinned characters
            let s = self.radius * 8.0;
            let z0 = lo.z;
            let n = [0.0, 0.0, 1.0];
            let fv = vec![
                trilit::scene::Vertex { pos: [-s, -s, z0], nrm: n, uv: [0.0, 0.0], col: [1.0; 4], ext: [0.0; 4] },
                trilit::scene::Vertex { pos: [ s, -s, z0], nrm: n, uv: [1.0, 0.0], col: [1.0; 4], ext: [0.0; 4] },
                trilit::scene::Vertex { pos: [ s,  s, z0], nrm: n, uv: [1.0, 1.0], col: [1.0; 4], ext: [0.0; 4] },
                trilit::scene::Vertex { pos: [-s,  s, z0], nrm: n, uv: [0.0, 1.0], col: [1.0; 4], ext: [0.0; 4] },
            ];
            sc.parts.push(trilit::scene::Part::new(
                "studio_floor",
                fv,
                vec![0, 1, 2, 0, 2, 3],
                trilit::scene::Material { base: [0.32, 0.34, 0.37, 1.0], roughness: 0.65, ..Default::default() },
                vec![Mat4::IDENTITY],
            ));
        }
        model.add_to(&mut sc, Mat4::IDENTITY);
        sc
    }
    fn setup(&mut self, r: &mut Renderer) {
        for sp in &mut self.skins {
            sp.id = r.part(&sp.name);
        }
    }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        let clip = self.clips.iter().max_by(|a, b| a.duration.total_cmp(&b.duration));
        for sp in &mut self.skins {
            if let Some(id) = sp.id {
                sp.skin.pose(clip, t, true, &mut sp.joints);
                r.update_joints(id, &sp.joints);
            }
        }
        r.set_lights(&self.lights);
        orbit(r, self.center, self.radius * 2.6, self.radius * 0.2, 36.0, t * 0.6)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run("trilit: glTF viewer", Viewer { lights: vec![], skins: vec![], clips: vec![], center: Vec3::ZERO, radius: 1.0 })
}
