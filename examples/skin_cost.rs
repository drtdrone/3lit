//! Cost of a shoal of skinned fish, 31 bones each, every fish in its own pose and moving: a part per fish against one part per kind whose instances
//! take poses of their own (`set_part_palettes`), and against the same fish bent by a shader hook without bones (`ext_pose`).
//! Prints the median frame time (recording to GPU end) of each way, measured in turns so that clock changes hit all alike, and the time spent
//! handing over poses and places. --lod lets far fish be drawn with fewer triangles.
//!   cargo run --release --example skin_cost -- [--fish 128] [--lod] [--shots <dir>] [--size 1600x900] [--rounds 4]
use glam::{Mat4, Vec3};
use trilit::ext::{ShaderExt, DEFAULT_HOOKS};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};
use trilit::skin::pack_skin_ext;
use trilit::world::{PartDesc, PartId};

const BONES: usize = 31;
const KINDS: usize = 8;
const RINGS: usize = 49;
const SEGS: usize = 32;
const COLORS: [[f32; 3]; KINDS] = [[0.85, 0.3, 0.05], [0.1, 0.3, 0.75], [0.8, 0.7, 0.1], [0.15, 0.5, 0.2], [0.7, 0.7, 0.68], [0.45, 0.12, 0.55], [0.75, 0.1, 0.12], [0.1, 0.55, 0.6]];
/// The bones' bend in the vertex shader: values = (phase, strength)
const HOOK: &str = "fn ext_pose(v: VIn) -> VIn {
  var o = v;
  if (v.m2.w == 0.0) { return o; }
  let k = 0.5 - v.pos.x;
  let a = v.m1.w - k * 6.0;
  o.pos.y += v.m2.w * k * k * sin(a);
  let s = v.m2.w * (2.0 * k * sin(a) - 6.0 * k * k * cos(a));
  o.nrm = normalize(vec3<f32>(v.nrm.x + s * v.nrm.y, v.nrm.y, v.nrm.z));
  return o;
}";

/// A fish 1 m long, nose at +X: rings of an ellipse, each following the two bones around it
fn fish() -> (Vec<Vertex>, Vec<u32>) {
    let (mut v, mut i) = (vec![], vec![]);
    let radius = |t: f32| 0.16 * (t * std::f32::consts::PI).sin().max(0.0).powf(0.7) + 0.01;
    for r in 0..RINGS {
        let t = r as f32 / (RINGS - 1) as f32;
        let (b, slope) = (t * (BONES - 1) as f32, (radius((t + 0.01).min(1.0)) - radius((t - 0.01).max(0.0))) / 0.02);
        let b0 = (b as usize).min(BONES - 2);
        for s in 0..=SEGS {
            let a = s as f32 / SEGS as f32 * std::f32::consts::TAU;
            let (y, z) = (a.cos() * 0.45, a.sin());
            let f = b - b0 as f32;
            v.push(Vertex { pos: [0.5 - t, y * radius(t), z * radius(t)], nrm: Vec3::new(slope, a.cos() / 0.45, a.sin()).normalize().into(), uv: [0.0; 2], col: [1.0; 4],
                ext: pack_skin_ext([b0 as _, (b0 + 1) as _, 0, 0], [1.0 - f, f, 0.0, 0.0]) });
            let k = v.len() - 1;
            if r > 0 && s > 0 {
                let (p, q) = (k as u32 - 1, k as u32 - 1 - (SEGS as u32 + 1));
                i.extend([q, p, q + 1, q + 1, p, p + 1]);
            }
        }
    }
    (v, i)
}
fn phase(n: usize, t: f32) -> f32 { t * 7.0 + n as f32 * 1.7 }
/// Joint matrices of fish `n`: each bone turns a little against the one before, more towards the tail
fn pose(n: usize, t: f32, out: &mut [Mat4]) {
    let step = 1.0 / (BONES - 1) as f32;
    let mut w = Mat4::from_translation(Vec3::X * 0.5);
    for (k, m) in out.iter_mut().enumerate() {
        if k > 0 { w *= Mat4::from_translation(Vec3::X * -step); }
        w *= Mat4::from_rotation_z(0.075 * (phase(n, t) - k as f32 * 0.2).sin() * k as f32 * step);
        *m = w * Mat4::from_translation(Vec3::X * (k as f32 * step - 0.5));
    }
}
fn place(n: usize, t: f32) -> Mat4 {
    let (x, y, z) = ((n % 16) as f32 - 7.5, (n / 16 % 8) as f32, (n / 128) as f32);
    Mat4::from_translation(Vec3::new(x * 1.3 + (t * 0.6 + n as f32).sin() * 0.2, y * 1.5, 0.8 + z * 0.8 + (n * 37 % 11) as f32 * 0.12)) * Mat4::from_rotation_z((t * 0.4 + n as f32).sin() * 0.4)
}

#[derive(Clone, Copy, PartialEq)]
enum Way { Rigid, Parts, Palettes, Hook }
struct Shoal { way: Way, ids: Vec<PartId>, mats: Vec<Mat4>, joints: Vec<Mat4>, vals: Vec<[f32; 2]>, per: usize }
impl Shoal {
    fn new(r: &mut Renderer, way: Way, n: usize, lod: bool) -> Self {
        let q = |x: f32, y: f32| Vertex { pos: [x, y, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] };
        let ground = Part::new("ground", vec![q(-60.0, -60.0), q(60.0, -60.0), q(60.0, 60.0), q(-60.0, 60.0)], vec![0, 1, 2, 0, 2, 3], Material { base: [0.5, 0.45, 0.35, 1.0], roughness: 0.9, ..Default::default() }, vec![Mat4::IDENTITY]);
        r.set_scene(&Scene { parts: vec![ground], env: Some(Env { sun_dir: Vec3::new(-2.0, -3.0, 5.0).normalize().into(), shadow_half: 16.0, shadow_far: 80.0, ..Default::default() }), ..Default::default() });
        let (v, i) = fish();
        let (parts, per) = if way == Way::Parts { (n, 1) } else { (KINDS, n / KINDS) };
        let mut s = Self { way, ids: vec![], mats: vec![Mat4::IDENTITY; n], joints: vec![Mat4::IDENTITY; n * BONES], vals: vec![[0.0; 2]; n], per };
        for p in 0..parts {
            let c = COLORS[p * per / (n / KINDS)];
            let mut part = Part::new(&format!("fish{p}"), v.clone(), i.clone(), Material { base: [c[0], c[1], c[2], 1.0], roughness: 0.5, ..Default::default() }, (0..per).map(|k| place(p * per + k, 0.0)).collect());
            part.lod_auto = lod;
            let id = r.add_part(PartDesc { part, images: vec![] }).expect("part");
            if matches!(way, Way::Parts | Way::Palettes) {
                assert!(r.set_part_palettes(id, BONES, per), "joints");
                r.update_instance_palettes(id, 0, &(0..per as u32).collect::<Vec<_>>());
            }
            s.ids.push(id);
        }
        s
    }
    fn step(&mut self, r: &mut Renderer, t: f32) {
        for (n, m) in self.mats.iter_mut().enumerate() { *m = place(n, t); }
        match self.way {
            Way::Rigid => {}
            Way::Hook => for (n, v) in self.vals.iter_mut().enumerate() { *v = [phase(n, t), 0.12]; },
            _ => for (n, j) in self.joints.chunks_mut(BONES).enumerate() { pose(n, t, j); },
        }
        for (p, &id) in self.ids.iter().enumerate() {
            let a = p * self.per..(p + 1) * self.per;
            r.update_instances(id, 0, &self.mats[a.clone()]);
            match self.way {
                Way::Rigid => {}
                Way::Hook => r.update_instance_values(id, 0, &self.vals[a]),
                _ => r.update_joints_of(id, 0, &self.joints[a.start * BONES..a.end * BONES]),
            }
        }
    }
}

fn main() {
    let arg = |k: &str| std::env::args().skip_while(|a| a != k).nth(1);
    let size = arg("--size").and_then(|s| s.split_once('x').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))).unwrap_or((1600u32, 900u32));
    let rounds: usize = arg("--rounds").and_then(|s| s.parse().ok()).unwrap_or(4);
    let n: usize = arg("--fish").and_then(|s| s.parse().ok()).unwrap_or(128);
    let lod = std::env::args().any(|a| a == "--lod");
    let shots = arg("--shots").map(std::path::PathBuf::from);
    assert!(n > 0 && n % KINDS == 0, "--fish takes a multiple of {KINDS}");
    let (eye, at, fov_y) = (Vec3::new(0.0, -9.0, 6.0), Vec3::new(0.0, 4.0, 1.0), 55f32.to_radians());
    let view = View { view_proj: Mat4::perspective_infinite_reverse_rh(fov_y, size.0 as f32 / size.1 as f32, 0.1) * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: Vec3::new(0.0, 5.0, 0.0), fov_y };
    println!("{n} fish of {KINDS} kinds, {} triangles each, {BONES} bones, {}x{}", fish().1.len() / 3, size.0, size.1);
    let ways = [("rigid", Way::Rigid), ("a part per fish", Way::Parts), ("a part per kind", Way::Palettes), ("shader hook", Way::Hook)];
    let mut all: Vec<(Renderer, Shoal, Vec<f64>, Vec<f64>)> = ways.iter().map(|&(_, way)| {
        let mut opt = Options::default();
        opt.tune.msaa = Some(false);
        opt.diag.gpu_sync = true;
        opt.max_joints = (n * BONES) as _;
        if way == Way::Hook { opt.ext = Some(ShaderExt { name: "swim".into(), wgsl: format!("{DEFAULT_HOOKS}\n{HOOK}"), bindings: vec![], blend_modes: vec![] }); }
        let mut r = Renderer::new_headless(size, &opt).expect("renderer");
        let s = Shoal::new(&mut r, way, n, lod);
        (r, s, vec![], vec![])
    }).collect();
    let mut k = 0usize;
    for _ in 0..rounds {
        for (r, s, ms, up) in &mut all {
            // blocks of 30 frames, the first one to settle
            for block in 0..7 {
                let (t, mut u) = (std::time::Instant::now(), 0.0);
                for _ in 0..30 {
                    k += 1;
                    let t = std::time::Instant::now();
                    s.step(r, k as f32 / 60.0);
                    u += t.elapsed().as_secs_f64();
                    r.frame(Some(&view), None, None).expect("frame");
                }
                if block > 0 { ms.push(t.elapsed().as_secs_f64() * 1e3 / 30.0); up.push(u * 1e3 / 30.0); }
            }
        }
    }
    let med = |v: &mut Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
    let base = med(&mut all[0].2);
    for ((name, _), (r, s, ms, up)) in ways.iter().zip(&mut all) {
        let m = med(ms);
        println!("  {name:<16} {m:.2} ms (+{:.2}), poses and places {:.2} ms, {:?} draws in view and shadow", m - base, med(up), (r.draw_stats().0, r.draw_stats().1));
        if let Some(d) = &shots { for j in 0..3 { s.step(r, 1.0); r.frame(Some(&view), None, (j == 2).then_some(d.join(format!("3lit_{}.png", name.replace(' ', "_"))).as_path())).expect("shot"); } }
    }
}
