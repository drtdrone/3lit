//! Cost of the ways to reflect things on a floor and on water: 360 lit boxes on a large flat surface, camera close above it, moving a little
//! every frame. Prints the median frame time (recording to GPU end) of each way, measured in turns so that clock changes hit all alike.
//!   cargo run --release --example reflection_cost -- [--shots <dir>] [--size 1600x900] [--rounds 4]
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};

const COLORS: [[f32; 3]; 6] = [[0.6, 0.08, 0.06], [0.08, 0.35, 0.6], [0.65, 0.5, 0.1], [0.1, 0.45, 0.15], [0.55, 0.55, 0.52], [0.3, 0.1, 0.45]];

fn cube() -> (Vec<Vertex>, Vec<u32>) {
    let (mut v, mut i) = (vec![], vec![]);
    for (n, a, b) in [(Vec3::X, Vec3::Y, Vec3::Z), (-Vec3::X, Vec3::Z, Vec3::Y), (Vec3::Y, Vec3::Z, Vec3::X), (-Vec3::Y, Vec3::X, Vec3::Z), (Vec3::Z, Vec3::X, Vec3::Y), (-Vec3::Z, Vec3::Y, Vec3::X)] {
        let k = v.len() as u32;
        for (s, t) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            v.push(Vertex { pos: ((n + a * s + b * t) * 0.5).into(), nrm: n.into(), uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] });
        }
        i.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
    }
    (v, i)
}

fn scene(water: bool) -> Scene {
    let mut sc = Scene { env: Some(Env::default()), ..Default::default() };
    let q = |x: f32, y: f32| Vertex { pos: [x, y, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.0; 2], col: if water { [8.0, 0.0, 0.0, 0.0] } else { [1.0; 4] }, ext: [0.0; 4] };
    let surface = if water { Material { base: [0.01, 0.02, 0.03, 1.0], blend: true, double: true, mode: 5, swap: [1.0, 0.0], imp: [0.01, 0.02, 0.03, 0.7], layer: 1, ..Default::default() } }
        else { Material { base: [0.12, 0.12, 0.13, 1.0], roughness: 0.1, ..Default::default() } };
    sc.parts.push(Part::new("surface", vec![q(-300.0, -100.0), q(300.0, -100.0), q(300.0, 500.0), q(-300.0, 500.0)], vec![0, 1, 2, 0, 2, 3], surface, vec![Mat4::IDENTITY]));
    let (cv, ci) = cube();
    for (c, col) in COLORS.iter().enumerate() {
        let at = (0..360usize).filter(|i| i % 6 == c).map(|i| {
            let h = 3.0 + ((i * 7919) % 97) as f32 / 97.0 * 22.0;
            Mat4::from_translation(Vec3::new(((i % 20) as f32 - 9.5) * 9.0, (i / 20) as f32 * 9.0 + 14.0, h / 2.0)) * Mat4::from_scale(Vec3::new(4.0, 4.0, h))
        }).collect();
        sc.parts.push(Part::new(&format!("boxes{c}"), cv.clone(), ci.clone(), Material { base: [col[0], col[1], col[2], 1.0], roughness: 0.7, ..Default::default() }, at));
    }
    sc
}

fn main() {
    let arg = |k: &str| std::env::args().skip_while(|a| a != k).nth(1);
    let size = arg("--size").and_then(|s| s.split_once('x').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))).unwrap_or((1600u32, 900u32));
    let rounds: usize = arg("--rounds").and_then(|s| s.parse().ok()).unwrap_or(4);
    let shots = arg("--shots").map(std::path::PathBuf::from);
    let mut opt = Options::default();
    opt.tune.msaa = Some(false);
    opt.diag.gpu_sync = true;
    let mut r = Renderer::new_headless(size, &opt).expect("renderer");
    r.set_scene_copy(true);
    let view = |k: usize| {
        let (eye, at) = (Vec3::new((k as f32 * 0.1).sin() * 0.5, -12.0, 3.0), Vec3::new(0.0, 20.0, 2.0));
        let proj = Mat4::perspective_infinite_reverse_rh(55f32.to_radians(), size.0 as f32 / size.1 as f32, 0.5);
        View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y: 55f32.to_radians() }
    };
    // (name, water, screen-space steps, planar pass)
    for (water, ways) in [(false, vec![("floor off", 0, false), ("floor ssr 16", 16, false), ("floor ssr 32", 32, false), ("floor ssr 64", 64, false)]),
        (true, vec![("water sky only", 0, false), ("water ssr 16", 16, false), ("water ssr 32", 32, false), ("water planar", 0, true)])] {
        r.set_scene(&scene(water));
        let mut ms = vec![vec![]; ways.len()];
        let mut k = 0;
        for round in 0..rounds {
            for (i, &(name, steps, planar)) in ways.iter().enumerate() {
                if water { r.set_water_ssr(steps); r.set_water_reflection(planar.then_some(0.0)); } else { r.set_glossy_ssr(steps); }
                // blocks of 30 frames, the first one to settle
                for block in 0..7 {
                    let t = std::time::Instant::now();
                    for _ in 0..30 { k += 1; r.frame(Some(&view(k)), None, None).expect("frame"); }
                    if block > 0 { ms[i].push(t.elapsed().as_secs_f64() * 1e3 / 30.0); }
                }
                if let (Some(d), 0) = (&shots, round) {
                    r.frame(Some(&view(0)), None, None).expect("frame");
                    r.frame(Some(&view(0)), None, Some(&d.join(format!("3lit_{}.png", name.replace(' ', "_"))))).expect("shot");
                }
            }
        }
        let mut base = 0.0;
        for (i, w) in ways.iter().enumerate() {
            ms[i].sort_by(f64::total_cmp);
            let m = ms[i][ms[i].len() / 2];
            if i == 0 { base = m; }
            println!("{:<16} {m:.2} ms (+{:.2})", w.0, m - base);
        }
    }
}
