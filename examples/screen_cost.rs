//! Cost of a delayed camera feed on a controller screen: a block town seen by the pilot, and the same town seen by a drone's camera drawn into a
//! 640 × 360 screen, delayed 150 ms through a ring of screens and shown 1:1 in a rectangle of the overlay. Time runs at 60 frames per second.
//! Prints the median frame time (recording to GPU end) of each way, measured in turns so that clock changes hit all alike.
//!   cargo run --release --example screen_cost -- [--shots <dir>] [--size 1600x900] [--rounds 4]
//! --shots also writes the drone's view drawn directly at the delayed moment and one feed frame to each side of it, and compares the feed with them.
use glam::{Mat4, Vec3};
use trilit::overlay::{Draw, Frame, TexId, Vertex as UiVertex};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};
use trilit::screens::ScreenId;

const COLORS: [[f32; 3]; 6] = [[0.6, 0.08, 0.06], [0.08, 0.35, 0.6], [0.65, 0.5, 0.1], [0.1, 0.45, 0.15], [0.55, 0.55, 0.52], [0.3, 0.1, 0.45]];
const FEED: [u32; 2] = [640, 360];
const DELAY: f64 = 0.15;
/// Longest delay an application would offer (500 ms at 30 Hz) and a spare
const RING: usize = 17;
/// Centre of the shadow box: the middle of the town
const FOCUS: Vec3 = Vec3::new(0.0, 80.0, 0.0);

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

/// `n` boxes in rows of 20 on a 9 m grid, `split` = every box its own part with its own mesh
fn scene(n: usize, split: bool) -> Scene {
    // One shadow map over the whole town: the feed uses the pilot's, so it must reach where the drone flies
    let sun_dir = Vec3::new(-2.0, -3.0, 3.0).normalize().into();
    let mut sc = Scene { env: Some(Env { sun_dir, shadow_half: 140.0, shadow_far: 400.0, ..Default::default() }), ..Default::default() };
    let q = |x: f32, y: f32| Vertex { pos: [x, y, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] };
    sc.parts.push(Part::new("ground", vec![q(-300.0, -100.0), q(300.0, -100.0), q(300.0, 500.0), q(-300.0, 500.0)], vec![0, 1, 2, 0, 2, 3],
        Material { base: [0.12, 0.12, 0.13, 1.0], roughness: 0.9, ..Default::default() }, vec![Mat4::IDENTITY]));
    let (cv, ci) = cube();
    let at = |i: usize| {
        let h = 3.0 + ((i * 7919) % 97) as f32 / 97.0 * 22.0;
        Mat4::from_translation(Vec3::new(((i % 20) as f32 - 9.5) * 9.0, (i / 20) as f32 * 9.0 + 14.0, h / 2.0)) * Mat4::from_scale(Vec3::new(4.0, 4.0, h))
    };
    let mat = |c: usize| Material { base: [COLORS[c][0], COLORS[c][1], COLORS[c][2], 1.0], roughness: 0.7, ..Default::default() };
    if split { for i in 0..n { sc.parts.push(Part::new(&format!("box{i}"), cv.clone(), ci.clone(), mat(i % 6), vec![at(i)])); } }
    else { for c in 0..6 { sc.parts.push(Part::new(&format!("boxes{c}"), cv.clone(), ci.clone(), mat(c), (0..n).filter(|i| i % 6 == c).map(at).collect())); } }
    sc
}

fn look(eye: Vec3, at: Vec3, fov: f32, size: (u32, u32)) -> View {
    let fov_y = fov.to_radians();
    let proj = Mat4::perspective_infinite_reverse_rh(fov_y, size.0 as f32 / size.1 as f32, 0.5);
    View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: FOCUS, fov_y }
}
/// The drone flies a circle over the town (16 s a round) looking ahead and down
fn drone(t: f64) -> View {
    let a = (t * std::f64::consts::TAU / 16.0) as f32;
    let eye = Vec3::new(a.cos() * 50.0, 80.0 + a.sin() * 50.0, 32.0);
    look(eye, eye + Vec3::new(-a.sin(), a.cos(), -0.35), 70.0, (FEED[0], FEED[1]))
}

struct Feed { ring: Vec<(ScreenId, f64)>, shown: ScreenId, next: usize, last: f64 }
impl Feed {
    /// One new frame if 1/`hz` has passed, then the overlay texture of the newest frame at least DELAY old.
    /// `copy`: through the shown screen (needed when a material shows the feed) instead of showing the ring screen itself
    fn step(&mut self, r: &mut Renderer, t: f64, hz: f64, copy: bool) -> TexId {
        let new = self.last < 0.0 || t - self.last >= 1.0 / hz - 1e-4;
        if new {
            let s = &mut self.ring[self.next];
            r.render_screen(s.0, &drone(t));
            s.1 = t;
            self.last = t;
            self.next = (self.next + 1) % self.ring.len();
        }
        let taken = || self.ring.iter().enumerate().filter(|(_, s)| s.1 >= 0.0);
        let late = taken().filter(|(_, s)| s.1 <= t - DELAY + 1e-9).max_by(|a, b| a.1.1.total_cmp(&b.1.1));
        let k = late.or_else(|| taken().min_by(|a, b| a.1.1.total_cmp(&b.1.1))).expect("a feed frame").0;
        if !copy { return TexId(10 + k as u64); }
        if new { r.copy_screen(self.ring[k].0, self.shown); }
        TexId(2)
    }
    fn reset(&mut self) { for s in &mut self.ring { s.1 = -1.0; } self.last = -1.0; }
}

/// Mean difference per channel of two RGB images [0..255]
fn diff(a: &[u8], b: &[u8]) -> f64 { a.iter().zip(b).map(|(x, y)| x.abs_diff(*y) as f64).sum::<f64>() / a.len() as f64 }
fn rgb(p: &std::path::Path) -> image::RgbImage { image::open(p).expect("picture").to_rgb8() }

fn main() {
    let arg = |k: &str| std::env::args().skip_while(|a| a != k).nth(1);
    let size = arg("--size").and_then(|s| s.split_once('x').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))).unwrap_or((1600u32, 900u32));
    let rounds: usize = arg("--rounds").and_then(|s| s.parse().ok()).unwrap_or(4);
    let shots = arg("--shots").map(std::path::PathBuf::from);
    let mut opt = Options::default();
    opt.tune.msaa = Some(false);
    opt.diag.gpu_sync = true;
    let mut r = Renderer::new_headless(size, &opt).expect("renderer");
    let (x0, y0) = (size.0 as f32 - FEED[0] as f32 - 24.0, size.1 as f32 - FEED[1] as f32 - 24.0);
    let (x1, y1) = (x0 + FEED[0] as f32, y0 + FEED[1] as f32);
    let quad = [([x0, y0], [0.0, 0.0]), ([x1, y0], [1.0, 0.0]), ([x1, y1], [1.0, 1.0]), ([x0, y1], [0.0, 1.0])].map(|(pos, uv)| UiVertex { pos, uv, color: [255; 4] });
    let pilot = |k: usize| look(Vec3::new((k as f32 * 0.1).sin() * 0.5, -12.0, 3.0), Vec3::new(0.0, 20.0, 2.0), 55.0, size);
    let ring = (0..RING).map(|k| { let s = r.add_screen(FEED); r.screen_in_overlay(s, TexId(10 + k as u64)); (s, -1.0) }).collect();
    let shown = r.add_screen(FEED);
    r.screen_in_overlay(shown, TexId(2));
    let mut feed = Feed { ring, shown, next: 0, last: -1.0 };
    let mut k = 0usize;
    let frame = |r: &mut Renderer, feed: &mut Feed, k: usize, way: Option<(f64, bool)>, shot: Option<&std::path::Path>| {
        let tex = way.map(|(hz, copy)| feed.step(r, k as f64 / 60.0, hz, copy));
        let draws = [Draw { tex: tex.unwrap_or(TexId(2)), clip: [0.0, 0.0, size.0 as f32, size.1 as f32], indices: 0..6, base_vertex: 0 }];
        let ui = Frame { verts: &quad, indices: &[0, 1, 2, 0, 2, 3], draws: &draws, writes: &[], free: &[], scale: 1.0 };
        r.frame(Some(&pilot(k)), tex.is_some().then_some(ui), shot).expect("frame");
    };
    let ways = [("no feed", None), ("feed 30 Hz", Some((30.0, false))), ("feed 30 Hz, copy", Some((30.0, true))), ("feed 60 Hz", Some((60.0, false)))];
    // What an empty frame and waiting for it cost, contained in every number below
    r.set_scene(&Scene::default());
    let empty = |r: &mut Renderer| { let t = std::time::Instant::now(); for k in 0..300 { r.frame(Some(&pilot(k)), None, None).expect("frame"); } t.elapsed().as_secs_f64() * 1e3 / 300.0 };
    empty(&mut r);
    println!("empty frame {:.2} ms", empty(&mut r));
    for (label, n, split) in [("360 boxes in 6 parts", 360, false), ("1200 boxes in 1200 parts", 1200, true)] {
        r.set_scene(&scene(n, split));
        let mut ms = vec![vec![]; ways.len()];
        for _ in 0..rounds {
            for (i, &(_, way)) in ways.iter().enumerate() {
                feed.reset();
                // blocks of 30 frames, the first one to settle
                for block in 0..7 {
                    let t = std::time::Instant::now();
                    for _ in 0..30 { k += 1; frame(&mut r, &mut feed, k, way, None); }
                    if block > 0 { ms[i].push(t.elapsed().as_secs_f64() * 1e3 / 30.0); }
                }
            }
        }
        println!("{label}");
        let mut base = 0.0;
        for (i, w) in ways.iter().enumerate() {
            ms[i].sort_by(f64::total_cmp);
            let m = ms[i][ms[i].len() / 2];
            if i == 0 { base = m; }
            println!("  {:<18} {m:.2} ms (+{:.2})", w.0, m - base);
        }
        if let (Some(d), false) = (&shots, split) {
            // Frame 60: the newest feed frame at least 150 ms old was taken at frame 50 (feed frames fall on even frames)
            feed.reset();
            for j in 0..60 { frame(&mut r, &mut feed, j, ways[1].1, None); }
            let p = d.join("3lit_feed.png");
            frame(&mut r, &mut feed, 60, ways[1].1, Some(&p));
            let got = image::imageops::crop_imm(&rgb(&p), x0 as u32, y0 as u32, FEED[0], FEED[1]).to_image();
            // The reference: the drone's camera as the main view of a renderer of the feed's size
            let mut small = Renderer::new_headless((FEED[0], FEED[1]), &opt).expect("renderer");
            small.set_scene(&scene(n, split));
            for j in [48, 50, 52] {
                let (v, p) = (drone(j as f64 / 60.0), d.join(format!("3lit_direct_{j}.png")));
                small.frame(Some(&v), None, None).expect("frame");
                small.frame(Some(&v), None, Some(&p)).expect("shot");
                println!("  feed against the direct view at frame {j}: {:.3}/255", diff(got.as_raw(), rgb(&p).as_raw()));
            }
        }
    }
}
