//! Shared helpers for the examples: simple shapes, a camera, and a runner that opens a window
//! or, with `--shot out.png`, renders a fixed number of frames headless and saves the last one.
//!
//! Every example accepts:
//!   --shot <file.png>   render headless and save the last frame (no window)
//!   --frames <n>        frames to render in headless mode (default 120)
//!   --size <w>x<h>      image or window size in pixels (default 1280x720)
//!   --bench <s>         window without display sync, fixed 1/60 s steps: after 2 s of warm-up, measure s seconds,
//!                       print frame time and per-pass GPU time, then close
#![allow(dead_code)]

use glam::{Mat4, Vec3};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Scene, Vertex};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

/// What an example provides. Coordinates are ENU (x east, y north, z up), metres.
pub trait Demo {
    /// Renderer options (quality, scene copy, shader extension …).
    fn options(&self) -> Options { Options { vsync: true, ..Options::default() } }
    /// The scene handed to `Renderer::set_scene`.
    fn scene(&mut self) -> Scene;
    /// Called once after `set_scene` (look up part handles, add clouds or grass …).
    fn setup(&mut self, _r: &mut Renderer) {}
    /// Called every frame with the time in seconds. Returns the camera.
    fn update(&mut self, r: &mut Renderer, t: f32) -> View;
    /// Draws one frame. Override to pass a 2D overlay.
    fn draw(&mut self, r: &mut Renderer, view: &View, shot: Option<&std::path::Path>) -> Result<(), trilit::Error> { r.frame(Some(view), None, shot) }
}

/// `file` = first argument that is not an option (for examples that open a file)
pub struct Args { pub shot: Option<PathBuf>, pub seq: Option<PathBuf>, pub every: u32, pub frames: u32, pub size: (u32, u32), pub file: Option<PathBuf>, pub bench: Option<f32> }

pub fn args() -> Args {
    let mut a = Args { shot: None, seq: None, every: 4, frames: 120, size: (1280, 720), file: None, bench: None };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        match k.as_str() {
            "--shot" => a.shot = it.next().map(PathBuf::from),
            "--seq" => a.seq = it.next().map(PathBuf::from),
            "--every" => a.every = it.next().and_then(|v| v.parse().ok()).unwrap_or(a.every).max(1),
            "--frames" => a.frames = it.next().and_then(|v| v.parse().ok()).unwrap_or(a.frames),
            "--size" => if let Some((w, h)) = it.next().and_then(|v| v.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))) { a.size = (w, h) },
            other if !other.starts_with("--") && a.file.is_none() => a.file = Some(PathBuf::from(other)),
            "--bench" => a.bench = it.next().and_then(|v| v.parse().ok()),
            "--scale" | "--sun" | "--view" | "--water" => { it.next(); } // read by the examples that use them
            "--no-feed" | "--no-rocks" | "--flat" => {} // live_screens, rocky_shore, ground_textures
            other => eprintln!("unknown argument: {other}"),
        }
    }
    a
}

/// Runs a demo: headless with `--shot`, otherwise in a window (Esc closes).
pub fn run<D: Demo + 'static>(title: &str, mut demo: D) -> Result<(), Box<dyn std::error::Error>> {
    let a = args();
    if a.shot.is_some() || a.seq.is_some() {
        let mut r = Renderer::new_headless(a.size, &Options { vsync: false, ..demo.options() })?;
        let sc = demo.scene();
        r.set_scene(&sc);
        demo.setup(&mut r);
        if let Some(dir) = &a.seq { std::fs::create_dir_all(dir)?; }
        let mut saved = 0u32;
        for k in 0..a.frames {
            let t = k as f32 / 60.0;
            let view = demo.update(&mut r, t);
            let last = k + 1 == a.frames;
            let path = if let Some(dir) = &a.seq {
                if k % a.every == 0 {
                    let p = dir.join(format!("{saved:04}.png"));
                    saved += 1;
                    Some(p)
                } else { None }
            } else if last {
                a.shot.clone()
            } else { None };
            demo.draw(&mut r, &view, path.as_deref())?;
        }
        if let Some(shot) = &a.shot { println!("saved {}", shot.display()); }
        if let Some(dir) = &a.seq { println!("saved {saved} frames to {}", dir.display()); }
        return Ok(());
    }
    let el = EventLoop::new()?;
    let mut app = App { title: title.into(), size: a.size, demo, win: None, r: None, t0: Instant::now(), err: None, bench: a.bench.map(|s| Bench { secs: s, n: 0, last: None, gaps: Vec::with_capacity(65536), gpu: [0.0; trilit::render::NPASS], gpu_n: [0; trilit::render::NPASS] }) };
    el.run_app(&mut app)?;
    app.err.map_or(Ok(()), Err)
}

struct App<D: Demo> { title: String, size: (u32, u32), demo: D, win: Option<Arc<Window>>, r: Option<Renderer>, t0: Instant, err: Option<Box<dyn std::error::Error>>, bench: Option<Bench> }

/// --bench: frame gaps after warm-up and summed per-pass GPU times
struct Bench { secs: f32, n: u32, last: Option<Instant>, gaps: Vec<f32>, gpu: [f32; trilit::render::NPASS], gpu_n: [u32; trilit::render::NPASS] }

impl Bench {
    /// Records one frame; true when the measurement is over (prints the result)
    fn frame(&mut self, r: &Renderer, since_start: f32) -> bool {
        self.n += 1;
        let now = Instant::now();
        if since_start > 2.0 {
            if let Some(l) = self.last { self.gaps.push((now - l).as_secs_f32() * 1e3); }
            for (k, g) in r.gpu_pass.iter().enumerate() { if g.is_finite() { self.gpu[k] += g; self.gpu_n[k] += 1; } }
        }
        self.last = Some(now);
        if since_start < 2.0 + self.secs || self.gaps.is_empty() { return false; }
        self.gaps.sort_by(f32::total_cmp);
        let mean = self.gaps.iter().sum::<f32>() / self.gaps.len() as f32;
        let p95 = self.gaps[self.gaps.len() * 95 / 100];
        let passes: Vec<String> = trilit::render::PASSES.iter().enumerate().filter(|(k, _)| self.gpu_n[*k] > 0)
            .map(|(k, p)| format!("{} {:.3}", p.name(), self.gpu[k] / self.gpu_n[k] as f32)).collect();
        let (rw, rh) = r.render_size();
        println!("bench: {} frames, mean {mean:.3} ms ({:.1} fps), p95 {p95:.3} ms | GPU ms: {} | scene {rw}x{rh} | {}", self.gaps.len(), 1e3 / mean, passes.join(", "), r.info);
        true
    }
}

impl<D: Demo> ApplicationHandler for App<D> {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.win.is_some() { return; }
        let attrs = Window::default_attributes().with_title(&self.title).with_inner_size(winit::dpi::PhysicalSize::new(self.size.0, self.size.1));
        let w = match el.create_window(attrs) { Ok(w) => Arc::new(w), Err(e) => { self.err = Some(e.into()); el.exit(); return; } };
        let opt = if self.bench.is_some() { trilit::render::Options { vsync: false, ..self.demo.options() } } else { self.demo.options() };
        match Renderer::new_window(w.clone(), &opt) {
            Ok(mut r) => { let sc = self.demo.scene(); r.set_scene(&sc); self.demo.setup(&mut r); self.r = Some(r); }
            Err(e) => { self.err = Some(e.into()); el.exit(); return; }
        }
        self.win = Some(w);
        self.t0 = Instant::now();
    }
    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, ev: WindowEvent) {
        match ev {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::KeyboardInput { event: KeyEvent { logical_key: Key::Named(NamedKey::Escape), state: ElementState::Pressed, .. }, .. } => el.exit(),
            WindowEvent::Resized(s) => if let Some(r) = &mut self.r { r.resize(s.width, s.height) },
            WindowEvent::RedrawRequested => if let Some(r) = &mut self.r {
                let wall = self.t0.elapsed().as_secs_f32();
                let t = match &self.bench { Some(b) => b.n as f32 / 60.0, None => wall };
                let view = self.demo.update(r, t);
                if let Err(e) = self.demo.draw(r, &view, None) { self.err = Some(e.into()); el.exit(); }
                if let Some(b) = &mut self.bench { if b.frame(r, wall) { el.exit(); } }
            },
            _ => {}
        }
    }
    fn about_to_wait(&mut self, _el: &ActiveEventLoop) { if let Some(w) = &self.win { w.request_redraw(); } }
}

/// Camera looking from `eye` at `at`. The renderer expects a reverse-Z infinite projection.
pub fn camera(r: &Renderer, eye: Vec3, at: Vec3, fov_deg: f32) -> View {
    let fov_y = fov_deg.to_radians();
    let proj = Mat4::perspective_infinite_reverse_rh(fov_y, r.aspect(), 0.05);
    View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y }
}

/// Camera circling `at` at `radius` and `height`, one turn every `period` seconds.
pub fn orbit(r: &Renderer, at: Vec3, radius: f32, height: f32, period: f32, t: f32) -> View {
    let a = t / period * std::f32::consts::TAU;
    camera(r, at + Vec3::new(a.cos() * radius, a.sin() * radius, height), at, 55.0)
}

fn vtx(p: Vec3, n: Vec3, uv: [f32; 2]) -> Vertex { Vertex { pos: p.into(), nrm: n.into(), uv, col: [1.0; 4], ext: [0.0; 4] } }

/// Unit cube centred on the origin.
pub fn cube() -> (Vec<Vertex>, Vec<u32>) {
    let (mut v, mut i) = (vec![], vec![]);
    for (n, a, b) in [(Vec3::X, Vec3::Y, Vec3::Z), (-Vec3::X, Vec3::Z, Vec3::Y), (Vec3::Y, Vec3::Z, Vec3::X), (-Vec3::Y, Vec3::X, Vec3::Z), (Vec3::Z, Vec3::X, Vec3::Y), (-Vec3::Z, Vec3::Y, Vec3::X)] {
        let k = v.len() as u32;
        for (s, t) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] { v.push(vtx((n + a * s + b * t) * 0.5, n, [(s + 1.0) * 0.5, (t + 1.0) * 0.5])); }
        i.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
    }
    (v, i)
}

/// Flat square in the xy plane, side 1, centred on the origin, facing +z, split into n × n quads.
pub fn plane(n: u32) -> (Vec<Vertex>, Vec<u32>) {
    let (mut v, mut i) = (vec![], vec![]);
    for b in 0..=n { for a in 0..=n {
        let (u, w) = (a as f32 / n as f32, b as f32 / n as f32);
        v.push(vtx(Vec3::new(u - 0.5, w - 0.5, 0.0), Vec3::Z, [u, w]));
    } }
    for b in 0..n { for a in 0..n {
        let k = b * (n + 1) + a;
        i.extend([k, k + 1, k + n + 2, k, k + n + 2, k + n + 1]);
    } }
    (v, i)
}

/// UV sphere of radius 0.5.
pub fn sphere(seg: u32) -> (Vec<Vertex>, Vec<u32>) {
    let rings = seg / 2;
    let (mut v, mut i) = (vec![], vec![]);
    for r in 0..=rings { for s in 0..=seg {
        let (th, ph) = (r as f32 / rings as f32 * std::f32::consts::PI, s as f32 / seg as f32 * std::f32::consts::TAU);
        let n = Vec3::new(th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos());
        v.push(vtx(n * 0.5, n, [s as f32 / seg as f32, r as f32 / rings as f32]));
    } }
    for r in 0..rings { for s in 0..seg {
        let k = r * (seg + 1) + s;
        i.extend([k, k + seg + 1, k + seg + 2, k, k + seg + 2, k + 1]);
    } }
    (v, i)
}

/// Linear colour from sRGB hex.
pub fn rgb(hex: u32) -> [f32; 4] {
    let c = |x: u32| { let s = x as f32 / 255.0; if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) } };
    [c(hex >> 16 & 255), c(hex >> 8 & 255), c(hex & 255), 1.0]
}

/// Small deterministic random numbers (no extra dependency).
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    pub fn f(&mut self) -> f32 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; (self.0 >> 40) as f32 / (1u64 << 24) as f32 }
    pub fn range(&mut self, a: f32, b: f32) -> f32 { a + (b - a) * self.f() }
}

fn hash(x: i32, y: i32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    ((h ^ (h >> 13)) >> 8) as f32 / (1u32 << 24) as f32
}
/// Smooth noise, 0..1
pub fn noise(x: f32, y: f32) -> f32 {
    let (i, j) = (x.floor(), y.floor());
    let s = |t: f32| t * t * (3.0 - 2.0 * t);
    let (fx, fy) = (s(x - i), s(y - j));
    let v = |a: i32, b: i32| hash(i as i32 + a, j as i32 + b);
    (v(0, 0) * (1.0 - fx) + v(1, 0) * fx) * (1.0 - fy) + (v(0, 1) * (1.0 - fx) + v(1, 1) * fx) * fy
}
/// The same with finer and finer detail
pub fn fbm(x: f32, y: f32) -> f32 { noise(x, y) * 0.5 + noise(x * 2.03 + 7.1, y * 2.03) * 0.27 + noise(x * 4.1, y * 4.1 + 3.7) * 0.15 + noise(x * 8.3 + 1.9, y * 8.3) * 0.08 }
pub fn smooth(a: f32, b: f32, x: f32) -> f32 { let t = ((x - a) / (b - a)).clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) }
