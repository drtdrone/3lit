//! Live screens. The camera stands with the pilot and watches a drone fly a circle over a block town:
//! - the drone's FPV camera is drawn into a 640 × 360 screen 30 times a second, delayed 150 ms through a ring of screens,
//!   and shown in a rectangle of the 2D overlay (a radio controller's screen), with a small OSD drawn over the feed;
//! - an instrument panel standing in the scene shows an attitude indicator drawn with overlay triangles into its screen.
//!   cargo run --release --example live_screens
//!   cargo run --release --example live_screens -- --shot live_screens.png
//!   cargo run --release --example live_screens -- --bench 10 [--no-feed]   (frame time with and without the camera feed)
mod common;
use common::*;
use glam::{Mat4, Quat, Vec3};
use trilit::overlay::{Draw, Frame, TexId, TexWrite, Vertex as UiVertex};
use trilit::render::{Renderer, View};
use trilit::scene::{Material, Part, Scene, Vertex};
use trilit::screens::ScreenId;
use trilit::world::PartDesc;

const FEED: [u32; 2] = [640, 360];
const FEED_HZ: f32 = 30.0;
const DELAY: f32 = 0.15;
/// Ring length: frames within the delay plus one spare
const RING: usize = (DELAY * FEED_HZ) as usize + 2;
const PANEL: [u32; 2] = [256, 256];
const WHITE: TexId = TexId(1);
const FEED_TEX: TexId = TexId(2);
/// Drone circle: centre, radius [m], height [m], period [s]
const CIRCLE: (Vec3, f32, f32, f32) = (Vec3::new(0.0, 40.0, 0.0), 30.0, 14.0, 16.0);

struct Live {
    feed_on: bool,
    ring: Vec<(ScreenId, f32)>,
    next: usize,
    last_feed: f32,
    shown: Option<ScreenId>,
    panel: Option<ScreenId>,
    drone: Option<trilit::world::PartId>,
    pose: (Vec3, Quat),
    verts: Vec<UiVertex>,
    idx: Vec<u32>,
    made_tex: bool,
}

/// Panel of one face in the x-z plane facing −y (u along +x, v down)
fn panel_mesh() -> (Vec<Vertex>, Vec<u32>) {
    let n = [0.0, -1.0, 0.0];
    let v = [(-0.5, -0.5, 0.0, 1.0), (0.5, -0.5, 1.0, 1.0), (0.5, 0.5, 1.0, 0.0), (-0.5, 0.5, 0.0, 0.0)]
        .map(|(x, z, u, t)| Vertex { pos: [x, 0.0, z], nrm: n, uv: [u, t], col: [1.0; 4], ext: [0.0; 4] });
    (v.to_vec(), vec![0, 1, 2, 0, 2, 3])
}

/// Drone pose on the circle at time t: position and attitude (heading along the path, banked into the turn)
fn drone_pose(t: f32) -> (Vec3, Quat) {
    let (c, r, h, period) = CIRCLE;
    let w = std::f32::consts::TAU / period;
    let a = t * w;
    let pos = c + Vec3::new(a.cos() * r, a.sin() * r, h);
    let heading = a + std::f32::consts::FRAC_PI_2;
    let bank = ((w * w * r) / 9.81).atan();
    (pos, Quat::from_rotation_z(heading) * Quat::from_rotation_x(-bank) * Quat::from_rotation_y(0.08))
}

impl Live {
    fn quad(&mut self, p: [[f32; 2]; 4], uv: [[f32; 2]; 4], c: [u8; 4]) {
        let b = self.verts.len() as u32;
        for k in 0..4 { self.verts.push(UiVertex { pos: p[k], uv: uv[k], color: c }); }
        self.idx.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    fn rect(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, c: [u8; 4]) { self.quad([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], [[0.5; 2]; 4], c); }
    /// Line from a to b, `w` wide
    fn line(&mut self, a: [f32; 2], b: [f32; 2], w: f32, c: [u8; 4]) {
        let d = [b[0] - a[0], b[1] - a[1]];
        let l = (d[0] * d[0] + d[1] * d[1]).sqrt().max(1e-6);
        let n = [-d[1] / l * w * 0.5, d[0] / l * w * 0.5];
        self.quad([[a[0] + n[0], a[1] + n[1]], [b[0] + n[0], b[1] + n[1]], [b[0] - n[0], b[1] - n[1]], [a[0] - n[0], a[1] - n[1]]], [[0.5; 2]; 4], c);
    }
    /// Attitude indicator in a 256 × 256 screen: sky and ground split by the horizon, pitch ladder, fixed aircraft mark
    fn attitude(&mut self, bank: f32, pitch: f32) {
        let (cx, cy, k) = (128.0, 128.0, 4.0); // pixels per degree of pitch
        let (s, c) = bank.sin_cos();
        let rot = |x: f32, y: f32| [cx + x * c - y * s, cy + x * s + y * c];
        let y0 = pitch.to_degrees() * k;
        let big = 400.0;
        let sky = [rot(-big, y0 - big), rot(big, y0 - big), rot(big, y0), rot(-big, y0)];
        let gnd = [rot(-big, y0), rot(big, y0), rot(big, y0 + big), rot(-big, y0 + big)];
        self.quad(sky, [[0.5; 2]; 4], [40, 110, 200, 255]);
        self.quad(gnd, [[0.5; 2]; 4], [120, 80, 40, 255]);
        self.line(rot(-big, y0), rot(big, y0), 2.0, [255; 4]);
        for d in [-20.0f32, -10.0, 10.0, 20.0] {
            let y = y0 - d * k;
            let half = if d.abs() > 15.0 { 30.0 } else { 20.0 };
            self.line(rot(-half, y), rot(half, y), 2.0, [255; 4]);
        }
        let ac = [255, 200, 40, 255];
        self.line([cx - 50.0, cy], [cx - 14.0, cy], 4.0, ac);
        self.line([cx + 14.0, cy], [cx + 50.0, cy], 4.0, ac);
        self.rect(cx - 3.0, cy - 3.0, cx + 3.0, cy + 3.0, ac);
    }
    fn white_writes(&mut self) -> Vec<TexWrite<'static>> {
        static W: [u8; 4] = [255; 4];
        if self.made_tex { return vec![]; }
        self.made_tex = true;
        vec![TexWrite { id: WHITE, full: Some([1, 1]), pos: [0, 0], size: [1, 1], rgba: &W, linear: false }]
    }
}

impl Demo for Live {
    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default();
        let (pv, pi) = plane(1);
        sc.parts.push(Part::new("ground", pv, pi, Material { base: rgb(0x7d8b6a), ..Default::default() }, vec![Mat4::from_scale(Vec3::new(600.0, 600.0, 1.0))]));
        let (cv, ci) = cube();
        let mut rng = Rng::new(7);
        let boxes = (0..400).map(|_| {
            let (x, y) = (rng.range(-150.0, 150.0), rng.range(-60.0, 200.0));
            let h = if (x * x + (y - 40.0) * (y - 40.0)).sqrt() < 45.0 || (x.abs() < 8.0 && y < 10.0) { 0.0 } else { rng.range(2.0, 14.0) };
            Mat4::from_scale_rotation_translation(Vec3::new(5.0, 5.0, h.max(0.01)), Quat::from_rotation_z(rng.f()), Vec3::new(x, y, h * 0.5))
        }).collect();
        sc.parts.push(Part::new("blocks", cv.clone(), ci.clone(), Material { base: rgb(0xc9c1b0), ..Default::default() }, boxes));
        sc.parts.push(Part::new("drone", cv.clone(), ci.clone(), Material { base: rgb(0x303236), roughness: 0.4, ..Default::default() }, vec![Mat4::from_scale(Vec3::new(0.5, 0.5, 0.15))]));
        sc.parts.push(Part::new("stand", cv, ci, Material { base: rgb(0x2a2c30), roughness: 0.5, ..Default::default() }, vec![Mat4::from_scale_rotation_translation(Vec3::new(1.2, 0.08, 1.1), Quat::IDENTITY, Vec3::new(-1.5, 4.04, 0.55))]));
        sc
    }
    fn setup(&mut self, r: &mut Renderer) {
        self.drone = r.part("drone");
        // The panel's material refers to its screen, so the screen comes first and the panel is added to the uploaded scene
        let p = r.add_screen(PANEL);
        let (mv, mi) = panel_mesh();
        let mat = Material { base: [0.02, 0.02, 0.02, 1.0], emissive: [1.0; 3], roughness: 0.25, screen: Some(p), ..Default::default() };
        r.add_part(PartDesc { part: Part::new("panel", mv, mi, mat, vec![Mat4::from_translation(Vec3::new(-1.5, 3.99, 1.4))]), images: vec![] });
        self.panel = Some(p);
        if self.feed_on {
            self.ring = (0..RING).map(|_| (r.add_screen(FEED), -1.0)).collect();
            let shown = r.add_screen(FEED);
            r.screen_in_overlay(shown, FEED_TEX);
            self.shown = Some(shown);
        }
    }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        self.pose = drone_pose(t);
        if let Some(d) = self.drone { r.update_instances(d, 0, &[Mat4::from_scale_rotation_translation(Vec3::new(0.5, 0.5, 0.15), self.pose.1, self.pose.0)]); }
        // Feed: a new frame 30 times a second into the ring, then the newest frame at least DELAY old into the shown screen
        if self.feed_on && t - self.last_feed >= 1.0 / FEED_HZ - 1e-4 {
            self.last_feed = t;
            let (pos, q) = self.pose;
            let fwd = q * Vec3::new(1.0, 0.0, -0.35).normalize();
            let up = q * Vec3::Z;
            let fov_y = 70f32.to_radians();
            let vp = Mat4::perspective_infinite_reverse_rh(fov_y, FEED[0] as f32 / FEED[1] as f32, 0.05) * Mat4::look_to_rh(pos, fwd, up);
            let slot = &mut self.ring[self.next];
            r.render_screen(slot.0, &View { view_proj: vp, eye: pos, fwd, focus: pos + fwd * 20.0, fov_y });
            slot.1 = t;
            self.next = (self.next + 1) % RING;
            let pick = self.ring.iter().filter(|s| s.1 >= 0.0 && s.1 <= t - DELAY + 1e-4).max_by(|a, b| a.1.total_cmp(&b.1))
                .or_else(|| self.ring.iter().filter(|s| s.1 >= 0.0).min_by(|a, b| a.1.total_cmp(&b.1))).map(|s| s.0);
            if let (Some(p), Some(s)) = (pick, self.shown) { r.copy_screen(p, s); }
            // OSD over the feed: a centre cross and an altitude bar
            if let Some(s) = self.shown {
                self.verts.clear(); self.idx.clear();
                self.rect(312.0, 178.0, 328.0, 182.0, [255; 4]);
                self.rect(318.0, 172.0, 322.0, 188.0, [255; 4]);
                self.rect(600.0, 330.0 - pos.z * 15.0, 616.0, 330.0, [80, 220, 120, 255]);
                let writes = self.white_writes();
                let draws = [Draw { tex: WHITE, clip: [0.0, 0.0, FEED[0] as f32, FEED[1] as f32], indices: 0..self.idx.len() as u32, base_vertex: 0 }];
                r.draw_screen(s, Frame { verts: &self.verts, indices: &self.idx, draws: &draws, writes: &writes, free: &[], scale: 1.0 }, None);
            }
        }
        // Instrument panel: attitude indicator from the drone's bank and pitch
        if let Some(p) = self.panel {
            let (_, q) = self.pose;
            let fwd = q * Vec3::X;
            let right = q * Vec3::NEG_Y;
            let (bank, pitch) = ((right.z).asin(), fwd.z.asin());
            self.verts.clear(); self.idx.clear();
            self.attitude(bank, pitch);
            let writes = self.white_writes();
            let draws = [Draw { tex: WHITE, clip: [0.0, 0.0, PANEL[0] as f32, PANEL[1] as f32], indices: 0..self.idx.len() as u32, base_vertex: 0 }];
            r.draw_screen(p, Frame { verts: &self.verts, indices: &self.idx, draws: &draws, writes: &writes, free: &[], scale: 1.0 }, Some([0.0; 3]));
        }
        // Pilot's eyes, following the drone
        camera(r, Vec3::new(0.0, 0.0, 1.7), self.pose.0, 50.0)
    }
    fn draw(&mut self, r: &mut Renderer, view: &View, shot: Option<&std::path::Path>) -> Result<(), trilit::Error> {
        if !self.feed_on { return r.frame(Some(view), None, shot); }
        // Controller screen in the lower right corner of the window (logical pixels)
        let (w, h) = r.size();
        let (sw, sh) = (w as f32 * 0.3, w as f32 * 0.3 * 9.0 / 16.0);
        let (x0, y0) = (w as f32 - sw - 24.0, h as f32 - sh - 24.0);
        self.verts.clear(); self.idx.clear();
        self.rect(x0 - 8.0, y0 - 8.0, x0 + sw + 8.0, y0 + sh + 8.0, [20, 22, 26, 255]);
        let n = self.idx.len() as u32;
        self.quad([[x0, y0], [x0 + sw, y0], [x0 + sw, y0 + sh], [x0, y0 + sh]], [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], [255; 4]);
        let writes = self.white_writes();
        let clip = [0.0, 0.0, w as f32, h as f32];
        let draws = [Draw { tex: WHITE, clip, indices: 0..n, base_vertex: 0 }, Draw { tex: FEED_TEX, clip, indices: n..self.idx.len() as u32, base_vertex: 0 }];
        r.frame(Some(view), Some(Frame { verts: &self.verts, indices: &self.idx, draws: &draws, writes: &writes, free: &[], scale: 1.0 }), shot)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let feed_on = !std::env::args().any(|a| a == "--no-feed");
    run("trilit: live_screens", Live { feed_on, ring: vec![], next: 0, last_feed: -1.0, shown: None, panel: None, drone: None, pose: drone_pose(0.0), verts: vec![], idx: vec![], made_tex: false })
}
