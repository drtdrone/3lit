//! Open sea: large waves lift the water surface (`Renderer::set_sea`), and things float on the very same formula (`Sea::height`):
//! a barge (its inside kept dry by a `SeaHole`) and a line of buoys. Shallow water and foam appear by themselves along the beach.
//!   cargo run --release --example open_sea
//!   cargo run --release --example open_sea -- --shot open_sea.png [--view barge|beach|shore|near|sun|high|below|up]
mod common;
use common::*;
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};
use trilit::sea::{Sea, SeaHole, SeaWave};
use trilit::world::PartId;

const WIND: f64 = 9.0; // [m/s], blowing toward +x and a little +y

/// Wind sea as 18 waves: periods 1.4 to 8 s, longest highest, directions spread around the wind (deep water: k = omega² / g)
fn waves(t: f64, out: &mut Vec<SeaWave>) {
    let mut rng = Rng::new(7);
    out.clear();
    for i in 0..18 {
        let f = i as f64 / 17.0;
        let omega = std::f64::consts::TAU / (8.0 * (1.4f64 / 8.0).powf(f));
        let k = omega * omega / 9.81;
        let a = 0.25 + (rng.range(-1.0, 1.0) as f64) * (0.35 + 0.5 * f);
        let steep = 0.035 + 0.02 * f; // slope of each wave
        out.push(SeaWave::at([a.cos(), a.sin()], k, omega, (steep / k).min(0.38), rng.range(0.0, 6.28) as f64, t, [0.0; 2]));
    }
}
const BARGE: (f32, f32, Vec3) = (30.0, 60.0, Vec3::new(24.0, 9.0, 3.0));

struct OpenSea { sea: Sea, view: String, barge: Vec<PartId>, buoys: Option<PartId> }

impl OpenSea {
    /// Pose of a thing floating at (x, y): height and tilt from the surface at four points `r` metres around it
    fn float(&self, x: f32, y: f32, rx: f32, ry: f32) -> Mat4 {
        let h = |dx: f32, dy: f32| self.sea.height(x + dx, y + dy);
        let (e, w, n, s) = (h(rx, 0.0), h(-rx, 0.0), h(0.0, ry), h(0.0, -ry));
        let (ax, ay) = (Vec3::new(2.0 * rx, 0.0, e - w).normalize(), Vec3::new(0.0, 2.0 * ry, n - s).normalize());
        let up = ax.cross(ay).normalize();
        Mat4::from_cols(ax.extend(0.0), up.cross(ax).extend(0.0), up.extend(0.0), Vec3::new(x, y, (e + w + n + s) * 0.25).extend(1.0))
    }
    fn barge_parts() -> Vec<Mat4> {
        let s = BARGE.2;
        let wall = |c: Vec3, d: Vec3| Mat4::from_translation(c) * Mat4::from_scale(d);
        vec![
            wall(Vec3::new(0.0, 0.0, -1.2), Vec3::new(s.x, s.y, 0.3)),
            wall(Vec3::new(0.0, s.y * 0.5, 0.0), Vec3::new(s.x, 0.4, s.z)), wall(Vec3::new(0.0, -s.y * 0.5, 0.0), Vec3::new(s.x, 0.4, s.z)),
            wall(Vec3::new(s.x * 0.5, 0.0, 0.0), Vec3::new(0.4, s.y + 0.4, s.z)), wall(Vec3::new(-s.x * 0.5, 0.0, 0.0), Vec3::new(0.4, s.y + 0.4, s.z)),
            wall(Vec3::new(-7.0, 0.0, 0.6), Vec3::new(5.0, 4.0, 3.2)),
        ]
    }
}
impl Demo for OpenSea {
    fn options(&self) -> Options { let mut o = Options { vsync: true, ..Options::default() }; o.tune.post.tone_map = trilit::render::ToneMap::Aces; o.tune.post.exposure = 0.9; o }
    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default();
        // Beach and seabed: rises from 25 m deep to 6 m high toward -x, with a small island
        let (n, half) = (200u32, 600.0f32);
        let ground = |x: f32, y: f32| {
            let slope = -(x + 150.0 + 25.0 * (y * 0.011).sin() + 9.0 * (y * 0.043).sin()) * 0.045;
            let isle = 13.0 * (-((x - 110.0).powi(2) + (y - 190.0).powi(2)) / 1500.0).exp();
            slope.clamp(-25.0, 7.0).max(-11.0 + isle + (x * 0.05).sin() * (y * 0.07).cos())
        };
        let (mut v, mut idx) = (vec![], vec![]);
        for j in 0..=n { for i in 0..=n {
            let (x, y) = (-half + i as f32 / n as f32 * 2.0 * half, -half + j as f32 / n as f32 * 2.0 * half);
            let (z, e) = (ground(x, y), 1.0);
            let nrm = Vec3::new(ground(x - e, y) - ground(x + e, y), ground(x, y - e) - ground(x, y + e), 2.0 * e).normalize();
            let grass = ((z - 3.0) * 0.8).clamp(0.0, 1.0);
            let c = Vec3::new(0.62, 0.52, 0.36).lerp(Vec3::new(0.12, 0.2, 0.05), grass);
            v.push(Vertex { pos: [x, y, z], nrm: nrm.into(), uv: [0.0; 2], col: [c.x, c.y, c.z, 1.0], ext: [0.0; 4] });
        } }
        for j in 0..n { for i in 0..n { let a = j * (n + 1) + i; let b = a + n + 1; idx.extend([a, a + 1, b + 1, a, b + 1, b]); } }
        sc.parts.push(Part::new("ground", v, idx, Material { base: [1.0; 4], ..Default::default() }, vec![Mat4::IDENTITY]));
        let (cv, ci) = cube();
        sc.parts.push(Part::new("barge", cv.clone(), ci.clone(), Material { base: rgb(0x8a3b2a), ..Default::default() }, Self::barge_parts()));
        sc.parts.push(Part::new("buoys", cv, ci, Material { base: rgb(0xe8a010), ..Default::default() }, vec![Mat4::IDENTITY; 12]));
        let d = Vec3::new(0.75, 0.5, 0.42).normalize();
        sc.env = Some(Env { sun_dir: d.into(), sun: [3.4, 3.0, 2.5], ..Env::default() });
        sc
    }
    fn setup(&mut self, r: &mut Renderer) {
        r.set_scene_copy(true);
        if matches!(self.view.as_str(), "below" | "up") { r.set_water_ssr(24); }
        self.barge = r.part("barge").into_iter().collect();
        self.buoys = r.part("buoys");
    }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        r.water = [t, WIND as f32, 2.0];
        waves(t as f64, &mut self.sea.waves);
        let m = self.float(BARGE.0, BARGE.1, 8.0, 4.0);
        self.sea.holes.clear();
        self.sea.holes.push(SeaHole { center: [m.w_axis.x, m.w_axis.y], half: [BARGE.2.x * 0.5, BARGE.2.y * 0.5], yaw: 0.0, foam: 0.6, foam_width: 1.6 });
        r.set_sea(Some(&self.sea));
        if let Some(&id) = self.barge.first() {
            let ms: Vec<Mat4> = Self::barge_parts().into_iter().map(|p| m * p).collect();
            r.update_instances(id, 0, &ms);
        }
        if let Some(id) = self.buoys {
            let ms: Vec<Mat4> = (0..12).map(|k| self.float(8.0 + k as f32 * 4.0, 22.0 + k as f32 * 1.5, 0.4, 0.4) * Mat4::from_translation(Vec3::Z * 0.2) * Mat4::from_scale(Vec3::new(0.7, 0.7, 1.0))).collect();
            r.update_instances(id, 0, &ms);
        }
        let sway = (t * 0.15).sin();
        match self.view.as_str() {
            "beach" => camera(r, Vec3::new(-165.0, -60.0 + sway * 4.0, 7.0), Vec3::new(-120.0, 10.0, -1.0), 60.0),
            "near" => camera(r, Vec3::new(0.0, 0.0, 6.0), Vec3::new(-9.0, 12.0, 0.0), 60.0),
            "shore" => camera(r, Vec3::new(-165.0, -40.0, 45.0), Vec3::new(-135.0, 25.0, 0.0), 60.0),
            // Below the waves the view turns by itself
            "below" => camera(r, Vec3::new(20.0, 47.0 + sway, -4.0), Vec3::new(30.0, 60.0, -1.5), 90.0),
            "up" => camera(r, Vec3::new(20.0, 42.0, -5.0), Vec3::new(26.0, 52.0, 3.0), 90.0),
            "high" => camera(r, Vec3::new(-260.0, -160.0, 90.0), Vec3::new(0.0, 60.0, 0.0), 60.0),
            "sun" => camera(r, Vec3::new(0.0, 0.0, 3.5), Vec3::new(75.0, 50.0, 0.0), 60.0),
            _ => camera(r, Vec3::new(2.0 + sway * 2.0, 2.0, 3.2), Vec3::new(26.0, 50.0, 1.0), 60.0),
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let view = std::env::args().skip_while(|a| a != "--view").nth(1).unwrap_or_default();
    let sea = Sea { whitecaps: 0.012, turbidity: if matches!(view.as_str(), "below" | "up") { 0.08 } else { 0.3 }, ..Default::default() };
    run("trilit: open_sea", OpenSea { sea, view, barge: vec![], buoys: None })
}
