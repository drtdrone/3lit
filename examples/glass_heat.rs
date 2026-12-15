//! Reading the rendered scene from a material: with `set_scene_copy(true)` the opaque result is
//! copied before transparent materials are drawn, and an extension can sample it at
//! `@group(2)` (0 = colour, 1 = depth). Here a glass sphere refracts what is behind it and a
//! column of hot air above a vent wobbles the background.
//! (The copy needs single-sample rendering; this example asks for quality "medium", which has no MSAA.)
//!   cargo run --release --example glass_heat
//!   cargo run --release --example glass_heat -- --shot glass_heat.png
mod common;
use common::*;
use glam::{Mat4, Quat, Vec3};
use trilit::ext::ShaderExt;
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Material, Part, Scene};

const WGSL: &str = r#"
@group(2) @binding(0) var t_scene: texture_2d<f32>;
@group(2) @binding(1) var t_sdepth: texture_depth_2d;

fn ext_vs(v: VIn, o: ptr<function, VOut>) {}
fn screen_uv(i: VOut) -> vec2<f32> { return i.clip.xy / vec2<f32>(textureDimensions(t_scene)); }
fn ext_shade(i: VOut, ff: bool, out: ptr<function, vec4<f32>>) -> bool {
  let m = mmode();
  if (m < 5.5) { return false; }
  let uv = screen_uv(i);
  let fwd = fr.cam_fwd.xyz;
  let right = normalize(cross(fwd, vec3<f32>(0.0, 0.0, 1.0)));
  let up = cross(right, fwd);
  if (m < 6.5) {
    // Glass: shift the background along the surface normal seen on screen, add a Fresnel sky reflection.
    var n = normalize(i.nrm); if (!ff) { n = -n; }
    let off = vec2<f32>(dot(n, right), -dot(n, up)) * 0.06;
    let bg = textureSampleLevel(t_scene, s_lin, uv - off, 0.0).rgb;
    let V = normalize(fr.cam.xyz - i.wpos);
    let fres = 0.04 + 0.96 * pow(1.0 - abs(dot(n, V)), 5.0);
    let c = mix(bg * vec3<f32>(0.85, 0.95, 0.92), sky_color(reflect(-V, n)), fres);
    *out = vec4<f32>(fog_mix(c, i.wpos), 1.0);
  } else {
    // Hot air: a column (local uv) whose strength fades to the edges and the top; rising ripples.
    let t = fr.water.x;
    let h = i.uv.y; let edge = 1.0 - abs(i.uv.x - 0.5) * 2.0;
    let k = smoothstep(0.0, 0.4, edge) * (1.0 - h) * 0.012;
    let w = vec2<f32>(sin(i.wpos.z * 9.0 - t * 7.0 + i.wpos.x * 3.0), cos(i.wpos.z * 7.0 - t * 5.0)) * k;
    *out = vec4<f32>(textureSampleLevel(t_scene, s_lin, uv + w, 0.0).rgb, 1.0);
  }
  return true;
}
fn ext_ground(p: vec2<f32>, d: vec3<f32>) -> vec3<f32> { return d; }
fn ext_surface(i: VOut, d: ptr<function, vec3<f32>>, a: ptr<function, f32>) -> bool { return true; }
fn ext_bare(p: vec2<f32>, fw: f32) -> f32 { return 0.0; }
"#;

struct GlassHeat { heat: Option<trilit::world::PartId> }

impl Demo for GlassHeat {
    fn options(&self) -> Options {
        let ext = ShaderExt { name: "glass-heat".into(), wgsl: WGSL.into(), bindings: vec![], blend_modes: vec![6, 7] };
        Options { vsync: true, quality: "medium".into(), ext: Some(ext), ..Options::default() }
    }
    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default();
        let (pv, pi) = plane(1);
        sc.parts.push(Part::new("ground", pv, pi, Material { base: rgb(0x8c8a80), ..Default::default() }, vec![Mat4::from_scale(Vec3::new(600.0, 600.0, 1.0))]));
        // A striped wall behind, so the distortion is easy to see.
        let (cv, ci) = cube();
        let bars: Vec<Mat4> = (0..24).map(|k| Mat4::from_scale_rotation_translation(Vec3::new(0.5, 0.5, 8.0), Quat::IDENTITY, Vec3::new(k as f32 * 1.0 - 12.0, 18.0, 4.0))).collect();
        let mut wall = Part::new("bars", cv.clone(), ci.clone(), Material { base: [1.0; 4], ..Default::default() }, bars);
        wall.icol = Some((0..24).map(|k| if k % 2 == 0 { [0.9, 0.25, 0.15] } else { [0.95, 0.9, 0.8] }).collect());
        sc.parts.push(wall);
        sc.parts.push(Part::new("vent", cv, ci, Material { base: rgb(0x303236), ..Default::default() }, vec![Mat4::from_scale_rotation_translation(Vec3::new(3.0, 3.0, 0.6), Quat::IDENTITY, Vec3::new(4.0, 8.0, 0.3))]));
        let (sv, si) = sphere(48);
        sc.parts.push(Part::new("glass", sv, si, Material { base: [1.0; 4], mode: 6, blend: true, no_cast: true, ..Default::default() }, vec![Mat4::from_scale_rotation_translation(Vec3::splat(4.0), Quat::IDENTITY, Vec3::new(-4.0, 8.0, 2.2))]));
        // Heat column: a vertical quad that is turned towards the camera every frame.
        let (qv, qi) = plane(1);
        sc.parts.push(Part::new("heat", qv, qi, Material { base: [1.0; 4], mode: 7, blend: true, double: true, no_cast: true, ..Default::default() }, vec![Mat4::IDENTITY]));
        sc
    }
    fn setup(&mut self, r: &mut Renderer) { r.set_scene_copy(true); self.heat = r.part("heat"); }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        r.water = [t, 0.0, 0.0];
        let v = orbit(r, Vec3::new(0.0, 8.0, 2.5), 14.0, 3.0, 50.0, t * 0.3 - 12.0);
        if let Some(id) = self.heat {
            // Stand the unit quad up (xy plane → vertical), 3 m wide and 6 m tall, facing the camera.
            let yaw = (v.eye.y - 8.0).atan2(v.eye.x - 4.0) + std::f32::consts::FRAC_PI_2;
            let m = Mat4::from_translation(Vec3::new(4.0, 8.0, 3.6)) * Mat4::from_rotation_z(yaw) * Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2) * Mat4::from_scale(Vec3::new(3.0, 6.0, 1.0));
            r.update_instances(id, 0, &[m]);
        }
        v
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> { run("trilit: glass_heat", GlassHeat { heat: None }) }
