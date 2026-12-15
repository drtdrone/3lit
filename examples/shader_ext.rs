//! Adding your own material with a shader extension. The WGSL below is appended to the renderer's
//! shader and defines the five hook functions. It uses material mode 6 for an animated stripe
//! material on the boxes (`ext_surface`), paints a grid on the ground (`ext_ground`), and reads two
//! colours from an extension uniform (`ShaderExt::bindings`, values in `Scene::ext`).
//!   cargo run --release --example shader_ext
//!   cargo run --release --example shader_ext -- --shot shader_ext.png
mod common;
use common::*;
use glam::{Mat4, Quat, Vec3};
use trilit::ext::{ExtBinding, ExtData, ShaderExt};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Material, Part, Scene};

const WGSL: &str = r#"
struct Stripes { a: vec4<f32>, b: vec4<f32> };
@group(0) @binding(11) var<uniform> stripes: Stripes;

fn ext_vs(v: VIn, o: ptr<function, VOut>) {}
fn ext_shade(i: VOut, ff: bool, out: ptr<function, vec4<f32>>) -> bool { return false; }
// Ground: thin grid lines every 10 m (fading with screen-space width so they do not shimmer).
fn ext_ground(p: vec2<f32>, d: vec3<f32>) -> vec3<f32> {
  let w = fwidth(p) * 1.5;
  let g = abs(fract(p / 10.0 + 0.5) - 0.5) * 10.0;
  let line = 1.0 - smoothstep(vec2<f32>(0.0), w + 0.06, g);
  return mix(d, d * 0.55, max(line.x, line.y));
}
// Mode 6: diagonal stripes in two colours that scroll with time; mat.ext[0].x = stripe width [m].
fn ext_surface(i: VOut, d: ptr<function, vec3<f32>>, a: ptr<function, f32>) -> bool {
  if (mmode() > 5.5) {
    let s = (i.wpos.x + i.wpos.y + i.wpos.z) / mat.ext[0].x - fr.water.x * 0.5;
    *d = mix(stripes.a.rgb, stripes.b.rgb, step(0.5, fract(s)));
  }
  return true;
}
fn ext_bare(p: vec2<f32>, fw: f32) -> f32 { return 0.0; }
"#;

struct Ext;

impl Demo for Ext {
    fn options(&self) -> Options {
        let ext = ShaderExt { name: "stripes".into(), wgsl: WGSL.into(), bindings: vec![ExtBinding::Uniform { size: 32 }], blend_modes: vec![] };
        Options { vsync: true, ext: Some(ext), ..Options::default() }
    }
    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default();
        let (pv, pi) = plane(1);
        sc.parts.push(Part::new("ground", pv, pi, Material { base: rgb(0xb9b5a8), ground: true, ..Default::default() }, vec![Mat4::from_scale(Vec3::new(1000.0, 1000.0, 1.0))]));
        let mut stripe = Material { base: [1.0; 4], mode: 6, ..Default::default() };
        stripe.ext[0] = [0.6, 0.0, 0.0, 0.0];
        let (cv, ci) = cube();
        let boxes: Vec<Mat4> = (0..7).map(|k| { let a = k as f32 / 7.0 * std::f32::consts::TAU; Mat4::from_scale_rotation_translation(Vec3::new(3.0, 3.0, 2.0 + k as f32), Quat::from_rotation_z(a), Vec3::new(a.cos() * 12.0, a.sin() * 12.0, 1.0 + k as f32 * 0.5)) }).collect();
        sc.parts.push(Part::new("striped", cv, ci, stripe, boxes));
        // Extension uniform: two linear colours (vec4 each).
        let cols: [f32; 8] = { let (a, b) = (rgb(0x1d3557), rgb(0xf1c453)); [a[0], a[1], a[2], 1.0, b[0], b[1], b[2], 1.0] };
        sc.ext = vec![Some(ExtData::Uniform(bytemuck::cast_slice(&cols).to_vec()))];
        sc
    }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        r.water = [t, 0.0, 0.0]; // the extension reads the time from fr.water.x
        orbit(r, Vec3::new(0.0, 0.0, 3.0), 30.0, 14.0, 40.0, t)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> { run("trilit: shader_ext", Ext) }
