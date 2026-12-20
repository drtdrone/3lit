//! Shader extension uniforms changed while running (`Renderer::update_ext`): a quad whose colour comes from an extension
//! uniform must take the new colour on the next frame, a partial write must keep the bytes after it, and bad writes
//! (texture binding, too long, length not a multiple of 4) must be refused without changing the picture.
//!   cargo test --release --test ext_update
use glam::{Mat4, Vec3};
use trilit::ext::{ExtBinding, ExtData, ShaderExt};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Material, Part, Scene, Vertex};

const W: u32 = 64;
const H: u32 = 64;

const WGSL: &str = r#"
@group(0) @binding(11) var<uniform> tint: vec4<f32>;
@group(0) @binding(12) var tex: texture_2d<f32>;
fn ext_vs(v: VIn, o: ptr<function, VOut>) {}
fn ext_shade(i: VOut, ff: bool, out: ptr<function, vec4<f32>>) -> bool { *out = vec4<f32>(tint.rgb, 1.0); return true; }
fn ext_ground(p: vec2<f32>, d: vec3<f32>) -> vec3<f32> { return d; }
fn ext_surface(i: VOut, d: ptr<function, vec3<f32>>, a: ptr<function, f32>) -> bool { return true; }
fn ext_bare(p: vec2<f32>, fw: f32) -> f32 { return 0.0; }
"#;

fn scene(rgb: [f32; 4]) -> Scene {
    let n = [0.0, 0.0, 1.0];
    let vs = [[-50.0, -50.0], [50.0, -50.0], [50.0, 50.0], [-50.0, 50.0]].iter().map(|p| Vertex { pos: [p[0], p[1], 0.0], nrm: n, uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] }).collect();
    let mut sc = Scene::default();
    sc.parts.push(Part::new("quad", vs, vec![0, 1, 2, 0, 2, 3], Material { base: [1.0; 4], ..Default::default() }, vec![Mat4::IDENTITY]));
    sc.ext = vec![Some(ExtData::Uniform(bytemuck::cast_slice(&rgb).to_vec())), None];
    sc
}

fn view() -> View {
    let eye = Vec3::new(0.0, -1.0, 20.0);
    let proj = Mat4::perspective_infinite_reverse_rh(0.8, W as f32 / H as f32, 0.1);
    View { view_proj: proj * Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Z), eye, fwd: (-eye).normalize(), focus: Vec3::ZERO, fov_y: 0.8 }
}

fn centre(r: &mut Renderer, name: &str) -> [u8; 3] {
    let out = std::env::temp_dir().join(format!("trilit_ext_update_{name}.png"));
    r.frame(Some(&view()), None, Some(&out)).expect("frame");
    let p = *image::open(&out).expect("read shot").to_rgba8().get_pixel(W / 2, H / 2);
    [p[0], p[1], p[2]]
}

#[test]
fn update_ext_changes_uniform_on_next_frame() {
    let ext = ShaderExt { name: "tint".into(), wgsl: WGSL.into(), bindings: vec![ExtBinding::Uniform { size: 16 }, ExtBinding::Texture { filterable: true }], blend_modes: vec![] };
    let mut r = Renderer::new_headless((W, H), &Options { ext: Some(ext), ..Options::default() }).expect("renderer");
    assert!(!r.update_ext(0, &[0u8; 16]), "no scene yet");
    r.set_scene(&scene([1.0, 0.0, 0.0, 1.0]));
    let red = centre(&mut r, "red");
    assert!(red[0] > 200 && red[1] < 30 && red[2] < 30, "scene value {red:?}");

    assert!(r.update_ext(0, bytemuck::cast_slice(&[0.0f32, 1.0, 0.0, 1.0])));
    let green = centre(&mut r, "green");
    assert!(green[1] > 200 && green[0] < 30 && green[2] < 30, "after update {green:?}");

    // Partial write: only red changes, green stays
    assert!(r.update_ext(0, bytemuck::cast_slice(&[1.0f32])));
    let yellow = centre(&mut r, "yellow");
    assert!(yellow[0] > 200 && yellow[1] > 200 && yellow[2] < 30, "partial update {yellow:?}");

    assert!(!r.update_ext(1, &[0u8; 4]), "texture binding");
    assert!(!r.update_ext(0, &[0u8; 20]), "longer than declared");
    assert!(!r.update_ext(0, &[0u8; 6]), "not a multiple of 4");
    assert!(!r.update_ext(2, &[0u8; 4]), "no such binding");
    assert_eq!(centre(&mut r, "kept"), yellow, "refused writes changed the picture");
}
