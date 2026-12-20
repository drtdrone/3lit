//! Glow channels (`Material::glow_ch`, `Renderer::set_glow_gain`): an emissive quad and an unlit quad on channel 3 must follow
//! the channel gain on the next frame (0 = dark, 2 = brighter), a quad not on a channel must not change, the gain must stay
//! across a new scene, and channel 0 must ignore set_glow_gain.
//!   cargo test --release --test glow
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Material, Part, Scene, Vertex};

const W: u32 = 96;
const H: u32 = 32;
const CH: u8 = 3;

fn quad(name: &str, x: f32, m: Material) -> Part {
    let n = [0.0, 0.0, 1.0];
    let vs = [[x - 4.0, -4.0], [x + 4.0, -4.0], [x + 4.0, 4.0], [x - 4.0, 4.0]].iter().map(|p| Vertex { pos: [p[0], p[1], 0.0], nrm: n, uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] }).collect();
    Part::new(name, vs, vec![0, 1, 2, 0, 2, 3], m, vec![Mat4::IDENTITY])
}

/// Left: emissive on the channel, middle: emissive not on a channel, right: unlit on the channel (all black base, so only glow shows)
fn scene() -> Scene {
    let black = [0.0, 0.0, 0.0, 1.0];
    let mut sc = Scene::default();
    sc.parts.push(quad("emissive-ch", -10.0, Material { base: black, emissive: [0.4, 0.0, 0.0], glow_ch: CH, ..Default::default() }));
    sc.parts.push(quad("emissive", 0.0, Material { base: black, emissive: [0.0, 0.4, 0.0], ..Default::default() }));
    sc.parts.push(quad("unlit-ch", 10.0, Material { base: [0.0, 0.0, 0.4, 1.0], unlit: true, glow_ch: CH, ..Default::default() }));
    sc
}

fn view() -> View {
    let eye = Vec3::new(0.0, -0.01, 30.0);
    let proj = Mat4::perspective_infinite_reverse_rh(0.6, W as f32 / H as f32, 0.1);
    View { view_proj: proj * Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Z), eye, fwd: (-eye).normalize(), focus: Vec3::ZERO, fov_y: 0.6 }
}

/// (red of left quad, green of middle quad, blue of right quad)
fn sample(r: &mut Renderer, name: &str) -> (u8, u8, u8) {
    let out = std::env::temp_dir().join(format!("trilit_glow_{name}.png"));
    r.frame(Some(&view()), None, Some(&out)).expect("frame");
    let img = image::open(&out).expect("read shot").to_rgba8();
    let px = |x: f32| *img.get_pixel(((x / 52.0 + 0.5) * W as f32) as u32, H / 2);
    (px(-10.0)[0], px(0.0)[1], px(10.0)[2])
}

#[test]
fn glow_gain_scales_channel_materials_only() {
    let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    r.set_scene(&scene());
    let one = sample(&mut r, "one");
    assert!(one.0 > 80 && one.1 > 80 && one.2 > 80, "authored glow visible {one:?}");

    r.set_glow_gain(CH, 0.0);
    let off = sample(&mut r, "off");
    assert!(off.0 < 8 && off.2 < 8, "channel off {off:?}");
    assert_eq!(off.1, one.1, "material not on a channel changed");

    r.set_glow_gain(CH, 2.0);
    let two = sample(&mut r, "two");
    assert!(two.0 > one.0 + 20 && two.2 > one.2 + 20, "gain 2 brighter {two:?} vs {one:?}");
    assert_eq!(two.1, one.1, "material not on a channel changed");

    // Kept across scenes; channel 0 and out-of-range channels are ignored
    r.set_glow_gain(0, 0.0);
    r.set_glow_gain(200, 0.0);
    r.set_scene(&scene());
    assert_eq!(sample(&mut r, "kept"), two, "gain not kept across scenes, or channel 0 changed");
    assert_eq!(r.glow_gain(CH), 2.0);
    assert_eq!(r.glow_gain(0), 1.0);
}
